"""Operator command line. Every command prints JSON."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from .gates import GatePolicy
from .models import EvalSet, LinearModel
from .registry import GateFailed, Registry, RegistryError
from .rollout import Router
from .synthetic import data, train


def write_example(directory: Path) -> dict[str, str]:
    """Synthetic files for a first run: a champion that ignores x2 and a challenger that uses it."""
    train_set = data(1)
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "champion": (directory / "champion.json", train(train_set, ("x0", "x1", "x3")).to_bytes()),
        "challenger": (directory / "challenger.json", train(train_set).to_bytes()),
        "holdout": (directory / "holdout.npz", data(99).to_bytes()),
    }
    for path, raw in files.values():
        path.write_bytes(raw)
    return {name: str(path) for name, (path, _) in files.items()}


def block_rows(text: str) -> int | str:
    if text == "auto":
        return text
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more, or auto")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="modelgate")
    parser.add_argument("--root", default="var/registry", help="registry directory")
    parser.add_argument("--actor", default=None, help="name written to the audit log")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("example", help="write two synthetic models and a holdout to try the CLI with")
    p.add_argument("directory", type=Path)
    sub.add_parser("register").add_argument("model", type=Path)
    for name in ("check", "promote", "shadow"):
        p = sub.add_parser(name)
        p.add_argument("version", type=int)
        p.add_argument("--eval", type=Path, required=True, help="EvalSet .npz")
        p.add_argument("--block-rows", type=block_rows, default=0,
                       help='rows in time order: block length for the intervals, or "auto"')
    sub.add_parser("canary").add_argument("fraction", type=float)
    sub.add_parser("advance")
    sub.add_parser("abort").add_argument("reason")
    p = sub.add_parser("rollback")
    p.add_argument("reason")
    p.add_argument("--expected", type=int, required=True, help="the version you are rolling back from")
    sub.add_parser("status")
    sub.add_parser("verify-audit").add_argument("--head", help="head hash recorded earlier")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "example":
        print(json.dumps(write_example(args.directory), indent=1))
        return 0
    registry = Registry(args.root)
    router = Router(registry)
    actor = args.actor or getpass.getuser()
    out: object
    try:
        if args.command == "register":
            out = {"version": registry.register(LinearModel.from_bytes(args.model.read_bytes()), actor)}
        elif args.command in ("check", "promote", "shadow"):
            data = EvalSet.from_bytes(args.eval.read_bytes())
            gates = GatePolicy(block_rows=args.block_rows)
            if args.command == "check":
                champion, report = registry.check(args.version, data, gates)
                out = {"champion": champion, "passed": report.passed, "metrics": report.metrics,
                       "failures": report.failures()}
                print(json.dumps(out, indent=1))
                return 0 if report.passed else 2
            if args.command == "promote":
                report = registry.promote(args.version, data, gates, actor=actor)
                out = {"production": args.version, "metrics": report.metrics}
            else:
                out = {"rollout": router.start(args.version, data, gates, actor=actor)}
        elif args.command == "canary":
            router.set_fraction(args.fraction, actor)
            out = router.status()
        elif args.command == "advance":
            out = {"production": router.promote(actor)}
        elif args.command == "abort":
            router.abort(args.reason, actor)
            out = router.status()
        elif args.command == "rollback":
            out = {"production": registry.rollback(args.reason, actor, args.expected)}
        elif args.command == "status":
            out = router.status()
        elif args.command == "verify-audit":
            out = {"head": registry.verify_audit(args.head), "entries": len(registry.audit_log())}
        else:
            import uvicorn

            from .service import create_app

            uvicorn.run(create_app(registry), host=args.host, port=args.port)
            return 0
    except GateFailed as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    except (RegistryError, KeyError, ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
