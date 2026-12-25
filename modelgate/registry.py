"""Content-addressed registry: artifacts, gated promotion, rollback and a hash-chained audit log.

Concurrency: every operation opens its own SQLite connection, and every state change runs in a
`BEGIN IMMEDIATE` transaction, so writers are serialised across threads and processes. Gates are
slow, so they run outside the write lock and the result is applied only if the champion they were
computed against is still the champion (compare-and-swap).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .gates import GatePolicy, GateReport, evaluate
from .models import EvalSet, LinearModel

GENESIS = "0" * 64

SCHEMA = """
create table if not exists versions(
    id integer primary key, digest text unique not null, created real not null);
create table if not exists history(
    seq integer primary key, version integer not null references versions(id),
    action text not null check (action in ('promote', 'rollback')));
create table if not exists audit(
    seq integer primary key, ts real not null, actor text not null, action text not null,
    payload text not null, prev text not null, hash text not null);
create trigger if not exists audit_no_update before update on audit
    begin select raise(abort, 'audit log is append-only'); end;
create trigger if not exists audit_no_delete before delete on audit
    begin select raise(abort, 'audit log is append-only'); end;
create table if not exists rollouts(
    id integer primary key, champion integer not null, challenger integer not null,
    fraction real not null, status text not null, reason text not null default '',
    n integer not null default 0, mean real not null default 0, m2 real not null default 0,
    errors integer not null default 0);
create unique index if not exists one_active_rollout on rollouts(status) where status = 'active';
create table if not exists predictions(
    request_id text primary key, rollout_id integer, champion integer not null,
    served integer not null, p_champion real not null, p_challenger real, p_served real not null,
    label integer);
"""


class RegistryError(Exception):
    pass


class GateFailed(RegistryError):
    def __init__(self, message: str, report: GateReport | None = None):
        super().__init__(message)
        self.report = report


class Conflict(RegistryError):
    """State changed underneath the caller; re-read and retry."""


class Corrupt(RegistryError):
    pass


def _entry_hash(prev: str, ts: float, actor: str, action: str, payload: str) -> str:
    body = json.dumps([prev, ts, actor, action, payload], separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


class Registry:
    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("pragma journal_mode=wal")
            db.executescript(SCHEMA)

    # --- storage ---

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.root / "registry.db", timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("pragma foreign_keys=on")
            db.execute("pragma synchronous=full")
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as db:
            db.execute("begin immediate")
            try:
                yield db
            except BaseException:
                db.execute("rollback")
                raise
            db.execute("commit")

    def put_blob(self, raw: bytes) -> str:
        """Write bytes under their SHA-256, atomically: readers never see a partial file."""
        digest = hashlib.sha256(raw).hexdigest()
        path = self.root / "blobs" / digest
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return digest

    def get_blob(self, digest: str) -> bytes:
        try:
            raw = (self.root / "blobs" / digest).read_bytes()
        except FileNotFoundError as e:
            raise Corrupt(f"blob {digest[:12]} is missing") from e
        if hashlib.sha256(raw).hexdigest() != digest:
            raise Corrupt(f"blob {digest[:12]} does not match its digest")
        return raw

    # --- audit ---

    def record(self, db: sqlite3.Connection, actor: str, action: str, payload: dict[str, Any]) -> None:
        """Append an audit entry. `db` must be inside a write transaction."""
        last = db.execute("select hash from audit order by seq desc limit 1").fetchone()
        prev = last["hash"] if last else GENESIS
        ts, body = time.time(), json.dumps(payload, sort_keys=True)
        db.execute(
            "insert into audit(ts, actor, action, payload, prev, hash) values (?, ?, ?, ?, ?, ?)",
            (ts, actor, action, body, prev, _entry_hash(prev, ts, actor, action, body)),
        )

    def audit_log(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("select * from audit order by seq").fetchall()
        return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]

    def verify_audit(self, expected_head: str | None = None) -> str:
        """Check the hash chain and return its head.

        The chain exposes edits, insertions and deletions in the middle. Someone who can rewrite
        the database can also truncate or rebuild the whole chain; comparing with a head stored
        elsewhere (`expected_head`) is what catches that.
        """
        prev = GENESIS
        with self.connect() as db:
            for n, r in enumerate(db.execute("select * from audit order by seq"), 1):
                want = _entry_hash(r["prev"], r["ts"], r["actor"], r["action"], r["payload"])
                if r["seq"] != n or r["prev"] != prev or r["hash"] != want:
                    raise Corrupt(f"audit chain broken at entry {n}")
                prev = r["hash"]
        if expected_head is not None and prev != expected_head:
            raise Corrupt("audit head differs from the expected head")
        return prev

    # --- versions ---

    def register(self, model: LinearModel, actor: str = "unknown") -> int:
        digest = self.put_blob(model.to_bytes())
        with self.transaction() as db:
            row = db.execute("select id from versions where digest = ?", (digest,)).fetchone()
            if row:
                return int(row["id"])
            cur = db.execute("insert into versions(digest, created) values (?, ?)", (digest, time.time()))
            version = int(cur.lastrowid or 0)
            self.record(db, actor, "register", {"version": version, "digest": digest})
        return version

    def digest(self, version: int) -> str:
        with self.connect() as db:
            row = db.execute("select digest from versions where id = ?", (version,)).fetchone()
        if row is None:
            raise KeyError(f"unknown version {version}")
        return str(row["digest"])

    def load(self, version: int) -> LinearModel:
        return LinearModel.from_bytes(self.get_blob(self.digest(version)))

    # --- production pointer ---

    @staticmethod
    def stack(db: sqlite3.Connection) -> list[int]:
        out: list[int] = []
        for r in db.execute("select version, action from history order by seq"):
            if r["action"] == "promote":
                out.append(r["version"])
            else:
                out.pop()
        return out

    def production(self) -> int | None:
        with self.connect() as db:
            stack = self.stack(db)
        return stack[-1] if stack else None

    def check(
        self, version: int, data: EvalSet, policy: GatePolicy | None = None
    ) -> tuple[int | None, GateReport]:
        """Run the gates against the current champion without changing anything."""
        champion = self.production()
        old = None if champion is None else self.load(champion)
        return champion, evaluate(self.load(version), old, data, policy)

    def promote(
        self, version: int, data: EvalSet, policy: GatePolicy | None = None, actor: str = "unknown"
    ) -> GateReport:
        policy = policy or GatePolicy()
        champion, report = self.check(version, data, policy)
        payload = self.gate_payload(version, champion, data, policy, report)
        with self.transaction() as db:
            self.require_champion(db, champion)
            if not report.passed:
                self.record(db, actor, "promotion_blocked", payload)
            elif db.execute("select 1 from rollouts where status = 'active'").fetchone():
                raise Conflict("a rollout is active; finish or abort it first")
            else:
                db.execute("insert into history(version, action) values (?, 'promote')", (version,))
                self.record(db, actor, "promote", payload)
        if not report.passed:
            raise GateFailed("; ".join(report.failures()), report)
        return report

    def require_champion(self, db: sqlite3.Connection, expected: int | None) -> None:
        stack = self.stack(db)
        if (stack[-1] if stack else None) != expected:
            raise Conflict("production changed while the gates were running")

    def gate_payload(
        self, version: int, champion: int | None, data: EvalSet, policy: GatePolicy, report: GateReport
    ) -> dict[str, Any]:
        summary = report.to_dict()
        for c in summary["checks"]:  # JSON has no infinity
            for key in ("lower", "upper"):
                if c[key] in (float("inf"), float("-inf")):
                    c[key] = None
        return {
            "version": version,
            "champion": champion,
            "eval_digest": self.put_blob(data.to_bytes()),
            "policy": policy.__dict__,
            "report": summary,
        }

    def rollback(self, reason: str, actor: str = "unknown", expected: int | None = None) -> int:
        """Return to the previous champion and abort any active rollout.

        `expected` guards against two operators both reacting to the same incident and rolling
        back twice: pass the version you believe is in production.
        """
        if not reason.strip():
            raise ValueError("a rollback needs a reason")
        with self.transaction() as db:
            stack = self.stack(db)
            if len(stack) < 2:
                raise RegistryError("no earlier version to roll back to")
            if expected is not None and stack[-1] != expected:
                raise Conflict(f"production is version {stack[-1]}, not {expected}")
            self.load(stack[-2])  # do not move the pointer onto a damaged artifact
            db.execute("insert into history(version, action) values (?, 'rollback')", (stack[-1],))
            db.execute("update rollouts set status = 'aborted', reason = 'rollback' where status = 'active'")
            self.record(db, actor, "rollback", {"from": stack[-1], "to": stack[-2], "reason": reason})
        return stack[-2]
