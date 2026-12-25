import multiprocessing
import sqlite3

import pytest

from modelgate.gates import GatePolicy
from modelgate.models import LinearModel
from modelgate.registry import Conflict, Corrupt, GateFailed, Registry, RegistryError
from modelgate.synthetic import data

from .conftest import FAST


def test_register_is_idempotent_and_content_addressed(registry, models):
    a = registry.register(models["champion"])
    assert registry.register(models["champion"]) == a
    assert registry.register(models["full"]) != a
    with pytest.raises(KeyError):
        registry.load(99)


def test_promote_block_and_rollback(registry, models, sets):
    holdout = sets[1]
    weak, champion, full = (registry.register(models[k]) for k in ("weak", "champion", "full"))
    registry.promote(champion, holdout, FAST)
    with pytest.raises(GateFailed) as blocked:
        registry.promote(weak, holdout, FAST)
    assert blocked.value.report is not None
    assert registry.production() == champion
    registry.promote(full, holdout, FAST)
    with pytest.raises(Conflict):
        registry.rollback("stale operator", expected=champion)
    assert registry.rollback("incident", expected=full) == champion
    assert Registry(registry.root).production() == champion
    with pytest.raises(RegistryError):
        registry.rollback("nothing left")
    with pytest.raises(ValueError):
        registry.rollback("  ")
    actions = [e["action"] for e in registry.audit_log()]
    assert actions.count("promotion_blocked") == 1 and actions[-1] == "rollback"
    registry.verify_audit()


def test_promotion_is_refused_if_champion_moved_while_gates_ran(registry, models, sets, monkeypatch):
    holdout = sets[1]
    weak, champion, full = (registry.register(models[k]) for k in ("weak", "champion", "full"))
    registry.promote(weak, holdout, FAST)
    real_check = registry.check

    def check_then_race(*args, **kwargs):
        result = real_check(*args, **kwargs)
        Registry(registry.root).promote(champion, holdout, FAST)
        return result

    monkeypatch.setattr(registry, "check", check_then_race)
    with pytest.raises(Conflict):
        registry.promote(full, holdout, FAST)
    assert registry.production() == champion


def test_damaged_artifact_is_refused_and_rollback_does_not_point_at_it(registry, models, sets):
    a, b = registry.register(models["champion"]), registry.register(models["full"])
    registry.promote(a, sets[1], FAST)
    registry.promote(b, sets[1], FAST)
    (registry.root / "blobs" / registry.digest(a)).write_bytes(b"changed")
    with pytest.raises(Corrupt):
        registry.load(a)
    with pytest.raises(Corrupt):
        registry.rollback("incident")
    assert registry.production() == b


def test_audit_log_is_append_only_and_tamper_evident(registry, models):
    registry.register(models["champion"], "alice")
    registry.register(models["full"], "bob")
    head = registry.verify_audit()
    db = sqlite3.connect(registry.root / "registry.db")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("update audit set actor = 'mallory'")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("delete from audit")
    # Someone with write access can drop the trigger; the hash chain still shows an edit.
    db.execute("drop trigger audit_no_update")
    db.execute("drop trigger audit_no_delete")
    db.execute("delete from audit where seq = 2")
    db.commit()
    registry.verify_audit()  # truncating the tail is invisible to the chain alone ...
    with pytest.raises(Corrupt):
        registry.verify_audit(expected_head=head)  # ... and caught by an external head
    db.execute("update audit set actor = 'mallory' where seq = 1")
    db.commit()
    with pytest.raises(Corrupt):
        registry.verify_audit()


def _racer(root, index, queue):
    registry = Registry(root)
    base = LinearModel.from_bytes(registry.load(1).to_bytes())
    model = LinearModel(base.features, base.mean, base.scale, base.coef, base.intercept + index * 1e-6)
    version = registry.register(model, f"p{index}")
    conflicts = 0
    while True:
        try:
            registry.promote(version, data(99, n=3000), GatePolicy(bootstrap_resamples=0), f"p{index}")
            break
        except Conflict:
            conflicts += 1
    queue.put((version, conflicts))


def test_concurrent_processes_never_promote_against_a_stale_champion(registry, models):
    first = registry.register(models["full"])
    registry.promote(first, data(99, n=3000), GatePolicy(bootstrap_resamples=0))
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_racer, args=(str(registry.root), i, queue)) for i in range(1, 7)]
    for p in procs:
        p.start()
    results = [queue.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    promotions = [e["payload"] for e in registry.audit_log() if e["action"] == "promote"]
    assert len(promotions) == 7
    for before, after in zip(promotions, promotions[1:], strict=False):
        assert after["champion"] == before["version"]
    assert sorted(v for v, _ in results) == sorted(p["version"] for p in promotions[1:])
    registry.verify_audit()
