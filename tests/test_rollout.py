import numpy as np
import pytest

from modelgate.registry import Conflict, GateFailed, RegistryError
from modelgate.rollout import RolloutPolicy, Router, assigned
from modelgate.synthetic import data

from .conftest import FAST


@pytest.fixture
def router(registry, models, sets):
    champion = registry.register(models["champion"])
    registry.promote(champion, sets[1], FAST)
    registry.register(models["full"])
    return Router(registry, RolloutPolicy(min_labels=200))


def _feed(router, n, seed=7, flip=(), prefix="r"):
    live = data(seed, n=n)
    for i, (row, label) in enumerate(zip(live.x, live.y, strict=True)):
        features = {f: float(-v if f in flip else v) for f, v in zip(live.features, row, strict=True)}
        router.predict(f"{prefix}{i}", features)
        router.feedback(f"{prefix}{i}", int(label))


def test_canary_split_is_sticky_monotone_and_close_to_the_fraction():
    units = [str(i) for i in range(20_000)]
    ten = {u for u in units if assigned(1, u, 0.1)}
    half = {u for u in units if assigned(1, u, 0.5)}
    assert ten <= half
    assert abs(len(ten) / len(units) - 0.1) < 0.01
    assert not any(assigned(1, u, 0.0) for u in units[:100])
    assert all(assigned(1, u, 1.0) for u in units[:100])


def test_shadow_serves_the_champion(router, sets):
    router.start(2, sets[1], FAST)
    live = data(7, n=20)
    for i, row in enumerate(live.x):
        out = router.predict(f"r{i}", dict(zip(live.features, map(float, row), strict=True)))
        assert out["version"] == 1


def test_good_challenger_becomes_promotable_and_is_promoted(router, sets):
    router.start(2, sets[1], FAST)
    with pytest.raises(GateFailed):
        router.promote()
    with pytest.raises(Conflict):
        router.start(2, sets[1], FAST)
    with pytest.raises(Conflict):
        router.registry.promote(2, sets[1], FAST)
    _feed(router, 600)
    assert router.status()["rollout"]["promotable"]
    assert router.promote() == 2
    assert router.registry.production() == 2
    assert router.status()["rollout"]["status"] == "promoted"


def test_guard_aborts_a_challenger_that_is_worse_online(router, sets):
    router.start(2, sets[1], FAST)
    router.set_fraction(0.5)
    _feed(router, 600, flip=("x2",))
    state = router.status()["rollout"]
    assert state["status"] == "aborted" and state["reason"] == "log loss"
    assert router.predict("after", {f: 0.0 for f in data(1, n=5).features})["version"] == 1
    router.registry.verify_audit()


def test_challenger_errors_fall_back_to_champion_and_abort(registry, models, sets):
    registry.promote(registry.register(models["champion"]), sets[1], FAST)
    registry.register(models["full"])
    router = Router(registry, RolloutPolicy(max_errors=3))
    router.start(2, sets[1], FAST)
    router.set_fraction(1.0)
    features = {"x0": 0.0, "x1": 0.0, "x3": 0.0}  # enough for the champion only
    for i in range(3):
        assert router.predict(f"r{i}", features)["version"] == 1
    assert router.status()["rollout"]["status"] == "aborted"


def test_retries_and_feedback_are_idempotent(router, sets):
    router.start(2, sets[1], FAST)
    features = {f: 0.5 for f in data(1, n=5).features}
    first = router.predict("a", features)
    assert router.predict("a", {f: -3.0 for f in features}) == first
    router.feedback("a", 1)
    router.feedback("a", 1)
    assert router.status()["rollout"]["labels"] == 1
    with pytest.raises(Conflict):
        router.feedback("a", 0)
    with pytest.raises(KeyError):
        router.feedback("missing", 1)
    with pytest.raises(ValueError):
        router.feedback("a", 2)


def test_online_statistics_match_numpy(router, sets):
    from modelgate.stats import log_losses

    router.start(2, sets[1], FAST)
    _feed(router, 100)
    with router.registry.connect() as db:
        rows = db.execute("select * from predictions").fetchall()
        rollout = db.execute("select * from rollouts").fetchone()
    y = np.array([r["label"] for r in rows])
    d = (log_losses(y, np.array([r["p_challenger"] for r in rows]))
         - log_losses(y, np.array([r["p_champion"] for r in rows])))
    assert rollout["mean"] == pytest.approx(d.mean())
    assert rollout["m2"] / 99 == pytest.approx(d.var(ddof=1))


def test_rollback_aborts_the_rollout_and_offline_gate_guards_it(registry, models, sets):
    holdout = sets[1]
    weak, champion, full = (registry.register(models[k]) for k in ("weak", "champion", "full"))
    router = Router(registry)
    with pytest.raises(RegistryError):
        router.start(full, holdout, FAST)
    registry.promote(weak, holdout, FAST)
    registry.promote(champion, holdout, FAST)
    with pytest.raises(GateFailed):
        router.start(weak, holdout, FAST)
    router.start(full, holdout, FAST)
    registry.rollback("incident")
    assert router.active() is None
    with pytest.raises(RegistryError):
        router.set_fraction(0.5)
