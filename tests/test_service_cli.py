import json

import pytest
from fastapi.testclient import TestClient

from modelgate.cli import main
from modelgate.service import create_app
from modelgate.synthetic import data

from .conftest import FAST

AUTH = {"Authorization": "Bearer secret"}
FEATURES = {f: 0.1 for f in data(1, n=5).features}


@pytest.fixture
def client(registry, models, sets):
    registry.register(models["champion"])
    registry.register(models["full"])
    return TestClient(create_app(registry, token="secret"))


def test_health_and_predict_before_and_after_first_promotion(client, registry, sets):
    assert client.get("/healthz").status_code == 503
    assert client.post("/predict", json={"request_id": "a", "features": FEATURES}).status_code == 409
    registry.promote(1, sets[1], FAST)
    assert client.get("/healthz").json() == {"status": "ok", "production": 1}
    out = client.post("/predict", json={"request_id": "a", "features": FEATURES}).json()
    assert out["version"] == 1 and 0 < out["probability"] < 1
    assert client.post("/feedback", json={"request_id": "a", "label": 1}).status_code == 204
    assert client.post("/feedback", json={"request_id": "a", "label": 0}).status_code == 409
    assert client.post("/feedback", json={"request_id": "zzz", "label": 0}).status_code == 404
    assert client.post("/predict", json={"request_id": "b", "features": {}}).status_code == 422


def test_operator_routes_need_the_token(client, registry):
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        assert client.post("/rollout/promote", headers=headers).status_code == 401
        assert client.get("/audit", headers=headers).status_code == 401
    assert client.get("/audit", headers=AUTH).status_code == 200
    closed = TestClient(create_app(registry, token=""))
    assert closed.get("/audit", headers=AUTH).status_code == 403


def test_rollout_and_rollback_over_http(client, registry, sets):
    from modelgate.rollout import Router

    registry.promote(1, sets[1], FAST)
    Router(registry).start(2, sets[1], FAST)
    state = client.post("/rollout/fraction", json={"fraction": 0.25}, headers=AUTH).json()
    assert state["rollout"]["fraction"] == 0.25
    assert client.post("/rollout/promote", headers=AUTH).status_code == 412
    state = client.post("/rollout/abort", json={"reason": "test"}, headers=AUTH).json()
    assert state["rollout"]["status"] == "aborted"
    registry.promote(2, sets[1], FAST)
    body = {"reason": "incident", "expected_production": 2}
    assert client.post("/rollback", json=body, headers=AUTH).json()["production"] == 1
    assert client.post("/rollback", json=body, headers=AUTH).status_code == 409


def test_cli_release_cycle(tmp_path, models, sets, capsys):
    def run(*args):
        code = main(["--root", str(tmp_path / "r"), "--actor", "ci", *args])
        captured = capsys.readouterr()
        return code, json.loads(captured.out or captured.err)

    for name in ("champion", "weak", "full"):
        (tmp_path / f"{name}.json").write_bytes(models[name].to_bytes())
    holdout = tmp_path / "eval.npz"
    holdout.write_bytes(sets[1].to_bytes())

    assert run("register", str(tmp_path / "champion.json")) == (0, {"version": 1})
    assert run("register", str(tmp_path / "weak.json")) == (0, {"version": 2})
    assert run("register", str(tmp_path / "full.json")) == (0, {"version": 3})
    assert run("promote", "1", "--eval", str(holdout))[0] == 0
    assert run("check", "2", "--eval", str(holdout))[0] == 2
    assert run("promote", "2", "--eval", str(holdout))[0] == 2
    assert run("shadow", "3", "--eval", str(holdout))[0] == 0
    assert run("canary", "0.2")[1]["rollout"]["fraction"] == 0.2
    assert run("advance")[0] == 2
    assert run("abort", "done")[0] == 0
    assert run("promote", "3", "--eval", str(holdout))[0] == 0
    assert run("rollback", "incident", "--expected", "3")[1] == {"production": 1}
    assert run("status")[1]["production"] == 1
    head = run("verify-audit")[1]["head"]
    assert run("verify-audit", "--head", head)[0] == 0
    assert run("verify-audit", "--head", "0" * 64)[0] == 1


def test_cli_example_files_run_end_to_end(tmp_path, capsys):
    assert main(["example", str(tmp_path / "ex")]) == 0
    files = json.loads(capsys.readouterr().out)
    root = ["--root", str(tmp_path / "r"), "--actor", "ci"]
    assert main([*root, "register", files["champion"]]) == 0
    assert main([*root, "promote", "1", "--eval", files["holdout"]]) == 0
    assert main([*root, "register", files["challenger"]]) == 0
    assert main([*root, "shadow", "2", "--eval", files["holdout"]]) == 0
