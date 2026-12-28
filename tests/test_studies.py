import json

import pytest

from studies import drift_study, gate_study, interval_study, real_data_study, sequential_study
from studies.common import CONFIGS, RESULTS, load_config, load_raw
from studies.reproduce import differences

MODULES = {"gate_study": gate_study, "sequential_study": sequential_study, "drift_study": drift_study,
           "real_data_study": real_data_study, "interval_study": interval_study}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_committed_summary_follows_from_the_raw_results_and_config(name):
    committed = json.loads((RESULTS / f"{name}.json").read_text())
    config = load_config(CONFIGS / f"{name}.toml")
    assert committed["config"] == config, "config changed since the results were produced"
    rebuilt = json.loads(json.dumps(MODULES[name].summarise(config, load_raw(name))))
    assert list(differences({k: committed[k] for k in rebuilt}, rebuilt)) == []


@pytest.mark.parametrize("path", sorted(CONFIGS.rglob("*.toml")), ids=lambda p: p.stem)
def test_every_config_loads_with_and_without_quick(path):
    for quick in (False, True):
        config = load_config(path, quick)
        assert config["name"] and "quick" not in config and "extends" not in config


def test_experiment_configs_override_only_what_they_name():
    base = load_config(CONFIGS / "drift_study.toml")
    small = load_config(CONFIGS / "experiments" / "small_reference.toml")
    assert small["stream"] == {**base["stream"], "reference_rows": 1000}
    assert small["detection"] == base["detection"]


EXPERIMENTS = {  # folder in results/experiments -> study that produced it
    "small_reference": drift_study, "chart_parameters": drift_study, "early_looks": sequential_study,
    "mixture_tuning": sequential_study, "tight_margin": gate_study}


@pytest.mark.parametrize("folder", sorted(EXPERIMENTS))
def test_committed_experiment_follows_from_its_raw_results_and_config(folder):
    config = load_config(CONFIGS / "experiments" / f"{folder}.toml")
    name = config["name"]
    committed = json.loads((RESULTS / "experiments" / folder / f"{name}.json").read_text())
    assert committed["config"] == config, "config changed since the results were produced"
    # tight_margin only re-analyses the gate study, so it shares that study's raw file
    raw_from = RESULTS if folder == "tight_margin" else RESULTS / "experiments" / folder
    rebuilt = json.loads(json.dumps(EXPERIMENTS[folder].summarise(config, load_raw(name, raw_from))))
    assert list(differences({k: committed[k] for k in rebuilt}, rebuilt)) == []


def test_differences_reports_changes():
    assert list(differences({"a": [1.0, {"b": 2}]}, {"a": [1.0, {"b": 2}]})) == []
    assert len(list(differences({"a": 1.0, "c": 1}, {"a": 1.1}))) == 2
