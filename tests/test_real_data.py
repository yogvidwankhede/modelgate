"""The real-data study, tested on small made-up streams so that no download is needed."""

import hashlib

import numpy as np
import pytest

from studies import electricity
from studies import real_data_study as study
from studies.common import CONFIGS, load_config

ARFF = "\n".join([
    "% comment",
    "@relation elec",
    *(f"@attribute {name} numeric" for name in electricity.COLUMNS),
    "",
    "@data",
    "0,2,0,0.1,0.2,0.3,0.4,0.5,UP",
    "0,2,0.5,0.6,0.2,0.3,0.4,0.5,DOWN",
])


def test_parse_reads_columns_and_labels():
    columns = electricity.parse(ARFF)
    assert columns["nswprice"].tolist() == [0.1, 0.6]
    assert columns["class"].tolist() == [1, 0]
    with pytest.raises(ValueError, match="unexpected columns"):
        electricity.parse(ARFF.replace("@attribute day numeric\n", ""))


def test_a_file_with_the_wrong_hash_is_refused(tmp_path):
    electricity.check(b"abc", hashlib.sha256(b"abc").hexdigest())
    path = tmp_path / "electricity.arff"
    path.write_text(ARFF)
    with pytest.raises(ValueError, match="SHA-256"):
        electricity.load(path)
    with pytest.raises(FileNotFoundError, match="studies.electricity"):
        electricity.load(tmp_path / "absent.arff")


def test_day_block_error_grows_when_rows_within_a_day_move_together():
    rng = np.random.default_rng(0)
    shared = np.repeat(rng.standard_normal(100), study.DAY)
    assert study.day_block_se(shared) == pytest.approx(shared.reshape(100, -1)[:, 0].std(ddof=1) / 10)
    per_row = shared.std(ddof=1) / np.sqrt(shared.size)
    assert study.day_block_se(shared) / per_row == pytest.approx(np.sqrt(study.DAY), rel=0.02)
    with pytest.raises(ValueError, match="whole number of days"):
        study.day_block_se(shared[:-1])


def test_no_replay_reads_past_the_end_of_the_stream():
    replay = load_config(CONFIGS / "real_data_study.toml")["replay"]
    times = study.retrain_times(45312, replay)
    assert times[0] == replay["train_rows"] + replay["champion_lag"]
    assert times[-1] + replay["holdout_rows"] + replay["future_rows"] <= 45312
    assert times[-1] + replay["step_rows"] + replay["holdout_rows"] + replay["future_rows"] > 45312


def test_replay_runs_end_to_end_on_a_stationary_stream():
    n = 48 * 90
    rng = np.random.default_rng(1)
    x = rng.standard_normal((n, len(study.FEATURES)))
    y = (rng.random(n) < 1 / (1 + np.exp(-x[:, 8]))).astype(int)
    config = load_config(CONFIGS / "real_data_study.toml", quick=True)
    config["replay"] |= {"train_rows": 960, "champion_lag": 480, "holdout_rows": 1056,
                         "future_rows": 480, "step_rows": 960}
    out = study.replay_stream((x, y, config))
    assert len(out["rise"]) == len(study.retrain_times(n, config["replay"])) > 0
    assert (out["iid_se"] > 0).all() and (out["day_block_se"] > 0).all()
    # both models are trained on the same distribution, so neither can be far ahead
    assert np.abs(out["future_rise"]).max() < 0.05
