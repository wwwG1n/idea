import pathlib
import sys

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.validate_official_result import validate_official_checkpoint  # noqa: E402


def test_official_artifact_validator_accepts_matching_profile_and_hashes(tmp_path):
    ckpt = {
        "config": {
            "official_result_profile": "baseline_valonly",
            "optimizer": "sgd",
            "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
            "train_dataset_args": {"split": "train"},
            "val_dataset_args": {"split": "val"},
            "n_shot": 1,
        }
    }
    config = {
        "official_result_profile": "baseline_valonly",
        "optimizer": "sgd",
        "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
        "train_dataset_args": {"split": "train"},
        "val_dataset_args": {"split": "val"},
        "n_shot": 1,
    }

    result = validate_official_checkpoint(ckpt, config, expected_profile="baseline_valonly")
    assert result["profile"] == "baseline_valonly"


def test_official_artifact_validator_rejects_profile_mismatch():
    ckpt = {"config": {"official_result_profile": "other"}}
    config = {"official_result_profile": "baseline_valonly"}

    with pytest.raises(SystemExit, match="baseline_valonly"):
        validate_official_checkpoint(ckpt, config, expected_profile="baseline_valonly")
