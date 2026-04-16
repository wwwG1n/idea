import pathlib
import sys

import yaml


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def test_resdiff_official_train_config_matches_metabaseline_core_settings():
    baseline = _load_yaml(ROOT / "configs" / "train_meta_mini_1shot_official.yaml")
    resdiff = _load_yaml(ROOT / "configs" / "train_meta_mini_resdiff_1shot_official.yaml")

    for key in (
        "train_dataset",
        "train_dataset_args",
        "val_dataset",
        "val_dataset_args",
        "n_way",
        "n_shot",
        "n_query",
        "train_batches",
        "ep_per_batch",
        "max_epoch",
        "optimizer",
        "optimizer_args",
    ):
        assert resdiff[key] == baseline[key]

    assert resdiff["model_args"]["encoder"] == baseline["model_args"]["encoder"]
    assert resdiff["model_args"]["encoder_args"] == baseline["model_args"]["encoder_args"]
    assert resdiff["load_baseline_ckpt"] == "./save/meta_mini-imagenet-1shot_meta-baseline-resnet12/max-va.pth"
    assert resdiff["checkpoint_role"] == "warmstart_baseline"
    assert resdiff["runtime_contract_profile"] == "official"
    assert resdiff["val_batches"] == 200
    assert resdiff["val_ep_per_batch"] == 4


def test_resdiff_official_test_config_matches_metabaseline_eval_volume():
    baseline = _load_yaml(ROOT / "configs" / "test_few_shot_mini_1shot_official.yaml")
    resdiff = _load_yaml(ROOT / "configs" / "test_few_shot_resdiff_mini_1shot_official.yaml")

    assert resdiff["dataset"] == baseline["dataset"]
    assert resdiff["dataset_args"] == baseline["dataset_args"]
    assert resdiff["num_workers"] == baseline["num_workers"]
    assert resdiff["n_batch"] == 200
    assert resdiff["ep_per_batch"] == 4
    assert resdiff["test_epochs"] == 10
