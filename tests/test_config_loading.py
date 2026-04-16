import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import utils  # noqa: E402


def test_load_yaml_config_accepts_utf8_bom_and_unicode(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "dataset: mini-imagenet\n"
        "dataset_args: {split: test}\n"
        "load: D:/1a论文/idea代码/meta-baseline,idea/save/model.pth\n",
        encoding="utf-8-sig",
    )

    config = utils.load_yaml_config(config_path)

    assert config["dataset"] == "mini-imagenet"
    assert config["dataset_args"] == {"split": "test"}
    assert config["load"] == "D:/1a论文/idea代码/meta-baseline,idea/save/model.pth"
