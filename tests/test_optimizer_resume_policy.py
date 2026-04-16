import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.checkpoint_contracts import (  # noqa: E402
    build_optimizer_group_signature,
    decide_optimizer_state_restore,
)


def test_optimizer_group_signature_is_role_based_and_stable():
    signature = build_optimizer_group_signature(
        [
            {"role": "encoder", "lr": 1e-3, "weight_decay": 5e-4},
            {"role": "temp", "lr": 1e-3, "weight_decay": 0.0},
            {"role": "diffusion_core", "lr": 1e-3, "weight_decay": 5e-4},
        ]
    )

    assert signature["groups"][0]["role"] == "encoder"
    assert signature["groups"][1]["role"] == "temp"
    assert signature["groups"][2]["role"] == "diffusion_core"


def test_optimizer_state_restore_skips_on_group_signature_mismatch():
    saved = {
        "optimizer": "sgd",
        "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
        "optimizer_group_signature": {
            "groups": [
                {"role": "encoder", "lr": 1e-3, "weight_decay": 5e-4},
                {"role": "diffusion_core", "lr": 1e-3, "weight_decay": 5e-4},
            ]
        },
        "scheduler": {"type": "none"},
    }
    current = {
        "optimizer": "sgd",
        "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
        "optimizer_group_signature": {
            "groups": [
                {"role": "encoder", "lr": 1e-3, "weight_decay": 5e-4},
                {"role": "temp", "lr": 1e-3, "weight_decay": 0.0},
                {"role": "diffusion_core", "lr": 1e-3, "weight_decay": 5e-4},
            ]
        },
        "scheduler": {"type": "none"},
    }

    decision = decide_optimizer_state_restore(saved, current)
    assert decision["restore_optimizer_state"] is False
    assert decision["reason"] == "optimizer_group_signature_mismatch"
