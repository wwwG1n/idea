import pathlib
import sys

import pytest
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.checkpoint_contracts import (  # noqa: E402
    apply_migration_route,
    resolve_load_contract,
    validate_baseline_warmstart_checkpoint,
)


def test_resolve_load_contract_requires_exactly_one_load_path():
    config = {
        "load": "./resume.pth",
        "load_baseline_ckpt": None,
        "load_resdiff_migration_ckpt": None,
        "checkpoint_role": "resume_resdiff",
    }
    resolved = resolve_load_contract(config)
    assert resolved["checkpoint_role"] == "resume_resdiff"
    assert resolved["path"] == "./resume.pth"

    conflict = dict(config)
    conflict["load_baseline_ckpt"] = "./baseline.pth"
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_load_contract(conflict)


def test_validate_baseline_warmstart_checkpoint_rejects_classifier_checkpoint():
    raw_ckpt = {
        "model": "classifier",
        "model_args": {"encoder": "resnet12", "method": "cos", "temp_learnable": True},
        "model_sd": {"encoder.layer.weight": torch.zeros(1), "classifier.weight": torch.zeros(1)},
        "canonical_config_hash": "cfg",
    }
    target_model_args = {
        "encoder": "resnet12",
        "method": "cos",
        "temp_learnable": True,
    }
    with pytest.raises(ValueError, match="meta-baseline"):
        validate_baseline_warmstart_checkpoint(raw_ckpt, target_model_args)


def test_validate_baseline_warmstart_checkpoint_accepts_legacy_metabaseline_defaults():
    raw_ckpt = {
        "model": "meta-baseline",
        "config": {
            "model": "meta-baseline",
            "model_args": {"encoder": "resnet12", "encoder_args": {}},
        },
        "model_args": {"encoder": "resnet12", "encoder_args": {}},
        "model_sd": {
            "encoder.layer.weight": torch.zeros(1),
            "temp": torch.tensor(10.0),
        },
    }
    target_model_args = {
        "encoder": "resnet12",
        "method": "cos",
        "temp_learnable": True,
    }

    info = validate_baseline_warmstart_checkpoint(raw_ckpt, target_model_args)

    assert info["source_canonical_config_hash"] is None
    assert torch.equal(info["normalized_model_sd"]["encoder.layer.weight"], torch.zeros(1))


def test_apply_migration_route_marks_gate_keys_as_fresh_init():
    source_ckpt = {
        "model": "meta-baseline-resdiff",
        "model_sd": {
            "encoder.block.weight": torch.zeros(2, 2),
            "diffusion_core.head_q.fc1.weight": torch.zeros(2, 2),
            "diffusion_core.head_o.fc1.weight": torch.zeros(2, 2),
        },
    }
    target_state = {
        "encoder.block.weight": torch.ones(2, 2),
        "diffusion_core.head_q.fc1.weight": torch.ones(2, 2),
        "diffusion_core.head_o.fc1.weight": torch.ones(2, 2),
        "gate_head.0.weight": torch.ones(1, 2),
    }

    migrated_state, report = apply_migration_route(
        source_ckpt,
        target_state,
        route_id="resdiff_v1_to_resdiff_v2_gate_on",
    )

    assert "gate_head.0.weight" in report["fresh_init_keys"]
    assert "encoder.block.weight" in report["loaded_keys"]
    assert torch.equal(migrated_state["encoder.block.weight"], source_ckpt["model_sd"]["encoder.block.weight"])
