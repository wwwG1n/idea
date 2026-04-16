import pathlib
import sys

import pytest
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.runtime_spec import (  # noqa: E402
    build_critical_config_fingerprint,
    canonical_config_hash,
    resolve_eval_request,
    validate_checkpoint_payload,
)
from utils.residual_losses import (  # noqa: E402
    compute_norm_penalty,
    relative_clip_residual,
)


def test_canonical_config_hash_is_order_invariant():
    cfg_a = {
        "optimizer": "sgd",
        "optimizer_args": {"weight_decay": 5e-4, "lr": 1e-3},
        "train_dataset_args": {"split": "train"},
    }
    cfg_b = {
        "train_dataset_args": {"split": "train"},
        "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
        "optimizer": "sgd",
    }

    assert canonical_config_hash(cfg_a) == canonical_config_hash(cfg_b)


def test_critical_fingerprint_captures_official_result_boundary_fields():
    cfg = {
        "train_dataset_args": {"split": "train"},
        "val_dataset_args": {"split": "val"},
        "n_shot": 1,
        "optimizer": "sgd",
        "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
    }

    fingerprint = build_critical_config_fingerprint(cfg)

    assert fingerprint == {
        "train_split": "train",
        "val_split": "val",
        "tval_present": False,
        "n_shot": 1,
        "optimizer": "sgd",
        "optimizer_args": {"lr": 1e-3, "weight_decay": 5e-4},
    }


def test_validate_checkpoint_payload_rejects_wrong_model_type():
    with pytest.raises(ValueError, match="meta-baseline-resdiff"):
        validate_checkpoint_payload(
            {"model": "meta-baseline", "model_args": {}, "model_sd": {}},
            accepted_schema_versions={"resdiff-v1"},
        )


def test_validate_checkpoint_payload_rejects_missing_runtime_spec():
    with pytest.raises(ValueError, match="runtime_spec"):
        validate_checkpoint_payload(
            {
                "model": "meta-baseline-resdiff",
                "model_args": {},
                "model_sd": {"encoder.weight": torch.zeros(1)},
            },
            accepted_schema_versions={"resdiff-v1"},
        )


def test_resolve_eval_request_enforces_eval_mode_shot_and_sampling_whitelists():
    runtime_spec = {
        "supported_eval_modes": ["rqro", "rq", "ro"],
        "supported_shots": [1],
        "sampling_steps_supported": [5, 10, 20],
    }

    resolved = resolve_eval_request(runtime_spec, eval_mode="rq", shot=1, sampling_steps=10)
    assert resolved == {"eval_mode": "rq", "shot": 1, "sampling_steps": 10}

    with pytest.raises(ValueError, match="eval_mode"):
        resolve_eval_request(runtime_spec, eval_mode="bad", shot=1, sampling_steps=10)

    with pytest.raises(ValueError, match="shot"):
        resolve_eval_request(runtime_spec, eval_mode="rq", shot=5, sampling_steps=10)

    with pytest.raises(ValueError, match="sampling_steps"):
        resolve_eval_request(runtime_spec, eval_mode="rq", shot=1, sampling_steps=7)


def test_relative_clip_residual_is_finite_for_near_zero_anchor():
    r_hat = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
    p_s = torch.zeros_like(r_hat)

    clipped, scale, upper = relative_clip_residual(
        r_hat, p_s, clip_ratio=0.25, eps_anchor=1e-6
    )

    assert torch.isfinite(clipped).all()
    assert torch.isfinite(scale).all()
    assert torch.isfinite(upper).all()
    assert torch.linalg.norm(clipped, dim=-1).item() <= upper.item() + 1e-12


def test_norm_penalty_is_finite_for_near_zero_anchor():
    r_hat = torch.tensor([[3.0, 4.0]], dtype=torch.float32, requires_grad=True)
    p_s = torch.zeros_like(r_hat)

    penalty = compute_norm_penalty(r_hat, p_s, clip_ratio=0.25, eps_anchor=1e-6)
    penalty.backward()

    assert torch.isfinite(penalty)
    assert torch.isfinite(r_hat.grad).all()
