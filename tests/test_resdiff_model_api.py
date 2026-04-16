import pathlib
import sys

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import models  # noqa: E402


def _make_runtime_spec():
    return {
        "checkpoint_schema_version": "resdiff-v1",
        "accepted_schema_versions": ["resdiff-v1"],
        "checkpoint_model": "meta-baseline-resdiff",
        "trained_teacher_mode": "rqro",
        "supported_eval_modes": ["rqro", "rq", "ro"],
        "trained_shot": 1,
        "supported_shots": [1],
        "prediction_target": "epsilon",
        "train_timesteps": 100,
        "beta_schedule": "linear",
        "beta_start": 1e-4,
        "beta_end": 2e-2,
        "feature_dim": 512,
        "hidden_dim": 512,
        "trunk_layers": 2,
        "trunk_heads": 1,
        "enable_clip": True,
        "enable_mono": True,
        "enable_norm": True,
        "clip_formula": "relative_l2_with_eps_anchor",
        "clip_ratio": 0.25,
        "eps_anchor": 1e-6,
        "mono_formula": "relu(ce_refined-ce_base)",
        "norm_formula": "relu(norm-upper)^2",
        "w_cls": 1.0,
        "w_diff": 1.0,
        "w_res": 1.0,
        "w_mono": 0.2,
        "w_norm": 0.1,
        "overfit_optimizer": "adam",
        "overfit_lr": 1e-3,
        "overfit_steps": 10,
        "delta_reg_weight": 1e-4,
        "overfit_joint_episode_delta": True,
        "overfit_use_normalized_logits": True,
        "overfit_use_temp_detached": True,
        "rq_weight": 0.6,
        "ro_weight": 0.4,
        "sampling_steps_supported": [5, 10, 20],
        "sampling_steps_default": 10,
        "inactive_branch_policy": "instantiated_but_no_loss",
    }


def _make_diffusion_args():
    return {
        "feature_dim": 512,
        "hidden_dim": 512,
        "time_embed_dim": 512,
        "trunk_layers": 2,
        "trunk_heads": 1,
        "trunk_ff_dim": 1024,
        "dropout": 0.0,
        "train_timesteps": 100,
        "beta_schedule": "linear",
        "beta_start": 1e-4,
        "beta_end": 2e-2,
    }


def test_meta_baseline_resdiff_explicit_episode_api_shapes():
    model = models.make(
        "meta-baseline-resdiff",
        encoder="resnet12",
        encoder_args={},
        method="cos",
        temp=10.0,
        temp_learnable=True,
        diffusion_args=_make_diffusion_args(),
        runtime_spec=_make_runtime_spec(),
    )
    model.eval()

    x_shot = torch.randn(1, 5, 1, 3, 84, 84, device=next(model.parameters()).device)
    x_query = torch.randn(1, 75, 3, 84, 84, device=next(model.parameters()).device)

    episode_state = model.encode_episode(x_shot, x_query)
    assert episode_state["p_s"].shape == (1, 5, 512)
    assert episode_state["h_q_flat"].shape == (1, 75, 512)

    teacher_targets = {
        "p_s": episode_state["p_s"],
        "r_q": torch.zeros_like(episode_state["p_s"]),
        "r_o": torch.zeros_like(episode_state["p_s"]),
    }
    diffusion_batch = {
        "t_flat": torch.zeros(5, dtype=torch.long, device=episode_state["p_s"].device),
        "eps_flat": torch.zeros(5, 512, device=episode_state["p_s"].device),
        "r_t_dict": {
            "rq": torch.zeros(5, 512, device=episode_state["p_s"].device),
            "ro": torch.zeros(5, 512, device=episode_state["p_s"].device),
        },
    }
    outputs = model.predict_diffusion_from_encoded(
        episode_state, teacher_targets, diffusion_batch, eval_mode="rqro"
    )
    assert outputs["r_hat_q"].shape == (1, 5, 512)
    assert outputs["r_hat_o"].shape == (1, 5, 512)
    assert outputs["r_hat_used"].shape == (1, 5, 512)

    sampled = model.sample_prototypes_from_support(episode_state, eval_mode="rqro", sampling_steps=5)
    assert sampled["p_final"].shape == (1, 5, 512)

    logits = model.classify_queries_from_proto(episode_state["h_q_flat"], sampled["p_final"])
    assert logits.shape == (1, 75, 5)
