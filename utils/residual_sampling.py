import math

import torch

from .shared_finalize import apply_gate_to_residual, finalize_prototypes


def make_beta_schedule(train_timesteps, beta_start, beta_end, schedule="linear"):
    if schedule != "linear":
        raise ValueError("Unsupported beta schedule: {}".format(schedule))
    return torch.linspace(beta_start, beta_end, train_timesteps)


def build_diffusion_buffers(betas):
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {"betas": betas, "alphas": alphas, "alpha_bars": alpha_bars}


def make_sampling_schedule(train_timesteps, sampling_steps):
    if sampling_steps not in (5, 10, 20):
        raise ValueError("Unsupported sampling_steps: {}".format(sampling_steps))
    schedule = torch.linspace(0, train_timesteps - 1, sampling_steps).round().long().tolist()
    schedule = sorted(dict.fromkeys(schedule))
    if len(schedule) != sampling_steps:
        raise ValueError("Sampling schedule collapsed to duplicate timesteps")
    return schedule


def predict_r0_from_eps(r_t, eps_hat, alpha_bar_t):
    return (r_t - torch.sqrt(1.0 - alpha_bar_t) * eps_hat) / torch.sqrt(alpha_bar_t)


def ddim_step(r_t, r0_hat, eps_hat, alpha_bar_t, alpha_bar_prev, eta=0.0):
    if eta != 0.0:
        raise ValueError("Only deterministic DDIM (eta=0.0) is supported in V1")
    return torch.sqrt(alpha_bar_prev) * r0_hat + torch.sqrt(1.0 - alpha_bar_prev) * eps_hat


def sample_residual_support_only(model, episode_state, eval_mode, sampling_steps, eta=0.0):
    p_s = episode_state["p_s"]
    h_s = episode_state["h_s"]
    bsz, n_way, n_shot, feat_dim = h_s.shape
    bn = bsz * n_way

    p_s_flat = p_s.view(bn, feat_dim)
    h_s_flat = h_s.view(bn, n_shot, feat_dim)
    schedule = make_sampling_schedule(model.diffusion_core.train_timesteps, sampling_steps)

    device = p_s.device
    r_t = torch.randn(bn, feat_dim, device=device)
    final_outputs = None

    for index, t_value in enumerate(reversed(schedule)):
        t_flat = torch.full((bn,), t_value, dtype=torch.long, device=device)
        r_t_dict = {}
        if eval_mode in ("rq", "rqro"):
            r_t_dict["rq"] = r_t
        if eval_mode in ("ro", "rqro"):
            r_t_dict["ro"] = r_t

        branch_outputs_flat = model.diffusion_core.forward_active_branches(
            p_s_flat, h_s_flat, r_t_dict, t_flat, eval_mode
        )
        eps_used_flat = model.combine_eps_outputs_flat(branch_outputs_flat, eval_mode)
        fused_r0_flat = model.fuse_residuals_flat(branch_outputs_flat, eval_mode)
        gate_values_flat = model.compute_gate_values_flat(branch_outputs_flat["c_ctx"])
        r0_used_flat = apply_gate_to_residual(
            fused_residual=fused_r0_flat,
            enable_gate=model.runtime_spec.get("enable_gate", False),
            gate_values=gate_values_flat,
            gate_position=model.runtime_spec.get(
                "gate_position", "post_fusion_pre_clip_pre_normalize"
            ),
        )
        final_outputs = branch_outputs_flat

        if index == len(schedule) - 1:
            r_t = r0_used_flat
        else:
            prev_t_value = list(reversed(schedule))[index + 1]
            alpha_bar_t = model.diffusion_core.alpha_bars[t_value].to(device)
            alpha_bar_prev = model.diffusion_core.alpha_bars[prev_t_value].to(device)
            r_t = ddim_step(
                r_t,
                r0_used_flat,
                eps_used_flat,
                alpha_bar_t=alpha_bar_t,
                alpha_bar_prev=alpha_bar_prev,
                eta=eta,
            )

    r_hat_used = r_t.view(bsz, n_way, feat_dim)
    r_hat_q = final_outputs["r_hat_q"].view(bsz, n_way, feat_dim)
    r_hat_o = final_outputs["r_hat_o"].view(bsz, n_way, feat_dim)
    finalized = finalize_prototypes(
        p_s=p_s,
        fused_residual=r_hat_used,
        enable_clip=model.runtime_spec.get("enable_clip", True),
        clip_ratio=model.runtime_spec["clip_ratio"],
        eps_anchor=model.runtime_spec["eps_anchor"],
        enable_gate=False,
        gate_values=None,
        gate_position=model.runtime_spec.get(
            "gate_position", "post_fusion_pre_clip_pre_normalize"
        ),
    )
    return {
        "r_hat_q": r_hat_q,
        "r_hat_o": r_hat_o,
        "r_hat_used": finalized["r_hat_used"],
        "r_hat_used_clipped": finalized["r_hat_used_clipped"],
        "p_final_raw": finalized["p_final_raw"],
        "p_final": finalized["p_final"],
        "clip_scale": finalized["clip_scale"],
        "clip_upper": finalized["clip_upper"],
    }
