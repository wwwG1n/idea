import torch
import torch.nn.functional as F

from .residual_losses import relative_clip_residual


def fuse_residuals_by_mode(eval_mode, r_hat_q, r_hat_o, rq_weight, ro_weight):
    if eval_mode == "rq":
        return r_hat_q
    if eval_mode == "ro":
        return r_hat_o
    if eval_mode == "rqro":
        return rq_weight * r_hat_q + ro_weight * r_hat_o
    raise ValueError("Unsupported eval_mode: {}".format(eval_mode))


def apply_gate_to_residual(fused_residual, enable_gate, gate_values, gate_position):
    if not enable_gate:
        return fused_residual
    if gate_position != "post_fusion_pre_clip_pre_normalize":
        raise ValueError("Unsupported gate_position: {}".format(gate_position))
    if gate_values is None:
        raise ValueError("gate_values are required when enable_gate=True")
    return fused_residual * gate_values.unsqueeze(-1)


def finalize_prototypes(
    p_s,
    fused_residual,
    enable_clip,
    clip_ratio,
    eps_anchor,
    enable_gate=False,
    gate_values=None,
    gate_position="post_fusion_pre_clip_pre_normalize",
):
    r_hat_used = apply_gate_to_residual(
        fused_residual=fused_residual,
        enable_gate=enable_gate,
        gate_values=gate_values,
        gate_position=gate_position,
    )

    if enable_clip:
        r_hat_used_clipped, clip_scale, clip_upper = relative_clip_residual(
            r_hat_used,
            p_s,
            clip_ratio=clip_ratio,
            eps_anchor=eps_anchor,
        )
    else:
        r_hat_used_clipped = r_hat_used
        clip_scale = torch.ones_like(r_hat_used[..., 0])
        clip_upper = torch.linalg.norm(r_hat_used, dim=-1)

    p_final_raw = p_s + r_hat_used_clipped
    p_final = F.normalize(p_final_raw, dim=-1)
    return {
        "r_hat_used": r_hat_used,
        "r_hat_used_clipped": r_hat_used_clipped,
        "p_final_raw": p_final_raw,
        "p_final": p_final,
        "clip_scale": clip_scale,
        "clip_upper": clip_upper,
        "gate_values": gate_values,
    }
