import torch
import torch.nn.functional as F


def _relative_upper_bound(p_s, clip_ratio, eps_anchor):
    anchor_norm = torch.linalg.norm(p_s, dim=-1)
    return clip_ratio * torch.clamp(anchor_norm, min=eps_anchor)


def relative_clip_residual(r_hat, p_s, clip_ratio=0.25, eps_anchor=1e-6):
    upper = _relative_upper_bound(p_s, clip_ratio=clip_ratio, eps_anchor=eps_anchor)
    residual_norm = torch.linalg.norm(r_hat, dim=-1)
    scale = torch.ones_like(residual_norm)
    mask = residual_norm > upper
    scale[mask] = upper[mask] / (residual_norm[mask] + 1e-12)
    clipped = r_hat * scale.unsqueeze(-1)
    return clipped, scale, upper


def compute_norm_penalty(r_hat, p_s, clip_ratio=0.25, eps_anchor=1e-6):
    upper = _relative_upper_bound(p_s, clip_ratio=clip_ratio, eps_anchor=eps_anchor)
    residual_norm = torch.linalg.norm(r_hat, dim=-1)
    return F.relu(residual_norm - upper).pow(2).mean()


def compute_diffusion_loss(branch_outputs, eps_flat, eval_mode):
    losses = []
    eps_target = eps_flat.view(-1, eps_flat.shape[-1])
    if eval_mode in ("rq", "rqro"):
        losses.append(F.mse_loss(branch_outputs["eps_hat_q"].view(-1, eps_target.shape[-1]), eps_target))
    if eval_mode in ("ro", "rqro"):
        losses.append(F.mse_loss(branch_outputs["eps_hat_o"].view(-1, eps_target.shape[-1]), eps_target))
    return torch.stack(losses).mean() if losses else eps_flat.new_tensor(0.0)


def compute_residual_loss(branch_outputs, teacher_targets, eval_mode):
    losses = []
    if eval_mode in ("rq", "rqro"):
        losses.append(F.smooth_l1_loss(branch_outputs["r_hat_q"], teacher_targets["r_q"]))
    if eval_mode in ("ro", "rqro"):
        losses.append(F.smooth_l1_loss(branch_outputs["r_hat_o"], teacher_targets["r_o"]))
    return torch.stack(losses).mean() if losses else next(iter(branch_outputs.values())).new_tensor(0.0)


def compute_monotonic_loss(logits_refined, logits_base_detached, label):
    ce_refined = F.cross_entropy(logits_refined, label)
    ce_base = F.cross_entropy(logits_base_detached, label)
    return F.relu(ce_refined - ce_base), ce_base.detach(), ce_refined.detach()


def aggregate_losses(
    logits_refined,
    logits_base_detached,
    label,
    branch_outputs,
    teacher_targets,
    eps_flat,
    eval_mode,
    loss_args,
):
    loss_args = dict(loss_args)
    clip_ratio = loss_args.get("clip_ratio", 0.25)
    eps_anchor = loss_args.get("eps_anchor", 1e-6)
    w_cls = loss_args.get("w_cls", 1.0)
    w_diff = loss_args.get("w_diff", 1.0)
    w_res = loss_args.get("w_res", 1.0)
    w_mono = loss_args.get("w_mono", 0.2)
    w_norm = loss_args.get("w_norm", 0.1)

    r_hat_used = branch_outputs["r_hat_used"]
    p_s = teacher_targets["p_s"]

    loss_cls = F.cross_entropy(logits_refined, label)
    loss_diff = compute_diffusion_loss(branch_outputs, eps_flat, eval_mode)
    loss_res = compute_residual_loss(branch_outputs, teacher_targets, eval_mode)

    if loss_args.get("enable_mono", True):
        loss_mono, ce_base, ce_refined = compute_monotonic_loss(logits_refined, logits_base_detached, label)
    else:
        loss_mono = logits_refined.new_tensor(0.0)
        ce_base = F.cross_entropy(logits_base_detached, label).detach()
        ce_refined = loss_cls.detach()

    if loss_args.get("enable_norm", True):
        loss_norm = compute_norm_penalty(r_hat_used, p_s, clip_ratio=clip_ratio, eps_anchor=eps_anchor)
    else:
        loss_norm = logits_refined.new_tensor(0.0)

    total = (
        w_cls * loss_cls
        + w_diff * loss_diff
        + w_res * loss_res
        + w_mono * loss_mono
        + w_norm * loss_norm
    )

    clipped, scale, upper = relative_clip_residual(
        r_hat_used, p_s, clip_ratio=clip_ratio, eps_anchor=eps_anchor
    )
    return total, {
        "loss_cls": loss_cls.detach().item(),
        "loss_diff": loss_diff.detach().item(),
        "loss_res": loss_res.detach().item(),
        "loss_mono": loss_mono.detach().item(),
        "loss_norm": loss_norm.detach().item(),
    }, {
        "ce_base": ce_base.item(),
        "ce_refined": ce_refined.item(),
        "residual_norm_before_clip": torch.linalg.norm(r_hat_used, dim=-1).mean().detach().item(),
        "residual_norm_after_clip": torch.linalg.norm(clipped, dim=-1).mean().detach().item(),
        "clip_scale_mean": scale.mean().detach().item(),
        "clip_upper_mean": upper.mean().detach().item(),
    }
