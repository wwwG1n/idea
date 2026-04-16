import torch
import torch.nn.functional as F

import utils


def reshape_query_by_class(h_q_flat, n_way, n_query):
    return h_q_flat.view(h_q_flat.shape[0], n_way, n_query, h_q_flat.shape[-1])


def build_query_teacher(h_q_flat, p_s, n_way, n_query):
    h_q = reshape_query_by_class(h_q_flat, n_way=n_way, n_query=n_query)
    p_q = h_q.mean(dim=2)
    r_q = p_q - p_s
    return {"h_q_grouped": h_q, "p_q": p_q.detach(), "r_q": r_q.detach()}


def _resolve_temp_value(temp, device):
    if isinstance(temp, torch.Tensor):
        return temp.detach().to(device)
    return torch.tensor(float(temp), device=device)


def build_overfit_delta_teacher(
    p_s,
    h_q_flat,
    label,
    temp,
    n_way,
    n_query,
    lr=1e-3,
    steps=10,
    reg_weight=1e-4,
):
    device = p_s.device
    temp_value = _resolve_temp_value(temp, device)
    delta = torch.zeros_like(p_s, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    h_q_norm = F.normalize(h_q_flat.detach(), dim=-1)

    for _ in range(steps):
        optimizer.zero_grad()
        p_o = p_s.detach() + delta
        p_o_norm = F.normalize(p_o, dim=-1)
        logits = utils.compute_logits(h_q_norm, p_o_norm, metric="dot", temp=temp_value)
        loss = F.cross_entropy(logits.view(-1, n_way), label) + reg_weight * delta.pow(2).sum(dim=-1).mean()
        loss.backward()
        optimizer.step()

    delta_final = delta.detach()
    return {
        "p_o": (p_s.detach() + delta_final),
        "r_o": delta_final,
        "delta_o": delta_final,
    }


def build_teacher_targets_from_encoded(episode_state, label, teacher_mode, teacher_args, temp):
    p_s = episode_state["p_s"].detach()
    n_way = episode_state["n_way"]
    n_query = episode_state["n_query"]
    h_q_flat = episode_state["h_q_flat"].detach()

    query_teacher = build_query_teacher(h_q_flat, p_s, n_way=n_way, n_query=n_query)
    teacher_targets = {
        "p_s": p_s,
        "p_q": query_teacher["p_q"],
        "r_q": torch.zeros_like(p_s),
        "p_o": p_s.detach().clone(),
        "r_o": torch.zeros_like(p_s),
        "teacher_meta": {
            "teacher_mode": teacher_mode,
            "joint_episode_delta": True,
            "overfit_lr": teacher_args["overfit_lr"],
            "overfit_steps": teacher_args["overfit_steps"],
            "delta_reg_weight": teacher_args["delta_reg_weight"],
        },
    }

    if teacher_mode in ("rq", "rqro"):
        teacher_targets["r_q"] = query_teacher["r_q"]

    if teacher_mode in ("ro", "rqro"):
        overfit_teacher = build_overfit_delta_teacher(
            p_s,
            h_q_flat,
            label,
            temp=temp,
            n_way=n_way,
            n_query=n_query,
            lr=teacher_args["overfit_lr"],
            steps=teacher_args["overfit_steps"],
            reg_weight=teacher_args["delta_reg_weight"],
        )
        teacher_targets["p_o"] = overfit_teacher["p_o"]
        teacher_targets["r_o"] = overfit_teacher["r_o"]

    return teacher_targets
