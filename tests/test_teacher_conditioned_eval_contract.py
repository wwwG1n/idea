import pathlib
import sys

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.shared_finalize import finalize_prototypes, fuse_residuals_by_mode  # noqa: E402


def test_teacher_conditioned_fused_path_uses_weighted_residual_then_gate_then_finalize():
    p_s = torch.tensor([[[3.0, 4.0]]], dtype=torch.float32)
    r_q = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32)
    r_o = torch.tensor([[[0.0, 1.0]]], dtype=torch.float32)

    fused = fuse_residuals_by_mode(
        eval_mode="rqro",
        r_hat_q=r_q,
        r_hat_o=r_o,
        rq_weight=0.6,
        ro_weight=0.4,
    )
    finalized = finalize_prototypes(
        p_s=p_s,
        fused_residual=fused,
        enable_clip=False,
        clip_ratio=0.25,
        eps_anchor=1e-6,
        enable_gate=True,
        gate_values=torch.full((1, 1), 0.5),
        gate_position="post_fusion_pre_clip_pre_normalize",
    )

    expected_raw = p_s + 0.5 * (0.6 * r_q + 0.4 * r_o)
    expected = torch.nn.functional.normalize(expected_raw, dim=-1)

    assert torch.allclose(finalized["r_hat_used"], 0.5 * (0.6 * r_q + 0.4 * r_o))
    assert torch.allclose(finalized["p_final_raw"], expected_raw)
    assert torch.allclose(finalized["p_final"], expected)


def test_teacher_conditioned_branch_semantics_follow_eval_mode():
    r_q = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32)
    r_o = torch.tensor([[[0.0, 1.0]]], dtype=torch.float32)

    assert torch.allclose(
        fuse_residuals_by_mode("rq", r_q, r_o, rq_weight=0.6, ro_weight=0.4),
        r_q,
    )
    assert torch.allclose(
        fuse_residuals_by_mode("ro", r_q, r_o, rq_weight=0.6, ro_weight=0.4),
        r_o,
    )
