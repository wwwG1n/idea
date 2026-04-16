import pathlib
import sys

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.prototype_teachers import (  # noqa: E402
    build_teacher_targets_from_encoded,
    reshape_query_by_class,
)


def test_reshape_query_by_class_preserves_episode_class_layout():
    h_q_flat = torch.randn(2, 15, 8)
    h_q = reshape_query_by_class(h_q_flat, n_way=5, n_query=3)
    assert h_q.shape == (2, 5, 3, 8)


def test_teacher_builder_returns_joint_episode_delta_targets():
    episode_state = {
        "p_s": torch.randn(2, 5, 8),
        "h_q_flat": torch.randn(2, 15, 8),
        "n_way": 5,
        "n_query": 3,
    }
    label = torch.arange(5).unsqueeze(1).expand(5, 3).reshape(-1).repeat(2)
    teacher_targets = build_teacher_targets_from_encoded(
        episode_state,
        label=label,
        teacher_mode="rqro",
        teacher_args={
            "overfit_lr": 1e-3,
            "overfit_steps": 2,
            "delta_reg_weight": 1e-4,
        },
        temp=torch.tensor(10.0),
    )

    assert teacher_targets["r_q"].shape == (2, 5, 8)
    assert teacher_targets["r_o"].shape == (2, 5, 8)
    assert teacher_targets["p_o"].shape == (2, 5, 8)
    assert teacher_targets["teacher_meta"]["joint_episode_delta"] is True
