import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.runtime_spec import build_runtime_spec_from_config  # noqa: E402


def _base_config():
    return {
        "model": "meta-baseline-resdiff",
        "runtime_contract_profile": "recover",
        "n_shot": 1,
        "model_args": {
            "diffusion_args": {
                "feature_dim": 512,
                "hidden_dim": 512,
                "trunk_layers": 2,
                "trunk_heads": 1,
                "train_timesteps": 100,
                "beta_schedule": "linear",
                "beta_start": 1e-4,
                "beta_end": 2e-2,
            }
        },
        "sampling_args": {
            "supported_steps": [5, 10, 20],
            "default_steps": 10,
            "rq_weight": 0.6,
            "ro_weight": 0.4,
        },
        "loss_args": {
            "enable_clip": True,
            "clip_ratio": 0.25,
            "eps_anchor": 1e-6,
        },
        "gate_args": {
            "enable_gate": True,
            "gate_mode": "per_class_scalar",
            "update_rule_version": "gate-on-v2",
            "gate_position": "post_fusion_pre_clip_pre_normalize",
        },
        "teacher_mode": "rqro",
        "teacher_target_mode": "dual_branch",
    }


def test_runtime_spec_recover_profile_emits_v2_and_excludes_training_fields():
    runtime_spec = build_runtime_spec_from_config(_base_config())

    assert runtime_spec["checkpoint_schema_version"] == "resdiff-v2"
    assert runtime_spec["enable_gate"] is True
    assert runtime_spec["gate_mode"] == "per_class_scalar"
    assert runtime_spec["update_rule_version"] == "gate-on-v2"
    assert runtime_spec["gate_position"] == "post_fusion_pre_clip_pre_normalize"
    assert "teacher_mode" not in runtime_spec
    assert "teacher_target_mode" not in runtime_spec
    assert "w_diff" not in runtime_spec


def test_runtime_spec_official_profile_emits_v1():
    config = _base_config()
    config["runtime_contract_profile"] = "official"
    config["gate_args"]["enable_gate"] = False
    config["gate_args"]["update_rule_version"] = "v1-compatible"

    runtime_spec = build_runtime_spec_from_config(config)

    assert runtime_spec["checkpoint_schema_version"] == "resdiff-v1"
    assert runtime_spec["enable_gate"] is False
