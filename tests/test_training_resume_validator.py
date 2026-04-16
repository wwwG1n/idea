import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.checkpoint_contracts import build_training_resume_fingerprint  # noqa: E402


def test_training_resume_fingerprint_depends_on_selection_and_bank_hashes():
    payload_a = {
        "optimizer": "sgd",
        "base_lr": 1e-3,
        "weight_decay": 5e-4,
        "scheduler": {"type": "none"},
        "optimizer_group_signature": {"groups": [{"role": "encoder"}]},
        "freeze_encoder": False,
        "freeze_temp": False,
        "encoder_lr_mult": 1.0,
        "teacher_mode": "rqro",
        "teacher_target_mode": "dual_branch",
        "w_diff_rq": 1.0,
        "w_diff_ro": 1.0,
        "w_res_rq": 1.0,
        "w_res_ro": 1.0,
        "validation_eval_mode": "rqro",
        "validation_sampling_steps": 10,
        "validation_bank_manifest_hash": "manifest-a",
        "validation_bank_payload_hash": "payload-a",
        "selection_metadata_hash": "selection-a",
        "warm_start_provenance_hash": "prov-a",
        "gate_warmup_epochs": 0,
        "mono_warmup_epochs": 0,
    }
    payload_b = dict(payload_a)
    payload_b["selection_metadata_hash"] = "selection-b"

    assert build_training_resume_fingerprint(payload_a) != build_training_resume_fingerprint(payload_b)
