import pathlib
import sys

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.shared_scoreboard import build_evaluation_record, persist_evaluation_record  # noqa: E402


def test_shared_recover_scoreboard_uses_exact_fixed_bank_acc_as_authority_metric():
    record = build_evaluation_record(
        checkpoint_hash="ckpt-1",
        model_type="meta-baseline-resdiff",
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash="ref-1",
        episode_bank_manifest_hash="ep-manifest",
        episode_bank_payload_hash="ep-payload",
        latent_bank_manifest_hash="latent-manifest",
        latent_bank_payload_hash="latent-payload",
        latent_bank_sentinel=None,
        eval_mode="rqro",
        sampling_steps=10,
        test_epochs=1,
        n_batch=200,
        ep_per_batch=4,
        seed=0,
        authority_metric_value=0.6123,
        diagnostics={"bootstrap_ci": [0.58, 0.64]},
        acceptance_mode=True,
    )

    assert record["authority_metric_name"] == "exact_fixed_bank_acc"
    assert record["authority_metric_value"] == 0.6123
    assert record["evaluation_record_hash"]


def test_evaluation_record_persists_under_stable_evaluations_directory(tmp_path):
    record = build_evaluation_record(
        checkpoint_hash="ckpt-1",
        model_type="meta-baseline-resdiff",
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash="ref-1",
        episode_bank_manifest_hash="ep-manifest",
        episode_bank_payload_hash="ep-payload",
        latent_bank_manifest_hash="latent-manifest",
        latent_bank_payload_hash="latent-payload",
        latent_bank_sentinel=None,
        eval_mode="rqro",
        sampling_steps=10,
        test_epochs=1,
        n_batch=200,
        ep_per_batch=4,
        seed=0,
        authority_metric_value=0.6123,
        diagnostics={},
        acceptance_mode=True,
    )

    path = persist_evaluation_record(tmp_path, eval_id="eval-001", record=record)
    assert path.parent.name == "evaluations"
    assert path.name == "eval-001.json"


def test_shared_recover_scoreboard_rejects_acceptance_when_test_epochs_exceeds_one():
    with pytest.raises(ValueError, match="test_epochs=1"):
        build_evaluation_record(
            checkpoint_hash="ckpt-1",
            model_type="meta-baseline-resdiff",
            scoreboard_helper_hash="helper-1",
            scoreboard_protocol_version="scoreboard-v1",
            reference_profile_hash="ref-1",
            episode_bank_manifest_hash="ep-manifest",
            episode_bank_payload_hash="ep-payload",
            latent_bank_manifest_hash="latent-manifest",
            latent_bank_payload_hash="latent-payload",
            latent_bank_sentinel=None,
            eval_mode="rqro",
            sampling_steps=10,
            test_epochs=10,
            n_batch=200,
            ep_per_batch=4,
            seed=0,
            authority_metric_value=0.6123,
            diagnostics={},
            acceptance_mode=True,
        )
