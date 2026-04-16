import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.shared_scoreboard import (  # noqa: E402
    build_evaluation_record,
    build_reference_profile,
    persist_reference_profile,
)


def test_locked_reference_profile_locks_baseline_and_resdiff_records():
    baseline_record = build_evaluation_record(
        checkpoint_hash="baseline-ckpt",
        model_type="meta-baseline",
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash=None,
        episode_bank_manifest_hash="ep-manifest",
        episode_bank_payload_hash="ep-payload",
        latent_bank_manifest_hash=None,
        latent_bank_payload_hash=None,
        latent_bank_sentinel="baseline-no-latent-bank",
        eval_mode="cos",
        sampling_steps=0,
        test_epochs=1,
        n_batch=200,
        ep_per_batch=4,
        seed=0,
        authority_metric_value=0.5891,
        diagnostics={},
        acceptance_mode=True,
    )
    resdiff_record = build_evaluation_record(
        checkpoint_hash="resdiff-ckpt",
        model_type="meta-baseline-resdiff",
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash=None,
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

    profile = build_reference_profile(
        baseline_record=baseline_record,
        resdiff_record=resdiff_record,
        baseline_test_config_hash="baseline-config",
        resdiff_test_config_hash="resdiff-config",
        approved_reference=True,
    )

    assert profile["approved_reference"] is True
    assert profile["exact_baseline_reference_metric"] == 0.5891
    assert profile["exact_resdiff_reference_metric"] == 0.6123
    assert profile["baseline_latent_bank_sentinel"] == "baseline-no-latent-bank"
    assert profile["reference_profile_hash"]


def test_reference_profile_persists_under_stable_reference_profile_directory(tmp_path):
    baseline_record = build_evaluation_record(
        checkpoint_hash="baseline-ckpt",
        model_type="meta-baseline",
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash=None,
        episode_bank_manifest_hash="ep-manifest",
        episode_bank_payload_hash="ep-payload",
        latent_bank_manifest_hash=None,
        latent_bank_payload_hash=None,
        latent_bank_sentinel="baseline-no-latent-bank",
        eval_mode="cos",
        sampling_steps=0,
        test_epochs=1,
        n_batch=200,
        ep_per_batch=4,
        seed=0,
        authority_metric_value=0.5891,
        diagnostics={},
        acceptance_mode=True,
    )
    resdiff_record = build_evaluation_record(
        checkpoint_hash="resdiff-ckpt",
        model_type="meta-baseline-resdiff",
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash=None,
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
    profile = build_reference_profile(
        baseline_record=baseline_record,
        resdiff_record=resdiff_record,
        baseline_test_config_hash="baseline-config",
        resdiff_test_config_hash="resdiff-config",
        approved_reference=True,
    )

    path = persist_reference_profile(tmp_path, profile_id="profile-001", profile=profile)
    assert path.parent.name == "reference_profiles"
    assert path.name == "profile-001.json"
