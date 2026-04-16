import pathlib
import sys

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.shared_scoreboard import (  # noqa: E402
    build_comparison_manifest,
    build_evaluation_record,
    build_reference_profile,
    persist_comparison_manifest,
)


def _build_record(checkpoint_hash, model_type, eval_mode, sampling_steps, value):
    return build_evaluation_record(
        checkpoint_hash=checkpoint_hash,
        model_type=model_type,
        scoreboard_helper_hash="helper-1",
        scoreboard_protocol_version="scoreboard-v1",
        reference_profile_hash=None,
        episode_bank_manifest_hash="ep-manifest",
        episode_bank_payload_hash="ep-payload",
        latent_bank_manifest_hash="latent-manifest" if model_type != "meta-baseline" else None,
        latent_bank_payload_hash="latent-payload" if model_type != "meta-baseline" else None,
        latent_bank_sentinel="baseline-no-latent-bank" if model_type == "meta-baseline" else None,
        eval_mode=eval_mode,
        sampling_steps=sampling_steps,
        test_epochs=1,
        n_batch=200,
        ep_per_batch=4,
        seed=0,
        authority_metric_value=value,
        diagnostics={},
        acceptance_mode=True,
    )


def test_comparison_manifest_requires_matching_comparison_key():
    baseline_record = _build_record("baseline-ckpt", "meta-baseline", "cos", 0, 0.5891)
    resdiff_reference = _build_record("resdiff-ref", "meta-baseline-resdiff", "rqro", 10, 0.6000)
    profile = build_reference_profile(
        baseline_record=baseline_record,
        resdiff_record=resdiff_reference,
        baseline_test_config_hash="baseline-config",
        resdiff_test_config_hash="resdiff-config",
        approved_reference=True,
    )
    current_record = _build_record("resdiff-cur", "meta-baseline-resdiff", "rqro", 10, 0.6123)

    manifest = build_comparison_manifest(current_record, profile)
    assert manifest["compare_result"]["beats_resdiff_reference"] is True
    assert manifest["comparison_manifest_hash"]

    mismatched_record = _build_record("resdiff-cur", "meta-baseline-resdiff", "rqro", 5, 0.6123)
    with pytest.raises(ValueError, match="comparison_key"):
        build_comparison_manifest(mismatched_record, profile)


def test_comparison_manifest_persists_under_stable_comparisons_directory(tmp_path):
    baseline_record = _build_record("baseline-ckpt", "meta-baseline", "cos", 0, 0.5891)
    resdiff_reference = _build_record("resdiff-ref", "meta-baseline-resdiff", "rqro", 10, 0.6000)
    profile = build_reference_profile(
        baseline_record=baseline_record,
        resdiff_record=resdiff_reference,
        baseline_test_config_hash="baseline-config",
        resdiff_test_config_hash="resdiff-config",
        approved_reference=True,
    )
    current_record = _build_record("resdiff-cur", "meta-baseline-resdiff", "rqro", 10, 0.6123)
    manifest = build_comparison_manifest(current_record, profile)

    path = persist_comparison_manifest(tmp_path, comparison_id="cmp-001", manifest=manifest)
    assert path.parent.name == "comparisons"
    assert path.name == "cmp-001.json"
