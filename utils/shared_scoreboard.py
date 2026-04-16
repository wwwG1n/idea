from pathlib import Path

from .canonical_json import canonical_json_bytes
from .canonical_json import canonical_json_hash


def _with_hash(payload, hash_field):
    base = dict(payload)
    base.pop(hash_field, None)
    hashed = dict(base)
    hashed[hash_field] = canonical_json_hash(base)
    return hashed


def build_comparison_key(record):
    return {
        "model_type": record["model_type"],
        "eval_mode": record["eval_mode"],
        "sampling_steps": record["sampling_steps"],
        "n_batch": record["n_batch"],
        "ep_per_batch": record["ep_per_batch"],
        "seed": record["seed"],
        "test_epochs": record["test_epochs"],
        "scoreboard_helper_hash": record["scoreboard_helper_hash"],
        "scoreboard_protocol_version": record["scoreboard_protocol_version"],
        "episode_bank_manifest_hash": record["episode_bank_manifest_hash"],
        "episode_bank_payload_hash": record["episode_bank_payload_hash"],
        "latent_bank_manifest_hash": record["latent_bank_manifest_hash"],
        "latent_bank_payload_hash": record["latent_bank_payload_hash"],
        "latent_bank_sentinel": record["latent_bank_sentinel"],
    }


def build_evaluation_record(
    checkpoint_hash,
    model_type,
    scoreboard_helper_hash,
    scoreboard_protocol_version,
    reference_profile_hash,
    episode_bank_manifest_hash,
    episode_bank_payload_hash,
    latent_bank_manifest_hash,
    latent_bank_payload_hash,
    latent_bank_sentinel,
    eval_mode,
    sampling_steps,
    test_epochs,
    n_batch,
    ep_per_batch,
    seed,
    authority_metric_value,
    diagnostics,
    acceptance_mode,
):
    if acceptance_mode and test_epochs != 1:
        raise ValueError("Acceptance evaluation requires test_epochs=1")

    payload = {
        "evaluation_record_version": "evaluation-record-v1",
        "checkpoint_hash": checkpoint_hash,
        "model_type": model_type,
        "scoreboard_helper_hash": scoreboard_helper_hash,
        "scoreboard_protocol_version": scoreboard_protocol_version,
        "reference_profile_hash": reference_profile_hash,
        "episode_bank_manifest_hash": episode_bank_manifest_hash,
        "episode_bank_payload_hash": episode_bank_payload_hash,
        "latent_bank_manifest_hash": latent_bank_manifest_hash,
        "latent_bank_payload_hash": latent_bank_payload_hash,
        "latent_bank_sentinel": latent_bank_sentinel,
        "eval_mode": eval_mode,
        "sampling_steps": sampling_steps,
        "test_epochs": test_epochs,
        "n_batch": n_batch,
        "ep_per_batch": ep_per_batch,
        "seed": seed,
        "authority_metric_name": "exact_fixed_bank_acc",
        "authority_metric_value": authority_metric_value,
        "diagnostics": diagnostics,
    }
    payload["comparison_key"] = build_comparison_key(payload)
    return _with_hash(payload, "evaluation_record_hash")


def build_reference_profile(
    baseline_record,
    resdiff_record,
    baseline_test_config_hash,
    resdiff_test_config_hash,
    approved_reference,
):
    if baseline_record["scoreboard_helper_hash"] != resdiff_record["scoreboard_helper_hash"]:
        raise ValueError("helper hash mismatch")
    if baseline_record["scoreboard_protocol_version"] != resdiff_record["scoreboard_protocol_version"]:
        raise ValueError("protocol version mismatch")

    payload = {
        "reference_profile_version": "reference-profile-v1",
        "approved_reference": approved_reference,
        "baseline_checkpoint_hash": baseline_record["checkpoint_hash"],
        "resdiff_checkpoint_hash": resdiff_record["checkpoint_hash"],
        "baseline_test_config_hash": baseline_test_config_hash,
        "resdiff_test_config_hash": resdiff_test_config_hash,
        "recover_scoreboard_helper_hash": resdiff_record["scoreboard_helper_hash"],
        "recover_scoreboard_protocol_version": resdiff_record["scoreboard_protocol_version"],
        "test_episode_bank_manifest_hash": resdiff_record["episode_bank_manifest_hash"],
        "test_episode_bank_payload_hash": resdiff_record["episode_bank_payload_hash"],
        "test_latent_bank_manifest_hash": resdiff_record["latent_bank_manifest_hash"],
        "test_latent_bank_payload_hash": resdiff_record["latent_bank_payload_hash"],
        "baseline_latent_bank_sentinel": baseline_record["latent_bank_sentinel"],
        "sampling_steps": resdiff_record["sampling_steps"],
        "eval_mode": resdiff_record["eval_mode"],
        "test_epochs": resdiff_record["test_epochs"],
        "n_batch": resdiff_record["n_batch"],
        "ep_per_batch": resdiff_record["ep_per_batch"],
        "seed": resdiff_record["seed"],
        "exact_baseline_reference_metric": baseline_record["authority_metric_value"],
        "exact_resdiff_reference_metric": resdiff_record["authority_metric_value"],
        "baseline_comparison_key": baseline_record["comparison_key"],
        "resdiff_comparison_key": resdiff_record["comparison_key"],
    }
    return _with_hash(payload, "reference_profile_hash")


def build_comparison_manifest(evaluation_record, reference_profile):
    expected_key = reference_profile["resdiff_comparison_key"]
    current_key = evaluation_record["comparison_key"]
    if current_key != expected_key:
        raise ValueError("comparison_key mismatch")

    compare_result = {
        "beats_resdiff_reference": evaluation_record["authority_metric_value"]
        > reference_profile["exact_resdiff_reference_metric"],
        "meets_or_beats_baseline_reference": evaluation_record["authority_metric_value"]
        >= reference_profile["exact_baseline_reference_metric"],
    }
    payload = {
        "comparison_manifest_version": "comparison-manifest-v1",
        "evaluation_record_hash": evaluation_record["evaluation_record_hash"],
        "reference_profile_hash": reference_profile["reference_profile_hash"],
        "comparison_key": current_key,
        "helper_hash": evaluation_record["scoreboard_helper_hash"],
        "protocol_version": evaluation_record["scoreboard_protocol_version"],
        "compare_result": compare_result,
    }
    return _with_hash(payload, "comparison_manifest_hash")


def _persist_canonical_json(root_dir, subdir, artifact_id, payload):
    root_dir = Path(root_dir)
    path = root_dir / subdir / "{}.json".format(artifact_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = canonical_json_bytes(payload)
    if path.exists():
        existing = path.read_bytes()
        if existing != content:
            raise FileExistsError("Immutable artifact already exists with different content: {}".format(path))
        return path
    path.write_bytes(content)
    return path


def persist_evaluation_record(root_dir, eval_id, record):
    return _persist_canonical_json(root_dir, "evaluations", eval_id, record)


def persist_reference_profile(root_dir, profile_id, profile):
    return _persist_canonical_json(root_dir, "reference_profiles", profile_id, profile)


def persist_comparison_manifest(root_dir, comparison_id, manifest):
    return _persist_canonical_json(root_dir, "comparisons", comparison_id, manifest)
