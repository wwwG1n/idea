import json
from pathlib import Path

from .canonical_json import canonical_json_bytes, canonical_json_hash


def _with_self_hash(payload, hash_field):
    base = dict(payload)
    base.pop(hash_field, None)
    hashed = dict(base)
    hashed[hash_field] = canonical_json_hash(base)
    return hashed


def _write_immutable_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = canonical_json_bytes(payload)
    if path.exists():
        existing = path.read_bytes()
        if existing != content:
            raise FileExistsError("Immutable artifact already exists with different content: {}".format(path))
        return path
    path.write_bytes(content)
    return path


def build_selection_metadata(
    selection_protocol_version,
    headline_metric_name,
    validation_eval_mode,
    validation_sampling_steps,
    validation_bank_manifest_hash,
    validation_bank_payload_hash,
    best_checkpoint_update_rule,
    helper_hash,
    protocol_hash,
):
    payload = {
        "selection_protocol_version": selection_protocol_version,
        "headline_metric_name": headline_metric_name,
        "validation_eval_mode": validation_eval_mode,
        "validation_sampling_steps": validation_sampling_steps,
        "validation_bank_manifest_hash": validation_bank_manifest_hash,
        "validation_bank_payload_hash": validation_bank_payload_hash,
        "best_checkpoint_update_rule": best_checkpoint_update_rule,
        "helper_hash": helper_hash,
        "protocol_hash": protocol_hash,
    }
    return _with_self_hash(payload, "selection_metadata_hash")


def persist_selection_metadata(root_dir, selection_id, metadata):
    root_dir = Path(root_dir)
    artifact_path = root_dir / "selection_metadata" / "{}.json".format(selection_id)
    return _write_immutable_json(artifact_path, metadata)


def load_canonical_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
