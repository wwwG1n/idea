import json
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.recover_artifacts import (  # noqa: E402
    build_selection_metadata,
    persist_selection_metadata,
)


def test_selection_metadata_persisted_as_canonical_immutable_artifact(tmp_path):
    metadata = build_selection_metadata(
        selection_protocol_version="selection-v1",
        headline_metric_name="val_support_only_acc_full",
        validation_eval_mode="rqro",
        validation_sampling_steps=10,
        validation_bank_manifest_hash="m123",
        validation_bank_payload_hash="p123",
        best_checkpoint_update_rule="max(val_support_only_acc_full)",
        helper_hash="helper-1",
        protocol_hash="protocol-1",
    )

    artifact_path = persist_selection_metadata(
        root_dir=tmp_path,
        selection_id="sel-001",
        metadata=metadata,
    )

    stored = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact_path.name == "sel-001.json"
    assert artifact_path.parent.name == "selection_metadata"
    assert stored["selection_metadata_hash"] == metadata["selection_metadata_hash"]
    assert stored["protocol_hash"] == "protocol-1"
    assert stored["selection_protocol_version"] == "selection-v1"
