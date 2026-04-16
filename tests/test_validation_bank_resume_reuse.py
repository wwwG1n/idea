import pathlib
import sys

import pytest
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.validation_bank import (  # noqa: E402
    build_validation_bank_manifest,
    persist_validation_bank,
)


def _make_payload(seed):
    return {
        "fast_episode_bank": torch.tensor([[[[seed, seed + 1], [seed + 2, seed + 3]]]]),
        "full_episode_bank": torch.tensor([[[[seed + 4, seed + 5], [seed + 6, seed + 7]]]]),
        "fast_latent_bank": torch.zeros(1, 1, 2, 4),
        "full_latent_bank": torch.zeros(1, 1, 2, 4),
        "teacher_conditioning_timestep_bank": torch.zeros(1, 1, 2, dtype=torch.long),
        "teacher_conditioning_noise_bank": torch.zeros(1, 1, 2, 4),
    }


def _make_manifest(payload):
    return build_validation_bank_manifest(
        payload=payload,
        bank_schema_version="bank-v1",
        bank_generator_version="generator-v1",
        dataset_name="mini-imagenet",
        split="val",
        episodic_config={"n_way": 5, "n_shot": 1, "n_query": 15, "ep_per_batch": 1},
        fast_bank_size=1,
        full_bank_size=1,
        seed_policy={"seed": 0},
        validation_eval_mode="rqro",
        validation_sampling_steps=10,
        helper_hash="helper-1",
        protocol_hash="protocol-1",
    )


def test_validation_bank_resume_reuse_rejects_content_change_for_same_bank_id(tmp_path):
    payload_a = _make_payload(1)
    manifest_a = _make_manifest(payload_a)
    persist_validation_bank(tmp_path, bank_id="bank-001", manifest=manifest_a, payload=payload_a)

    payload_b = _make_payload(9)
    manifest_b = _make_manifest(payload_b)
    with pytest.raises(FileExistsError, match="Immutable"):
        persist_validation_bank(tmp_path, bank_id="bank-001", manifest=manifest_b, payload=payload_b)
