import pathlib
import sys

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.validation_bank import (  # noqa: E402
    build_validation_bank_manifest,
    persist_validation_bank,
    sample_episode_index_bank,
)


def test_validation_bank_persistence_saves_manifest_and_payload(tmp_path):
    payload = {
        "fast_episode_bank": torch.tensor([[[[1, 2], [3, 4]]]]),
        "full_episode_bank": torch.tensor([[[[5, 6], [7, 8]]]]),
        "fast_latent_bank": torch.zeros(1, 1, 2, 4),
        "full_latent_bank": torch.zeros(1, 1, 2, 4),
        "teacher_conditioning_timestep_bank": torch.zeros(1, 1, 2, dtype=torch.long),
        "teacher_conditioning_noise_bank": torch.zeros(1, 1, 2, 4),
    }
    manifest = build_validation_bank_manifest(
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

    bank_dir = persist_validation_bank(tmp_path, bank_id="bank-001", manifest=manifest, payload=payload)

    assert (bank_dir / "manifest.json").is_file()
    assert (bank_dir / "payload.pt").is_file()
    assert manifest["manifest_hash"]
    assert manifest["payload_hash"]


def test_episode_index_bank_sampling_is_seed_stable():
    labels = [0] * 10 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10
    bank_a = sample_episode_index_bank(
        label=labels,
        n_batch=2,
        n_cls=5,
        n_per=2,
        ep_per_batch=1,
        seed=7,
    )
    bank_b = sample_episode_index_bank(
        label=labels,
        n_batch=2,
        n_cls=5,
        n_per=2,
        ep_per_batch=1,
        seed=7,
    )
    assert torch.equal(bank_a, bank_b)
