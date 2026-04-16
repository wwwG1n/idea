import io
from pathlib import Path

import numpy as np
import torch

from .canonical_json import canonical_json_bytes, canonical_json_hash


def _payload_bytes(payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def payload_hash(payload):
    import hashlib

    return hashlib.sha256(_payload_bytes(payload)).hexdigest()


def sample_episode_index_bank(label, n_batch, n_cls, n_per, ep_per_batch, seed):
    rng = np.random.RandomState(seed)
    label = np.array(label)
    catlocs = [np.argwhere(label == c).reshape(-1) for c in range(max(label) + 1)]

    batches = []
    for _ in range(n_batch):
        batch = []
        for _ in range(ep_per_batch):
            episode = []
            classes = rng.choice(len(catlocs), n_cls, replace=False)
            for c in classes:
                indices = rng.choice(catlocs[c], n_per, replace=False)
                episode.append(torch.from_numpy(indices))
            batch.append(torch.stack(episode))
        batches.append(torch.stack(batch))
    return torch.stack(batches)


def build_default_validation_bank_payload(
    label,
    fast_bank_size,
    full_bank_size,
    n_way,
    n_per,
    ep_per_batch,
    feature_dim,
    train_timesteps,
    seed,
):
    latent_gen_fast = torch.Generator().manual_seed(seed + 11)
    latent_gen_full = torch.Generator().manual_seed(seed + 17)
    teacher_t_gen = torch.Generator().manual_seed(seed + 23)
    teacher_noise_gen = torch.Generator().manual_seed(seed + 29)
    fast_episode_bank = sample_episode_index_bank(
        label=label,
        n_batch=fast_bank_size,
        n_cls=n_way,
        n_per=n_per,
        ep_per_batch=ep_per_batch,
        seed=seed,
    )
    full_episode_bank = sample_episode_index_bank(
        label=label,
        n_batch=full_bank_size,
        n_cls=n_way,
        n_per=n_per,
        ep_per_batch=ep_per_batch,
        seed=seed + 1,
    )
    fast_latent_bank = torch.randn(
        fast_bank_size, ep_per_batch, n_way, feature_dim, generator=latent_gen_fast
    )
    full_latent_bank = torch.randn(
        full_bank_size, ep_per_batch, n_way, feature_dim, generator=latent_gen_full
    )
    teacher_conditioning_timestep_bank = torch.randint(
        low=0,
        high=train_timesteps,
        size=(full_bank_size, ep_per_batch, n_way),
        generator=teacher_t_gen,
    )
    teacher_conditioning_noise_bank = torch.randn(
        full_bank_size, ep_per_batch, n_way, feature_dim, generator=teacher_noise_gen
    )
    return {
        "fast_episode_bank": fast_episode_bank,
        "full_episode_bank": full_episode_bank,
        "fast_latent_bank": fast_latent_bank,
        "full_latent_bank": full_latent_bank,
        "teacher_conditioning_timestep_bank": teacher_conditioning_timestep_bank,
        "teacher_conditioning_noise_bank": teacher_conditioning_noise_bank,
    }


def build_validation_bank_manifest(
    payload,
    bank_schema_version,
    bank_generator_version,
    dataset_name,
    split,
    episodic_config,
    fast_bank_size,
    full_bank_size,
    seed_policy,
    validation_eval_mode,
    validation_sampling_steps,
    helper_hash,
    protocol_hash,
):
    manifest = {
        "bank_schema_version": bank_schema_version,
        "bank_generator_version": bank_generator_version,
        "dataset": dataset_name,
        "split": split,
        "episodic_config": episodic_config,
        "fast_bank_size": fast_bank_size,
        "full_bank_size": full_bank_size,
        "seed_policy": seed_policy,
        "validation_eval_mode": validation_eval_mode,
        "validation_sampling_steps": validation_sampling_steps,
        "payload_hash": payload_hash(payload),
        "helper_hash": helper_hash,
        "protocol_hash": protocol_hash,
    }
    manifest["manifest_hash"] = canonical_json_hash(manifest)
    return manifest


def persist_validation_bank(root_dir, bank_id, manifest, payload, bank_kind="validation_banks"):
    root_dir = Path(root_dir)
    bank_dir = root_dir / bank_kind / bank_id
    bank_dir.mkdir(parents=True, exist_ok=True)

    payload_path = bank_dir / "payload.pt"
    payload_bytes = _payload_bytes(payload)
    if payload_path.exists():
        existing = payload_path.read_bytes()
        if existing != payload_bytes:
            raise FileExistsError("Immutable validation bank already exists with different payload")
    else:
        payload_path.write_bytes(payload_bytes)

    manifest_path = bank_dir / "manifest.json"
    manifest_bytes = canonical_json_bytes(manifest)
    if manifest_path.exists():
        existing_manifest = manifest_path.read_bytes()
        if existing_manifest != manifest_bytes:
            raise FileExistsError("Immutable validation bank already exists with different manifest")
    else:
        manifest_path.write_bytes(manifest_bytes)

    return bank_dir
