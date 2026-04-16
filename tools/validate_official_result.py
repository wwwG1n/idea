import argparse
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils
from utils.runtime_spec import build_critical_config_fingerprint, canonical_config_hash


def validate_official_checkpoint(raw_ckpt, expected_config, expected_profile="baseline_valonly"):
    ckpt_config = raw_ckpt.get("config") or {}
    profile = ckpt_config.get("official_result_profile")
    if profile != expected_profile:
        raise SystemExit(
            "Rejected: checkpoint official_result_profile must be {} (got {})".format(
                expected_profile, profile
            )
        )

    ckpt_hash = canonical_config_hash(ckpt_config)
    expected_hash = canonical_config_hash(expected_config)
    if ckpt_hash != expected_hash:
        raise SystemExit("Rejected: canonical_config_hash mismatch")

    ckpt_fingerprint = build_critical_config_fingerprint(ckpt_config)
    expected_fingerprint = build_critical_config_fingerprint(expected_config)
    if ckpt_fingerprint != expected_fingerprint:
        raise SystemExit("Rejected: critical_config_fingerprint mismatch")

    return {"profile": profile, "canonical_config_hash": expected_hash}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="./configs/train_meta_mini_valonly.yaml")
    args = parser.parse_args()

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    expected_config = utils.load_yaml_config(args.config)
    result = validate_official_checkpoint(
        raw_ckpt,
        expected_config,
        expected_profile="baseline_valonly",
    )
    print(
        "Official result checkpoint accepted: profile={} hash={}".format(
            result["profile"], result["canonical_config_hash"]
        )
    )


if __name__ == "__main__":
    main()
