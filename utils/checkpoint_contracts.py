import copy
import io

import torch

from .canonical_json import canonical_json_hash


CHECKPOINT_ROLE_TO_PATH_KEY = {
    "resume_resdiff": "load",
    "warmstart_baseline": "load_baseline_ckpt",
    "migrate_resdiff": "load_resdiff_migration_ckpt",
}

MIGRATION_ROUTES = {
    "resdiff_v1_to_resdiff_v2_gate_on": {
        "migration_route_schema_version": "route-schema-v1",
        "shared_key_prefixes": (
            "encoder.",
            "temp",
            "diffusion_core.condition_encoder.",
            "diffusion_core.residual_proj.",
            "diffusion_core.head_q.",
            "diffusion_core.head_o.",
        ),
        "allowed_fresh_init_prefixes": ("gate_head.",),
        "rename_map": {},
        "unexpected_shared_keys_policy": "skip_and_report",
        "semantic_role_map_before": {"gate": None},
        "semantic_role_map_after": {"gate": "per_class_scalar"},
    }
}


def normalize_state_dict_keys(state_dict):
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        normalized[key] = value
    return normalized


def resolve_load_contract(config):
    specified = []
    for role, key in CHECKPOINT_ROLE_TO_PATH_KEY.items():
        path = config.get(key)
        if path:
            specified.append((role, key, path))
    if len(specified) > 1:
        raise ValueError("load paths are mutually exclusive")
    if not specified:
        return None

    role_from_path, key, path = specified[0]
    checkpoint_role = config.get("checkpoint_role")
    if checkpoint_role != role_from_path:
        raise ValueError("checkpoint_role must be {} when using {}".format(role_from_path, key))
    return {"checkpoint_role": checkpoint_role, "path_key": key, "path": path}


def _shape_fingerprint(state_dict):
    return {key: list(value.shape) for key, value in sorted(state_dict.items())}


def validate_baseline_warmstart_checkpoint(raw_ckpt, target_model_args):
    if raw_ckpt.get("model") != "meta-baseline":
        raise ValueError("baseline warm-start checkpoint must be meta-baseline")

    model_args = raw_ckpt.get("model_args") or {}
    source_method = model_args.get("method", "cos")
    target_method = target_model_args.get("method", "cos")
    source_temp_learnable = bool(model_args.get("temp_learnable", True))
    target_temp_learnable = bool(target_model_args.get("temp_learnable", True))
    if model_args.get("encoder") != target_model_args.get("encoder"):
        raise ValueError("encoder architecture mismatch")
    if source_method != target_method:
        raise ValueError("method mismatch")
    if source_temp_learnable != target_temp_learnable:
        raise ValueError("temp learnable semantics mismatch")
    source_canonical_config_hash = raw_ckpt.get("canonical_config_hash")

    normalized_sd = normalize_state_dict_keys(raw_ckpt.get("model_sd") or {})
    if any(key.startswith("classifier.") for key in normalized_sd):
        raise ValueError("baseline warm-start checkpoint must be meta-baseline, not classifier")
    if any(key.startswith("diffusion_core.") for key in normalized_sd):
        raise ValueError("resdiff checkpoint cannot be used for baseline warm-start")
    if not any(key.startswith("encoder.") for key in normalized_sd):
        raise ValueError("baseline checkpoint missing encoder weights")

    return {
        "normalized_model_sd": normalized_sd,
        "state_dict_shape_fingerprint": _shape_fingerprint(normalized_sd),
        "source_canonical_config_hash": source_canonical_config_hash,
    }


def _matches_prefix(key, prefixes):
    return any(key == prefix or key.startswith(prefix) for prefix in prefixes)


def apply_migration_route(source_ckpt, target_state, route_id):
    if route_id not in MIGRATION_ROUTES:
        raise ValueError("Unknown migration route: {}".format(route_id))

    route = MIGRATION_ROUTES[route_id]
    source_state = normalize_state_dict_keys(source_ckpt.get("model_sd") or {})
    migrated = copy.deepcopy(target_state)
    report = {
        "loaded_keys": [],
        "skipped_keys": [],
        "fresh_init_keys": [],
        "missing_shared_keys": [],
        "renamed_keys_applied": [],
    }

    consumed_source_keys = set()
    for key in target_state:
        if _matches_prefix(key, route["allowed_fresh_init_prefixes"]):
            report["fresh_init_keys"].append(key)
            continue

        source_key = None
        for old_key, new_key in route["rename_map"].items():
            if new_key == key and old_key in source_state:
                source_key = old_key
                report["renamed_keys_applied"].append((old_key, new_key))
                break
        if source_key is None and key in source_state:
            source_key = key

        if _matches_prefix(key, route["shared_key_prefixes"]):
            if source_key is None:
                report["missing_shared_keys"].append(key)
                continue
            migrated[key] = source_state[source_key]
            consumed_source_keys.add(source_key)
            report["loaded_keys"].append(key)

    if report["missing_shared_keys"]:
        raise ValueError("Missing shared keys during migration: {}".format(report["missing_shared_keys"]))

    if route["unexpected_shared_keys_policy"] == "skip_and_report":
        shared_like_prefixes = route["shared_key_prefixes"] + route["allowed_fresh_init_prefixes"]
        for key in source_state:
            if key not in consumed_source_keys and _matches_prefix(key, shared_like_prefixes):
                report["skipped_keys"].append(key)

    return migrated, report


def build_optimizer_group_signature(group_specs):
    groups = []
    for group in group_specs:
        groups.append(
            {
                "role": group["role"],
                "lr": group.get("lr"),
                "weight_decay": group.get("weight_decay"),
            }
        )
    return {"groups": groups}


def decide_optimizer_state_restore(saved, current):
    if saved.get("optimizer_group_signature") != current.get("optimizer_group_signature"):
        return {"restore_optimizer_state": False, "reason": "optimizer_group_signature_mismatch"}
    if saved.get("optimizer") != current.get("optimizer"):
        return {"restore_optimizer_state": False, "reason": "optimizer_type_mismatch"}
    if saved.get("optimizer_args") != current.get("optimizer_args"):
        return {"restore_optimizer_state": False, "reason": "optimizer_hparams_mismatch"}
    if saved.get("scheduler") != current.get("scheduler"):
        return {"restore_optimizer_state": False, "reason": "scheduler_config_mismatch"}
    return {"restore_optimizer_state": True, "reason": None}


def build_training_resume_fingerprint(payload):
    return canonical_json_hash(payload)
