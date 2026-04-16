import copy

from .canonical_json import canonical_json_hash


SCHEMA_VERSION_OFFICIAL = "resdiff-v1"
SCHEMA_VERSION_RECOVER = "resdiff-v2"
ACCEPTED_SCHEMA_VERSIONS = {SCHEMA_VERSION_OFFICIAL, SCHEMA_VERSION_RECOVER}

_REQUIRED_MODEL_SD_PREFIXES = (
    "encoder.",
    "diffusion_core.condition_encoder.condition_trunk.",
    "diffusion_core.head_q.",
    "diffusion_core.head_o.",
)


def _to_canonical_obj(obj):
    if isinstance(obj, dict):
        return {k: _to_canonical_obj(obj[k]) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_to_canonical_obj(v) for v in obj]
    return obj


def canonicalize_config(config):
    return _to_canonical_obj(copy.deepcopy(config))


def canonical_config_hash(config):
    return canonical_json_hash(canonicalize_config(config))


def build_critical_config_fingerprint(config):
    train_args = config.get("train_dataset_args", {})
    val_args = config.get("val_dataset_args", {})
    return {
        "train_split": train_args.get("split"),
        "val_split": val_args.get("split"),
        "tval_present": bool(config.get("tval_dataset")),
        "n_shot": config.get("n_shot"),
        "optimizer": config.get("optimizer"),
        "optimizer_args": copy.deepcopy(config.get("optimizer_args", {})),
    }


def build_config_metadata(config, source_config_path):
    return {
        "source_config_path": source_config_path,
        "canonical_config_hash": canonical_config_hash(config),
        "critical_config_fingerprint": build_critical_config_fingerprint(config),
        "official_result_profile": config.get("official_result_profile"),
    }


def normalize_runtime_spec(runtime_spec):
    if runtime_spec is None:
        raise ValueError("runtime_spec is required")
    spec = copy.deepcopy(runtime_spec)
    spec.setdefault("checkpoint_schema_version", SCHEMA_VERSION_OFFICIAL)
    spec.setdefault("accepted_schema_versions", sorted(ACCEPTED_SCHEMA_VERSIONS))
    return spec


def resolve_checkpoint_schema_version(config):
    profile = config.get("runtime_contract_profile")
    if profile == "official":
        return SCHEMA_VERSION_OFFICIAL
    if profile == "recover":
        return SCHEMA_VERSION_RECOVER
    raise ValueError("runtime_contract_profile must be one of: official, recover")


def build_runtime_spec_from_config(config):
    model_args = config.get("model_args", {})
    diffusion_args = model_args.get("diffusion_args", {})
    loss_args = config.get("loss_args", {})
    sampling_args = config.get("sampling_args", {})
    gate_args = config.get("gate_args", {})
    trained_teacher_mode = config.get("teacher_mode", "rqro")
    if trained_teacher_mode == "rqro":
        supported_eval_modes = ["rqro", "rq", "ro"]
    elif trained_teacher_mode == "rq":
        supported_eval_modes = ["rq"]
    elif trained_teacher_mode == "ro":
        supported_eval_modes = ["ro"]
    else:
        raise ValueError("Unsupported teacher_mode: {}".format(trained_teacher_mode))

    return normalize_runtime_spec(
        {
            "checkpoint_schema_version": resolve_checkpoint_schema_version(config),
            "checkpoint_model": config.get("model", "meta-baseline-resdiff"),
            "supported_eval_modes": supported_eval_modes,
            "supported_shots": [config.get("n_shot")],
            "prediction_target": "epsilon",
            "train_timesteps": diffusion_args["train_timesteps"],
            "beta_schedule": diffusion_args["beta_schedule"],
            "beta_start": diffusion_args["beta_start"],
            "beta_end": diffusion_args["beta_end"],
            "feature_dim": diffusion_args["feature_dim"],
            "hidden_dim": diffusion_args["hidden_dim"],
            "trunk_layers": diffusion_args["trunk_layers"],
            "trunk_heads": diffusion_args["trunk_heads"],
            "enable_clip": loss_args.get("enable_clip", True),
            "clip_formula": "relative_l2_with_eps_anchor",
            "clip_ratio": loss_args.get("clip_ratio", 0.25),
            "eps_anchor": loss_args.get("eps_anchor", 1e-6),
            "enable_gate": gate_args.get("enable_gate", False),
            "gate_mode": gate_args.get("gate_mode", "per_class_scalar"),
            "update_rule_version": gate_args.get("update_rule_version", "v1-compatible"),
            "gate_position": gate_args.get(
                "gate_position",
                "post_fusion_pre_clip_pre_normalize",
            ),
            "fusion_rule": "weighted_residual_sum_before_finalize",
            "finalize_normalize": True,
            "rq_weight": sampling_args.get("rq_weight", 0.6),
            "ro_weight": sampling_args.get("ro_weight", 0.4),
            "sampling_steps_supported": sampling_args.get("supported_steps", [5, 10, 20]),
            "sampling_steps_default": sampling_args.get("default_steps", 10),
            "accepted_schema_versions": sorted(ACCEPTED_SCHEMA_VERSIONS),
        }
    )


def validate_runtime_spec(runtime_spec, accepted_schema_versions=None):
    spec = normalize_runtime_spec(runtime_spec)
    accepted = set(accepted_schema_versions or spec.get("accepted_schema_versions") or ACCEPTED_SCHEMA_VERSIONS)
    version = spec.get("checkpoint_schema_version")
    if version not in accepted:
        raise ValueError(
            "Unsupported checkpoint_schema_version: {} (accepted: {})".format(
                version, sorted(accepted)
            )
        )
    return spec


def validate_checkpoint_payload(raw_ckpt, accepted_schema_versions=None):
    if raw_ckpt.get("model") != "meta-baseline-resdiff":
        raise ValueError("Checkpoint model must be meta-baseline-resdiff")

    model_args = raw_ckpt.get("model_args") or {}
    runtime_spec = model_args.get("runtime_spec")
    if runtime_spec is None:
        raise ValueError("Checkpoint missing runtime_spec in model_args")
    runtime_spec = validate_runtime_spec(runtime_spec, accepted_schema_versions)

    model_sd = raw_ckpt.get("model_sd")
    if not isinstance(model_sd, dict):
        raise ValueError("Checkpoint missing model_sd")

    for prefix in _REQUIRED_MODEL_SD_PREFIXES:
        if not any(k.startswith(prefix) for k in model_sd):
            raise ValueError("Checkpoint model_sd missing required prefix: {}".format(prefix))

    return runtime_spec


def resolve_eval_request(runtime_spec, eval_mode, shot, sampling_steps):
    supported_eval_modes = runtime_spec.get("supported_eval_modes", [])
    if eval_mode not in supported_eval_modes:
        raise ValueError("Unsupported eval_mode: {}".format(eval_mode))

    supported_shots = runtime_spec.get("supported_shots", [])
    if shot not in supported_shots:
        raise ValueError("Unsupported shot: {}".format(shot))

    supported_sampling_steps = runtime_spec.get("sampling_steps_supported", [])
    if sampling_steps not in supported_sampling_steps:
        raise ValueError("Unsupported sampling_steps: {}".format(sampling_steps))

    return {
        "eval_mode": eval_mode,
        "shot": shot,
        "sampling_steps": sampling_steps,
    }


def ensure_official_result_metadata(raw_ckpt, expected_profile=None):
    config = raw_ckpt.get("config") or {}
    profile = config.get("official_result_profile")
    if expected_profile is not None and profile != expected_profile:
        raise ValueError(
            "Checkpoint official_result_profile must be {} (got {})".format(
                expected_profile, profile
            )
        )

    for key in ("source_config_path", "canonical_config_hash", "critical_config_fingerprint"):
        if key not in raw_ckpt:
            raise ValueError("Checkpoint missing metadata field: {}".format(key))

    return {
        "official_result_profile": profile,
        "source_config_path": raw_ckpt["source_config_path"],
        "canonical_config_hash": raw_ckpt["canonical_config_hash"],
        "critical_config_fingerprint": raw_ckpt["critical_config_fingerprint"],
    }


def assert_config_matches_runtime_spec(runtime_spec, config):
    expected = build_runtime_spec_from_config(config)
    fields_to_check = (
        "prediction_target",
        "train_timesteps",
        "beta_schedule",
        "beta_start",
        "beta_end",
        "feature_dim",
        "hidden_dim",
        "trunk_layers",
        "trunk_heads",
        "enable_clip",
        "clip_ratio",
        "eps_anchor",
        "enable_gate",
        "gate_mode",
        "update_rule_version",
        "gate_position",
        "rq_weight",
        "ro_weight",
        "sampling_steps_supported",
        "sampling_steps_default",
    )
    for field in fields_to_check:
        if runtime_spec.get(field) != expected.get(field):
            raise ValueError(
                "Config/runtime_spec mismatch for {}: {} != {}".format(
                    field, runtime_spec.get(field), expected.get(field)
                )
            )


def default_eval_mode(runtime_spec):
    if "rqro" in runtime_spec.get("supported_eval_modes", []):
        return "rqro"
    supported = runtime_spec.get("supported_eval_modes", [])
    if not supported:
        raise ValueError("runtime_spec.supported_eval_modes is empty")
    return supported[0]
