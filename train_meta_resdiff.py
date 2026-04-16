import argparse
import hashlib
import os
import shutil

import numpy as np
import torch
import yaml
from tensorboardX import SummaryWriter
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import utils
import utils.few_shot as fs
from datasets.samplers import CategoriesSampler
from utils.canonical_json import canonical_json_hash
from utils.checkpoint_contracts import (
    apply_migration_route,
    build_optimizer_group_signature,
    build_training_resume_fingerprint,
    decide_optimizer_state_restore,
    resolve_load_contract,
    validate_baseline_warmstart_checkpoint,
)
from utils.prototype_teachers import build_teacher_targets_from_encoded
from utils.recover_artifacts import build_selection_metadata, persist_selection_metadata
from utils.reproducibility import set_global_seed, summarize_repro_state
from utils.residual_losses import aggregate_losses
from utils.runtime_spec import (
    assert_config_matches_runtime_spec,
    build_config_metadata,
    build_runtime_spec_from_config,
    validate_checkpoint_payload,
)
from utils.validation_bank import (
    build_default_validation_bank_payload,
    build_validation_bank_manifest,
    persist_validation_bank,
)


class DummyWriter:

    def add_scalar(self, *args, **kwargs):
        pass

    def add_scalars(self, *args, **kwargs):
        pass

    def add_images(self, *args, **kwargs):
        pass

    def flush(self):
        pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_single_gpu(args, config):
    if len(args.gpu.split(",")) > 1 or config.get("_parallel"):
        raise RuntimeError(
            "meta-baseline-resdiff V1 only supports single-GPU execution; DataParallel is disabled"
        )


def prepare_save_dir(save_dir, overwrite=False):
    if os.path.exists(save_dir):
        if not overwrite:
            raise RuntimeError(
                "Save directory already exists: {}. Re-run with overwrite_save_dir=true or change save_dir.".format(
                    save_dir
                )
            )
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)


def prepare_tmp_dir(tmp_ckpt_path):
    tmp_dir = os.path.dirname(tmp_ckpt_path)
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)


def _parameter_role(name):
    if name.startswith("encoder."):
        return "encoder"
    if name == "temp" or name.startswith("temp"):
        return "temp"
    if name.startswith("diffusion_core."):
        return "diffusion_core"
    if name.startswith("gate_head."):
        return "gate"
    return "other_head"


def build_optimizer_bundle(model, config):
    optimizer_name = config["optimizer"]
    optimizer_args = dict(config["optimizer_args"])
    base_lr = optimizer_args["lr"]
    weight_decay = optimizer_args.get("weight_decay", 0.0)
    milestones = optimizer_args.get("milestones")
    freeze_encoder = config.get("freeze_encoder", False)
    freeze_temp = config.get("freeze_temp", False)
    encoder_lr_mult = config.get("encoder_lr_mult", 1.0)

    role_to_params = {}
    for name, param in model.named_parameters():
        role = _parameter_role(name)
        if role == "encoder" and freeze_encoder:
            param.requires_grad_(False)
            continue
        if role == "temp" and freeze_temp:
            param.requires_grad_(False)
            continue
        if not param.requires_grad:
            continue
        role_to_params.setdefault(role, []).append(param)

    ordered_roles = ["encoder", "temp", "diffusion_core", "gate", "other_head"]
    param_groups = []
    group_specs = []
    for role in ordered_roles:
        params = role_to_params.get(role)
        if not params:
            continue
        group_lr = base_lr * encoder_lr_mult if role == "encoder" else base_lr
        group = {
            "params": params,
            "lr": group_lr,
            "weight_decay": weight_decay,
        }
        param_groups.append(group)
        group_specs.append(
            {
                "role": role,
                "lr": group_lr,
                "weight_decay": weight_decay,
            }
        )

    if optimizer_name == "sgd":
        optimizer = SGD(param_groups, lr=base_lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = Adam(param_groups, lr=base_lr, weight_decay=weight_decay)
    else:
        raise ValueError("Unsupported optimizer: {}".format(optimizer_name))

    scheduler = None
    scheduler_desc = {"type": "none"}
    if milestones:
        scheduler = MultiStepLR(optimizer, milestones=milestones)
        scheduler_desc = {"type": "multistep", "milestones": list(milestones)}

    optimizer_meta = {
        "optimizer": optimizer_name,
        "optimizer_args": optimizer_args,
        "scheduler": scheduler_desc,
        "optimizer_group_signature": build_optimizer_group_signature(group_specs),
    }
    return optimizer, scheduler, optimizer_meta


def build_recover_contract_artifacts(config, val_dataset, model):
    recover_root = os.path.abspath(config.get("recover_artifact_root", "./recover_artifacts"))
    validation_eval_mode = config.get("validation_eval_mode", config.get("teacher_mode", "rqro"))
    validation_sampling_steps = config.get(
        "validation_sampling_steps",
        config.get("sampling_args", {}).get("default_steps", 10),
    )
    bank_helper_hash = canonical_json_hash({"helper": "validation-bank", "version": "v1"})
    bank_protocol_hash = canonical_json_hash({"protocol": "validation-bank", "version": "v1"})
    fast_bank_size = config.get("fast_validation_bank_size", min(50, config.get("val_batches", 200)))
    full_bank_size = config.get("full_validation_bank_size", config.get("val_batches", 200))
    payload = build_default_validation_bank_payload(
        label=val_dataset.label,
        fast_bank_size=fast_bank_size,
        full_bank_size=full_bank_size,
        n_way=config["n_way"],
        n_per=config["n_shot"] + config["n_query"],
        ep_per_batch=config.get("val_ep_per_batch", 1),
        feature_dim=model.encoder.out_dim,
        train_timesteps=model.diffusion_core.train_timesteps,
        seed=config["seed"],
    )
    manifest = build_validation_bank_manifest(
        payload=payload,
        bank_schema_version="validation-bank-v1",
        bank_generator_version="validation-bank-generator-v1",
        dataset_name=config["val_dataset"],
        split=config["val_dataset_args"].get("split"),
        episodic_config={
            "n_way": config["n_way"],
            "n_shot": config["n_shot"],
            "n_query": config["n_query"],
            "ep_per_batch": config.get("val_ep_per_batch", 1),
        },
        fast_bank_size=fast_bank_size,
        full_bank_size=full_bank_size,
        seed_policy={"seed": config["seed"]},
        validation_eval_mode=validation_eval_mode,
        validation_sampling_steps=validation_sampling_steps,
        helper_hash=bank_helper_hash,
        protocol_hash=bank_protocol_hash,
    )
    bank_id = manifest["manifest_hash"]
    bank_dir = persist_validation_bank(
        recover_root,
        bank_id=bank_id,
        manifest=manifest,
        payload=payload,
    )

    selection_protocol_hash = canonical_json_hash({"protocol": "selection-metadata", "version": "v1"})
    selection_helper_hash = canonical_json_hash({"helper": "selection-metadata", "version": "v1"})
    selection_metadata = build_selection_metadata(
        selection_protocol_version="selection-v1",
        headline_metric_name=config.get("headline_metric_name", "val_support_only_acc_full"),
        validation_eval_mode=validation_eval_mode,
        validation_sampling_steps=validation_sampling_steps,
        validation_bank_manifest_hash=manifest["manifest_hash"],
        validation_bank_payload_hash=manifest["payload_hash"],
        best_checkpoint_update_rule=config.get(
            "best_checkpoint_update_rule", "max(val_support_only_acc_full)"
        ),
        helper_hash=selection_helper_hash,
        protocol_hash=selection_protocol_hash,
    )
    selection_id = selection_metadata["selection_metadata_hash"]
    selection_path = persist_selection_metadata(
        recover_root,
        selection_id=selection_id,
        metadata=selection_metadata,
    )
    return {
        "recover_root": recover_root,
        "validation_bank_manifest": manifest,
        "validation_bank_dir": str(bank_dir),
        "selection_metadata": selection_metadata,
        "selection_path": str(selection_path),
    }


def build_provenance(load_contract, raw_ckpt, source_path, migration_route_id=None):
    if load_contract is None or raw_ckpt is None or source_path is None:
        return {
            "source_checkpoint_hash": None,
            "source_canonical_config_hash": None,
            "source_model_type": None,
            "migration_route_id": migration_route_id,
            "official_result_profile": None,
        }
    return {
        "source_checkpoint_hash": sha256_file(source_path),
        "source_canonical_config_hash": raw_ckpt.get("canonical_config_hash"),
        "source_model_type": raw_ckpt.get("model"),
        "migration_route_id": migration_route_id,
        "official_result_profile": (raw_ckpt.get("config") or {}).get("official_result_profile"),
    }


def build_resume_fingerprint_payload(config, optimizer_meta, recover_artifacts, provenance):
    loss_args = config.get("loss_args", {})
    gate_args = config.get("gate_args", {})
    return {
        "optimizer": optimizer_meta["optimizer"],
        "base_lr": config["optimizer_args"]["lr"],
        "weight_decay": config["optimizer_args"].get("weight_decay", 0.0),
        "scheduler": optimizer_meta["scheduler"],
        "optimizer_group_signature": optimizer_meta["optimizer_group_signature"],
        "freeze_encoder": config.get("freeze_encoder", False),
        "freeze_temp": config.get("freeze_temp", False),
        "encoder_lr_mult": config.get("encoder_lr_mult", 1.0),
        "teacher_mode": config.get("teacher_mode", "rqro"),
        "teacher_target_mode": config.get("teacher_target_mode", "dual_branch"),
        "w_diff_rq": loss_args.get("w_diff_rq", loss_args.get("w_diff", 1.0)),
        "w_diff_ro": loss_args.get("w_diff_ro", loss_args.get("w_diff", 1.0)),
        "w_res_rq": loss_args.get("w_res_rq", loss_args.get("w_res", 1.0)),
        "w_res_ro": loss_args.get("w_res_ro", loss_args.get("w_res", 1.0)),
        "validation_eval_mode": recover_artifacts["selection_metadata"]["validation_eval_mode"],
        "validation_sampling_steps": recover_artifacts["selection_metadata"]["validation_sampling_steps"],
        "validation_bank_manifest_hash": recover_artifacts["validation_bank_manifest"]["manifest_hash"],
        "validation_bank_payload_hash": recover_artifacts["validation_bank_manifest"]["payload_hash"],
        "selection_metadata_hash": recover_artifacts["selection_metadata"]["selection_metadata_hash"],
        "warm_start_provenance_hash": canonical_json_hash(provenance),
        "gate_warmup_epochs": gate_args.get("gate_warmup_epochs", 0),
        "mono_warmup_epochs": loss_args.get("mono_warmup_epochs", 0),
    }


def build_train_loader(config, num_workers, n_train_way, n_train_shot, n_query, ep_per_batch):
    train_dataset = datasets.make(config["train_dataset"], **config["train_dataset_args"])
    train_sampler = CategoriesSampler(
        train_dataset.label,
        config["train_batches"],
        n_train_way,
        n_train_shot + n_query,
        ep_per_batch=ep_per_batch,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_dataset, train_loader


def build_val_loader(config, num_workers, n_way, n_shot, n_query, val_batches, val_ep_per_batch):
    val_dataset = datasets.make(config["val_dataset"], **config["val_dataset_args"])
    val_sampler = CategoriesSampler(
        val_dataset.label,
        val_batches,
        n_way,
        n_shot + n_query,
        ep_per_batch=val_ep_per_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    return val_dataset, val_loader


def make_label(n_way, n_query, ep_per_batch, device):
    return fs.make_nk_label(n_way, n_query, ep_per_batch=ep_per_batch).to(device)


def build_diffusion_batch(model, teacher_targets, eval_mode):
    p_s = teacher_targets["p_s"]
    bsz, n_way, feat_dim = p_s.shape
    bn = bsz * n_way
    t_flat = torch.randint(
        low=0,
        high=model.runtime_spec["train_timesteps"],
        size=(bn,),
        device=p_s.device,
    )
    eps_flat = torch.randn(bn, feat_dim, device=p_s.device)
    r_t_dict = {}
    if eval_mode in ("rq", "rqro"):
        r_t_dict["rq"] = model.diffusion_core.q_sample(
            teacher_targets["r_q"].view(bn, feat_dim), t_flat, eps_flat
        )
    if eval_mode in ("ro", "rqro"):
        r_t_dict["ro"] = model.diffusion_core.q_sample(
            teacher_targets["r_o"].view(bn, feat_dim), t_flat, eps_flat
        )
    return {"t_flat": t_flat, "eps_flat": eps_flat, "r_t_dict": r_t_dict}


def run_episode(model, data, config, ep_per_batch, training=False, optimizer=None):
    n_way = config["n_way"]
    n_shot = config["n_shot"]
    n_query = config["n_query"]
    teacher_mode = config["teacher_mode"]

    device = next(model.parameters()).device
    x_shot, x_query = fs.split_shot_query(
        data.to(device), n_way, n_shot, n_query, ep_per_batch=ep_per_batch
    )
    label = make_label(n_way, n_query, ep_per_batch, device)

    episode_state = model.encode_episode(x_shot, x_query)
    base_logits = model.classify_queries_from_proto(
        episode_state["h_q_flat"], episode_state["p_s"]
    ).view(-1, n_way)
    teacher_targets = build_teacher_targets_from_encoded(
        episode_state,
        label=label,
        teacher_mode=teacher_mode,
        teacher_args=config["teacher_args"],
        temp=model.temp,
    )
    diffusion_batch = build_diffusion_batch(model, teacher_targets, teacher_mode)
    branch_outputs = model.predict_diffusion_from_encoded(
        episode_state, teacher_targets, diffusion_batch, eval_mode=teacher_mode
    )
    refined_logits = model.classify_queries_from_proto(
        episode_state["h_q_flat"], branch_outputs["p_final"]
    ).view(-1, n_way)

    loss_total, loss_dict, diag_dict = aggregate_losses(
        refined_logits,
        base_logits.detach(),
        label,
        branch_outputs,
        teacher_targets,
        diffusion_batch["eps_flat"],
        teacher_mode,
        config["loss_args"],
    )

    if training:
        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()

    metrics = {
        "loss_total": loss_total.detach().item(),
        "acc_base": utils.compute_acc(base_logits, label),
        "acc_refined": utils.compute_acc(refined_logits, label),
    }
    metrics.update(loss_dict)
    metrics.update(diag_dict)
    return metrics


def default_save_dir(config):
    return os.path.join(
        "./save",
        "meta_{}-{}shot_meta-baseline-resdiff-{}".format(
            config["train_dataset"],
            config["n_shot"],
            config["model_args"]["encoder"],
        ),
    )


def maybe_save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    config,
    save_path,
    tmp_ckpt_path,
    best_val_acc,
    current_val_acc,
    source_config_path,
    optimizer_meta,
    recover_artifacts,
    provenance,
    training_resume_fingerprint,
    optimizer_state_restored,
    optimizer_resume_skip_reason,
):
    save_obj = {
        "file": __file__,
        "config": config,
        "model": config["model"],
        "model_args": config["model_args"],
        "model_sd": model.state_dict(),
        "training": {
            "epoch": epoch,
            "optimizer": config["optimizer"],
            "optimizer_args": config["optimizer_args"],
            "optimizer_sd": optimizer.state_dict(),
            "scheduler_sd": None if scheduler is None else scheduler.state_dict(),
            "scaler_sd": None,
            "ema_sd": None,
            "seed": config["seed"],
            "optimizer_group_signature": optimizer_meta["optimizer_group_signature"],
            "scheduler": optimizer_meta["scheduler"],
            "best_score_tracker": {"best_val_acc": best_val_acc, "current_val_acc": current_val_acc},
            "optimizer_state_restored": optimizer_state_restored,
            "optimizer_resume_skip_reason": optimizer_resume_skip_reason,
            "training_resume_fingerprint": training_resume_fingerprint,
            "reproducibility": summarize_repro_state(
                config["seed"],
                deterministic=config["deterministic"],
                cudnn_benchmark=config["cudnn_benchmark"],
                cudnn_deterministic=config["cudnn_deterministic"],
            ),
        },
        "selection_metadata": recover_artifacts["selection_metadata"],
        "selection_metadata_hash": recover_artifacts["selection_metadata"]["selection_metadata_hash"],
        "validation_bank_manifest": recover_artifacts["validation_bank_manifest"],
        "training_resume_fingerprint": training_resume_fingerprint,
        "provenance": provenance,
    }
    save_obj.update(build_config_metadata(config, source_config_path))

    if save_path is not None:
        torch.save(save_obj, os.path.join(save_path, "epoch-last.pth"))
        if current_val_acc >= best_val_acc:
            torch.save(save_obj, os.path.join(save_path, "max-va.pth"))

    if tmp_ckpt_path is not None:
        torch.save(save_obj, tmp_ckpt_path)


def main(config, args):
    ensure_single_gpu(args, config)
    utils.set_gpu(args.gpu)
    set_global_seed(
        config["seed"],
        deterministic=config["deterministic"],
        cudnn_benchmark=config["cudnn_benchmark"],
        cudnn_deterministic=config["cudnn_deterministic"],
    )

    runtime_spec = build_runtime_spec_from_config(config)
    config["model_args"]["runtime_spec"] = runtime_spec

    save_enabled = not config.get("disable_save", True)
    save_path = None
    writer = DummyWriter()
    tmp_ckpt_path = config.get("tmp_ckpt_path") if config.get("emit_tmp_ckpt") else None
    if save_enabled:
        save_path = config.get("save_dir", default_save_dir(config))
        prepare_save_dir(save_path, overwrite=config.get("overwrite_save_dir", False))
        utils.set_log_path(save_path)
        writer = SummaryWriter(os.path.join(save_path, "tensorboard"))
        yaml.dump(config, open(os.path.join(save_path, "config.yaml"), "w"))
    elif tmp_ckpt_path:
        prepare_tmp_dir(tmp_ckpt_path)

    num_workers = config.get("num_workers", 0 if os.name == "nt" else 8)
    n_way = config["n_way"]
    n_shot = config["n_shot"]
    n_query = config["n_query"]
    n_train_way = config.get("n_train_way", n_way)
    n_train_shot = config.get("n_train_shot", n_shot)
    ep_per_batch = config.get("ep_per_batch", 1)
    val_batches = config.get("val_batches", 200)
    val_ep_per_batch = config.get("val_ep_per_batch", 1)

    train_dataset, train_loader = build_train_loader(
        config, num_workers, n_train_way, n_train_shot, n_query, ep_per_batch
    )
    val_dataset, val_loader = build_val_loader(
        config, num_workers, n_way, n_shot, n_query, val_batches, val_ep_per_batch
    )
    utils.log(
        "train dataset: {} (x{}), {}".format(
            train_dataset[0][0].shape, len(train_dataset), train_dataset.n_classes
        )
    )
    utils.log(
        "val dataset: {} (x{}), {}".format(
            val_dataset[0][0].shape, len(val_dataset), val_dataset.n_classes
        )
    )
    if save_enabled and config.get("visualize_datasets"):
        utils.visualize_dataset(train_dataset, "train_dataset", writer)
        utils.visualize_dataset(val_dataset, "val_dataset", writer)

    model = models.make(config["model"], **config["model_args"])
    load_contract = resolve_load_contract(config)
    raw_ckpt = None
    source_ckpt_path = None
    migration_route_id = config.get("migration_route_id")
    if load_contract is not None:
        source_ckpt_path = load_contract["path"]
        raw_ckpt = torch.load(source_ckpt_path, map_location="cpu")

    recover_artifacts = build_recover_contract_artifacts(config, val_dataset, model)
    provenance = build_provenance(load_contract, raw_ckpt, source_ckpt_path, migration_route_id=migration_route_id)

    optimizer, scheduler, optimizer_meta = build_optimizer_bundle(model, config)
    resume_payload = build_resume_fingerprint_payload(config, optimizer_meta, recover_artifacts, provenance)
    training_resume_fingerprint = build_training_resume_fingerprint(resume_payload)
    optimizer_state_restored = False
    optimizer_resume_skip_reason = None
    start_epoch = 1
    best_val_acc = -1.0

    if load_contract is not None:
        if load_contract["checkpoint_role"] == "resume_resdiff":
            validate_checkpoint_payload(raw_ckpt)
            assert_config_matches_runtime_spec(raw_ckpt["model_args"]["runtime_spec"], config)
            saved_fingerprint = raw_ckpt.get("training_resume_fingerprint") or raw_ckpt.get("training", {}).get(
                "training_resume_fingerprint"
            )
            if saved_fingerprint != training_resume_fingerprint:
                raise ValueError("training_resume_fingerprint mismatch for strict resume")
            model.load_state_dict(raw_ckpt["model_sd"])
            saved_training = raw_ckpt.get("training", {})
            restore_decision = decide_optimizer_state_restore(saved_training, optimizer_meta)
            optimizer_state_restored = restore_decision["restore_optimizer_state"]
            optimizer_resume_skip_reason = restore_decision["reason"]
            if optimizer_state_restored and saved_training.get("optimizer_sd"):
                optimizer.load_state_dict(saved_training["optimizer_sd"])
                if scheduler is not None and saved_training.get("scheduler_sd"):
                    scheduler.load_state_dict(saved_training["scheduler_sd"])
            start_epoch = saved_training.get("epoch", 0) + 1
            best_val_acc = saved_training.get("best_score_tracker", {}).get("best_val_acc", -1.0)
        elif load_contract["checkpoint_role"] == "warmstart_baseline":
            baseline_info = validate_baseline_warmstart_checkpoint(raw_ckpt, config["model_args"])
            encoder_state = {
                key[len("encoder.") :]: value
                for key, value in baseline_info["normalized_model_sd"].items()
                if key.startswith("encoder.")
            }
            model.encoder.load_state_dict(encoder_state, strict=True)
            if "temp" in baseline_info["normalized_model_sd"] and isinstance(model.temp, torch.Tensor):
                if model.temp.shape == baseline_info["normalized_model_sd"]["temp"].shape:
                    model.temp.data.copy_(baseline_info["normalized_model_sd"]["temp"])
        elif load_contract["checkpoint_role"] == "migrate_resdiff":
            validate_checkpoint_payload(raw_ckpt, accepted_schema_versions={"resdiff-v1", "resdiff-v2"})
            route_id = migration_route_id or "resdiff_v1_to_resdiff_v2_gate_on"
            migrated_state, _ = apply_migration_route(raw_ckpt, model.state_dict(), route_id=route_id)
            model.load_state_dict(migrated_state, strict=True)
            optimizer_resume_skip_reason = "migration_disables_optimizer_restore"

    utils.log("num params: {}".format(utils.compute_n_params(model)))

    max_epoch = config["max_epoch"]
    source_config_path = os.path.abspath(args.config)
    for epoch in range(start_epoch, max_epoch + 1):
        model.train()
        if config.get("freeze_bn"):
            utils.freeze_bn(model)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        train_aves = {k: utils.Averager() for k in ("loss_total", "acc_base", "acc_refined")}
        extra_train = {
            k: utils.Averager()
            for k in ("loss_cls", "loss_diff", "loss_res", "loss_mono", "loss_norm", "clip_scale_mean")
        }
        np.random.seed(epoch)
        for data, _ in tqdm(train_loader, desc="train", leave=False):
            metrics = run_episode(model, data, config, ep_per_batch=ep_per_batch, training=True, optimizer=optimizer)
            for key in train_aves:
                train_aves[key].add(metrics[key])
            for key in extra_train:
                extra_train[key].add(metrics[key])

        model.eval()
        val_aves = {k: utils.Averager() for k in ("loss_total", "acc_base", "acc_refined")}
        np.random.seed(0)
        for data, _ in tqdm(val_loader, desc="val", leave=False):
            metrics = run_episode(
                model, data, config, ep_per_batch=val_ep_per_batch, training=False
            )
            for key in val_aves:
                val_aves[key].add(metrics[key])

        train_summary = {k: v.item() for k, v in train_aves.items()}
        train_summary.update({k: v.item() for k, v in extra_train.items()})
        val_summary = {k: v.item() for k, v in val_aves.items()}

        utils.log(
            "epoch {}, train {:.4f}|{:.4f}|{:.4f}, val {:.4f}|{:.4f}|{:.4f}".format(
                epoch,
                train_summary["loss_total"],
                train_summary["acc_base"],
                train_summary["acc_refined"],
                val_summary["loss_total"],
                val_summary["acc_base"],
                val_summary["acc_refined"],
            )
        )
        writer.add_scalars(
            "loss",
            {"train_total": train_summary["loss_total"], "val_total": val_summary["loss_total"]},
            epoch,
        )
        writer.add_scalars(
            "acc",
            {"train_refined": train_summary["acc_refined"], "val_refined": val_summary["acc_refined"]},
            epoch,
        )

        maybe_save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            config,
            save_path,
            tmp_ckpt_path,
            best_val_acc,
            val_summary["acc_refined"],
            source_config_path,
            optimizer_meta,
            recover_artifacts,
            provenance,
            training_resume_fingerprint,
            optimizer_state_restored,
            optimizer_resume_skip_reason,
        )
        best_val_acc = max(best_val_acc, val_summary["acc_refined"])
        if scheduler is not None:
            scheduler.step()
        writer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    config = utils.load_yaml_config(args.config)
    main(config, args)
