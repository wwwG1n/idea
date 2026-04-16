import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import utils
import utils.few_shot as fs
from datasets.samplers import CategoriesSampler
from utils.reproducibility import set_global_seed
from utils.runtime_spec import (
    default_eval_mode,
    resolve_eval_request,
    validate_checkpoint_payload,
)


def ensure_single_gpu(args, config):
    if len(args.gpu.split(",")) > 1 or config.get("_parallel"):
        raise RuntimeError(
            "meta-baseline-resdiff V1 only supports single-GPU execution; DataParallel is disabled"
        )


def build_loader(config, shot, n_batch, ep_per_batch):
    dataset = datasets.make(config["dataset"], **config["dataset_args"])
    n_way = config.get("n_way", 5)
    n_query = config.get("n_query", 15)
    sampler = CategoriesSampler(
        dataset.label, n_batch, n_way, shot + n_query, ep_per_batch=ep_per_batch
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.get("num_workers", 0 if os.name == "nt" else 8),
        pin_memory=True,
    )
    return dataset, loader


def evaluate_loop(model, loader, shot, eval_mode, sampling_steps, ep_per_batch, diagnose_branches):
    n_way = 5
    n_query = 15
    aves = {
        "loss": utils.Averager(),
        "acc_main": utils.Averager(),
        "residual_norm": utils.Averager(),
        "clip_scale": utils.Averager(),
    }
    q_only = utils.Averager()
    o_only = utils.Averager()
    np.random.seed(0)
    device = next(model.parameters()).device

    for data, _ in tqdm(loader, leave=False):
        x_shot, x_query = fs.split_shot_query(
            data.to(device), n_way, shot, n_query, ep_per_batch=ep_per_batch
        )
        label = fs.make_nk_label(n_way, n_query, ep_per_batch=ep_per_batch).to(device)
        episode_state = model.encode_episode(x_shot, x_query)
        sampled = model.sample_prototypes_from_support(
            episode_state, eval_mode=eval_mode, sampling_steps=sampling_steps
        )
        logits = model.classify_queries_from_proto(
            episode_state["h_q_flat"], sampled["p_final"]
        ).view(-1, n_way)
        loss = F.cross_entropy(logits, label)
        acc = utils.compute_acc(logits, label)

        aves["loss"].add(loss.item())
        aves["acc_main"].add(acc)
        aves["residual_norm"].add(
            torch.linalg.norm(sampled["r_hat_used_clipped"], dim=-1).mean().item()
        )
        aves["clip_scale"].add(sampled["clip_scale"].mean().item())

        if diagnose_branches and eval_mode == "rqro":
            for branch_mode, averager in (("rq", q_only), ("ro", o_only)):
                branch_sampled = model.sample_prototypes_from_support(
                    episode_state, eval_mode=branch_mode, sampling_steps=sampling_steps
                )
                branch_logits = model.classify_queries_from_proto(
                    episode_state["h_q_flat"], branch_sampled["p_final"]
                ).view(-1, n_way)
                averager.add(utils.compute_acc(branch_logits, label))

    result = {k: v.item() for k, v in aves.items()}
    if diagnose_branches and eval_mode == "rqro":
        result["sampled_q_only_acc"] = q_only.item()
        result["sampled_o_only_acc"] = o_only.item()
    return result


def main(config, args):
    ensure_single_gpu(args, config)
    utils.set_gpu(args.gpu)
    set_global_seed(
        args.seed,
        deterministic=config.get("deterministic", True),
        cudnn_benchmark=config.get("cudnn_benchmark", False),
        cudnn_deterministic=config.get("cudnn_deterministic", True),
    )

    load_path = args.load or config.get("load")
    if load_path is None:
        raise RuntimeError("test_few_shot_resdiff.py requires --load or config.load")

    raw_ckpt = torch.load(load_path, map_location="cpu")
    runtime_spec = validate_checkpoint_payload(raw_ckpt)

    shot = args.shot
    sampling_steps = (
        args.sampling_steps
        or config.get("sampling_steps_default")
        or runtime_spec["sampling_steps_default"]
    )
    eval_mode = args.eval_mode or config.get("eval_mode") or default_eval_mode(runtime_spec)
    resolve_eval_request(runtime_spec, eval_mode=eval_mode, shot=shot, sampling_steps=sampling_steps)

    ep_per_batch = args.ep_per_batch or config.get("ep_per_batch", 4)
    n_batch = args.n_batch or config.get("n_batch", 200)
    dataset, loader = build_loader(
        config,
        shot=shot,
        n_batch=n_batch,
        ep_per_batch=ep_per_batch,
    )
    utils.log("dataset: {} (x{}), {}".format(dataset[0][0].shape, len(dataset), dataset.n_classes))

    model = models.load(raw_ckpt)
    model.eval()
    utils.log("num params: {}".format(utils.compute_n_params(model)))

    for epoch in range(1, args.test_epochs + 1):
        with torch.no_grad():
            result = evaluate_loop(
                model,
                loader,
                shot=shot,
                eval_mode=eval_mode,
                sampling_steps=sampling_steps,
                ep_per_batch=ep_per_batch,
                diagnose_branches=args.diagnose_branches,
            )
        utils.log(
            "test epoch {}: acc={:.6f} loss={:.6f} residual_norm={:.6f} clip_scale={:.6f}".format(
                epoch,
                result["acc_main"],
                result["loss"],
                result["residual_norm"],
                result["clip_scale"],
            )
        )
        if "sampled_q_only_acc" in result:
            utils.log(
                "diagnostics: sampled_q_only_acc={:.6f} sampled_o_only_acc={:.6f}".format(
                    result["sampled_q_only_acc"], result["sampled_o_only_acc"]
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./configs/test_few_shot_resdiff_mini_1shot.yaml")
    parser.add_argument("--load", default=None)
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--eval-mode", choices=["rqro", "rq", "ro"], default=None)
    parser.add_argument("--diagnose-branches", action="store_true")
    parser.add_argument("--n-batch", type=int, default=None)
    parser.add_argument("--ep-per-batch", type=int, default=None)
    parser.add_argument("--test-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    config = utils.load_yaml_config(args.config)
    main(config, args)
