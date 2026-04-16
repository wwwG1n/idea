import torch
import torch.nn as nn
import torch.nn.functional as F

import models
import utils
from utils.shared_finalize import finalize_prototypes, fuse_residuals_by_mode
from utils.runtime_spec import normalize_runtime_spec

from .models import register
from .residual_diffusion import ResidualDiffusionCore


@register("meta-baseline-resdiff")
class MetaBaselineResDiff(nn.Module):

    def __init__(
        self,
        encoder,
        encoder_args=None,
        method="cos",
        temp=10.0,
        temp_learnable=True,
        diffusion_args=None,
        runtime_spec=None,
    ):
        super().__init__()
        encoder_args = encoder_args or {}
        diffusion_args = diffusion_args or {}
        self.encoder = models.make(encoder, **encoder_args)
        self.method = method

        if method != "cos":
            raise NotImplementedError("meta-baseline-resdiff currently supports method='cos' only")

        if temp_learnable:
            self.temp = nn.Parameter(torch.tensor(float(temp)))
        else:
            self.temp = float(temp)

        feature_dim = diffusion_args.get("feature_dim", self.encoder.out_dim)
        if feature_dim != self.encoder.out_dim:
            raise ValueError(
                "diffusion_args.feature_dim ({}) must match encoder.out_dim ({})".format(
                    feature_dim, self.encoder.out_dim
                )
            )

        self.diffusion_core = ResidualDiffusionCore(**diffusion_args)
        self.runtime_spec = normalize_runtime_spec(runtime_spec or {})
        self.gate_head = None
        if self.runtime_spec.get("enable_gate", False):
            hidden_dim = self.diffusion_core.hidden_dim
            self.gate_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

    def _temp_value(self, device):
        if isinstance(self.temp, torch.Tensor):
            return self.temp.to(device)
        return torch.tensor(float(self.temp), device=device)

    def _reshape_flat(self, tensor, bsz, n_way, feat_dim):
        return tensor.view(bsz, n_way, feat_dim)

    def combine_eps_outputs_flat(self, branch_outputs_flat, eval_mode):
        if eval_mode == "rq":
            return branch_outputs_flat["eps_hat_q"]
        if eval_mode == "ro":
            return branch_outputs_flat["eps_hat_o"]

        rq_weight = self.runtime_spec["rq_weight"]
        ro_weight = self.runtime_spec["ro_weight"]
        eps_hat = rq_weight * branch_outputs_flat["eps_hat_q"] + ro_weight * branch_outputs_flat["eps_hat_o"]
        return eps_hat

    def combine_branch_outputs_flat(self, branch_outputs_flat, eval_mode):
        return self.combine_eps_outputs_flat(branch_outputs_flat, eval_mode), self.fuse_residuals_flat(
            branch_outputs_flat, eval_mode
        )

    def fuse_residuals_flat(self, branch_outputs_flat, eval_mode):
        return fuse_residuals_by_mode(
            eval_mode=eval_mode,
            r_hat_q=branch_outputs_flat["r_hat_q"],
            r_hat_o=branch_outputs_flat["r_hat_o"],
            rq_weight=self.runtime_spec["rq_weight"],
            ro_weight=self.runtime_spec["ro_weight"],
        )

    def compute_gate_values_flat(self, c_ctx_flat):
        if not self.runtime_spec.get("enable_gate", False):
            return None
        if self.gate_head is None:
            raise RuntimeError("Gate is enabled in runtime_spec but gate_head is not initialized")
        return torch.sigmoid(self.gate_head(c_ctx_flat)).squeeze(-1)

    def encode_episode(self, x_shot, x_query=None):
        shot_shape = x_shot.shape[:-3]
        img_shape = x_shot.shape[-3:]
        x_shot_flat = x_shot.view(-1, *img_shape)
        h_s = self.encoder(x_shot_flat).view(*shot_shape, -1)
        p_s = h_s.mean(dim=-2)

        episode_state = {
            "h_s": h_s,
            "p_s": p_s,
            "batch_size": shot_shape[0],
            "n_way": shot_shape[1],
            "n_shot": shot_shape[2],
            "feat_dim": h_s.shape[-1],
        }

        if x_query is not None:
            query_shape = x_query.shape[:-3]
            x_query_flat = x_query.view(-1, *img_shape)
            h_q_flat = self.encoder(x_query_flat).view(*query_shape, -1)
            n_query = query_shape[1] // shot_shape[1]
            episode_state["h_q_flat"] = h_q_flat
            episode_state["h_q_grouped"] = h_q_flat.view(query_shape[0], shot_shape[1], n_query, -1)
            episode_state["n_query"] = n_query

        return episode_state

    def classify_queries_from_proto(self, h_q_flat, proto, temp=None):
        if temp is None:
            temp = self._temp_value(h_q_flat.device)
        h_q_norm = F.normalize(h_q_flat, dim=-1)
        proto_norm = F.normalize(proto, dim=-1)
        return utils.compute_logits(h_q_norm, proto_norm, metric="dot", temp=temp)

    def predict_diffusion_from_encoded(self, episode_state, teacher_targets, diffusion_batch, eval_mode):
        p_s = episode_state["p_s"]
        h_s = episode_state["h_s"]
        bsz, n_way, n_shot, feat_dim = h_s.shape
        bn = bsz * n_way

        p_s_flat = p_s.view(bn, feat_dim)
        h_s_flat = h_s.view(bn, n_shot, feat_dim)

        branch_outputs_flat = self.diffusion_core.forward_active_branches(
            p_s_flat,
            h_s_flat,
            diffusion_batch["r_t_dict"],
            diffusion_batch["t_flat"],
            eval_mode,
        )
        eps_hat_used_flat = self.combine_eps_outputs_flat(branch_outputs_flat, eval_mode)
        fused_residual_flat = self.fuse_residuals_flat(branch_outputs_flat, eval_mode)

        r_hat_q = self._reshape_flat(branch_outputs_flat["r_hat_q"], bsz, n_way, feat_dim)
        r_hat_o = self._reshape_flat(branch_outputs_flat["r_hat_o"], bsz, n_way, feat_dim)
        eps_hat_q = self._reshape_flat(branch_outputs_flat["eps_hat_q"], bsz, n_way, feat_dim)
        eps_hat_o = self._reshape_flat(branch_outputs_flat["eps_hat_o"], bsz, n_way, feat_dim)
        fused_residual = self._reshape_flat(fused_residual_flat, bsz, n_way, feat_dim)
        gate_values_flat = self.compute_gate_values_flat(branch_outputs_flat["c_ctx"])
        gate_values = None if gate_values_flat is None else gate_values_flat.view(bsz, n_way)
        finalized = finalize_prototypes(
            p_s=p_s,
            fused_residual=fused_residual,
            enable_clip=self.runtime_spec.get("enable_clip", True),
            clip_ratio=self.runtime_spec["clip_ratio"],
            eps_anchor=self.runtime_spec["eps_anchor"],
            enable_gate=self.runtime_spec.get("enable_gate", False),
            gate_values=gate_values,
            gate_position=self.runtime_spec.get(
                "gate_position", "post_fusion_pre_clip_pre_normalize"
            ),
        )
        return {
            "eps_hat_q": eps_hat_q,
            "eps_hat_o": eps_hat_o,
            "r_hat_q": r_hat_q,
            "r_hat_o": r_hat_o,
            "r_hat_used": finalized["r_hat_used"],
            "r_hat_used_clipped": finalized["r_hat_used_clipped"],
            "eps_hat_used_flat": eps_hat_used_flat,
            "p_final_raw": finalized["p_final_raw"],
            "p_final": finalized["p_final"],
            "clip_scale": finalized["clip_scale"],
            "clip_upper": finalized["clip_upper"],
            "gate_values": gate_values,
        }

    def sample_prototypes_from_support(self, episode_state, eval_mode, sampling_steps, eta=0.0):
        from utils.residual_sampling import sample_residual_support_only

        return sample_residual_support_only(self, episode_state, eval_mode, sampling_steps, eta=eta)

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "meta-baseline-resdiff uses explicit episode APIs; call encode_episode()/predict_diffusion_from_encoded()"
        )
