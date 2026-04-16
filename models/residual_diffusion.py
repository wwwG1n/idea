import math

import torch
import torch.nn as nn


def make_beta_schedule(train_timesteps, beta_start, beta_end, schedule="linear"):
    if schedule != "linear":
        raise ValueError("Unsupported beta schedule: {}".format(schedule))
    return torch.linspace(beta_start, beta_end, train_timesteps)


class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, t):
        half_dim = self.embed_dim // 2
        if half_dim == 0:
            return t.float().unsqueeze(-1)
        device = t.device
        scale = math.log(10000) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=device) * -scale)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class SupportConditionEncoder(nn.Module):

    def __init__(
        self,
        feature_dim,
        hidden_dim,
        time_embed_dim,
        trunk_layers,
        trunk_heads,
        trunk_ff_dim,
        dropout,
    ):
        super().__init__()
        self.anchor_proj = nn.Linear(feature_dim, hidden_dim)
        self.support_proj = nn.Linear(feature_dim, hidden_dim)
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=trunk_heads,
            dim_feedforward=trunk_ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.condition_trunk = nn.TransformerEncoder(layer, num_layers=trunk_layers)
        self.condition_norm = nn.LayerNorm(hidden_dim)

    def forward(self, p_s_flat, h_s_flat, t_flat):
        anchor_token = self.anchor_proj(p_s_flat).unsqueeze(1)
        support_tokens = self.support_proj(h_s_flat)
        time_token = self.time_proj(self.time_embed(t_flat)).unsqueeze(1)
        tokens = torch.cat([anchor_token, support_tokens, time_token], dim=1)
        trunk_out = self.condition_trunk(tokens)
        return self.condition_norm(trunk_out.mean(dim=1))


class ResidualBranchHead(nn.Module):

    def __init__(self, hidden_dim, feature_dim):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, feature_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, residual_token, c_ctx):
        x = torch.cat([residual_token, c_ctx], dim=-1)
        return self.fc2(self.act(self.fc1(x)))


class ResidualDiffusionCore(nn.Module):

    def __init__(
        self,
        feature_dim,
        hidden_dim,
        time_embed_dim,
        trunk_layers,
        trunk_heads,
        trunk_ff_dim,
        dropout,
        train_timesteps,
        beta_schedule,
        beta_start,
        beta_end,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.train_timesteps = train_timesteps
        self.condition_encoder = SupportConditionEncoder(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            time_embed_dim=time_embed_dim,
            trunk_layers=trunk_layers,
            trunk_heads=trunk_heads,
            trunk_ff_dim=trunk_ff_dim,
            dropout=dropout,
        )
        self.residual_proj = nn.Linear(feature_dim, hidden_dim)
        self.head_q = ResidualBranchHead(hidden_dim, feature_dim)
        self.head_o = ResidualBranchHead(hidden_dim, feature_dim)

        betas = make_beta_schedule(
            train_timesteps=train_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            schedule=beta_schedule,
        )
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def _extract(self, buf, t, like):
        out = buf.to(like.device).gather(0, t.long())
        return out.view(-1, *([1] * (like.dim() - 1)))

    def q_sample(self, r0, t, eps):
        alpha_bar = self._extract(self.alpha_bars, t, r0)
        return alpha_bar.sqrt() * r0 + (1.0 - alpha_bar).sqrt() * eps

    def predict_r0_from_eps(self, r_t, eps_hat, t):
        alpha_bar = self._extract(self.alpha_bars, t, r_t)
        return (r_t - (1.0 - alpha_bar).sqrt() * eps_hat) / alpha_bar.sqrt()

    def _forward_branch(self, branch_head, p_s_flat, h_s_flat, r_t_flat, t_flat):
        c_ctx = self.condition_encoder(p_s_flat, h_s_flat, t_flat)
        residual_token = self.residual_proj(r_t_flat)
        eps_hat = branch_head(residual_token, c_ctx)
        r_hat = self.predict_r0_from_eps(r_t_flat, eps_hat, t_flat)
        return eps_hat, r_hat, c_ctx

    def forward_active_branches(self, p_s_flat, h_s_flat, r_t_dict, t_flat, eval_mode):
        sample_key = next(iter(r_t_dict))
        reference = r_t_dict[sample_key]
        zeros = torch.zeros_like(reference)
        outputs = {"c_ctx": None}

        if eval_mode in ("rq", "rqro"):
            eps_hat_q, r_hat_q, c_ctx = self._forward_branch(
                self.head_q, p_s_flat, h_s_flat, r_t_dict["rq"], t_flat
            )
            outputs["eps_hat_q"] = eps_hat_q
            outputs["r_hat_q"] = r_hat_q
            outputs["c_ctx"] = c_ctx
        else:
            outputs["eps_hat_q"] = zeros
            outputs["r_hat_q"] = zeros

        if eval_mode in ("ro", "rqro"):
            eps_hat_o, r_hat_o, c_ctx = self._forward_branch(
                self.head_o, p_s_flat, h_s_flat, r_t_dict["ro"], t_flat
            )
            outputs["eps_hat_o"] = eps_hat_o
            outputs["r_hat_o"] = r_hat_o
            if outputs["c_ctx"] is None:
                outputs["c_ctx"] = c_ctx
        else:
            outputs["eps_hat_o"] = zeros
            outputs["r_hat_o"] = zeros

        return outputs
