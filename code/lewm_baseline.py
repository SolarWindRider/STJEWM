"""LeWM baseline for state input: the published architecture and objective of Maes et al. 2026
(arXiv 2603.19312, github.com/lucas-maes/le-wm), with the ViT replaced by an MLP over the state.

    encoder     Linear-LN-GELU-Linear-LN                        state -> D
    projector   MLP D-2048-D with BatchNorm                   -> z, the JEPA embedding
    predictor   official `Predictor` (causal, AdaLN-zero on the action embedding, dropout 0.1)
    pred_proj   MLP D-2048-D with BatchNorm
    action      official `Embedder` over one action BLOCK = `stride` consecutive raw actions
                (frame skip 5, as in the paper)
    loss        MSE(predict(z_0..z_{K-2}, a_0..a_{K-2}), z_1..z_{K-1}) + lambda * SIGReg(z)

The action never enters the encoder, and SIGReg acts on the same embedding that is predicted and
planned with. `predict` is one-block-ahead: its output at position j is the latent after the action
block aligned with token j, so the CEM reads it exactly like any other model's `predict`.

[2026-11-24] Replaces `lewm_transformer_baseline.py`. That baseline shared one transformer between
encoder and predictor, conditioned AdaLN on the state instead of the action, added the action
embedding into the residual stream (so the "latent" depended on the action) and regularized the
encoder output instead of the planned embedding. It never learned latent dynamics: on PushT its
one-step latent prediction was worse than copying the previous latent (R^2 < 0 from 5k to 90k
training steps, 0% goal reaching), whereas this architecture reaches 77% after 20k steps and 90%
after 160k steps (audit v9, H5 / H9 / `h9_learning_curve.json`).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from stable_worldmodel.wm.lewm import module as LMOD

LEWM_STRIDE = 5          # raw actions per action block (paper: frame skip of 5)
LEWM_HISTORY = 3         # predictor positions (paper: history length 3 for PushT / OGBench-Cube)


class LeWMStateBaseline(nn.Module):
    action_block: int          # raw actions bundled in one plan step
    predict_context_len: int   # tokens `predict` may look back over

    def __init__(
        self,
        state_dim: int,
        action_dim: int,                 # raw actions per environment step
        *,
        stride: int = LEWM_STRIDE,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        history: int = LEWM_HISTORY,
    ):
        super().__init__()
        if min(state_dim, action_dim, stride, embed_dim, depth, heads, mlp_dim, history) < 1:
            raise ValueError("LeWM dimensions must be positive integers")
        self.state_dim = int(state_dim)
        self.raw_action_dim = int(action_dim)
        self.action_block = int(stride)
        self.predict_context_len = int(history)
        self.action_dim = self.action_block * self.raw_action_dim     # one plan step = one block
        hidden = 4 * embed_dim
        mlp = lambda: LMOD.MLP(input_dim=embed_dim, hidden_dim=mlp_dim, output_dim=embed_dim,
                               norm_fn=nn.BatchNorm1d)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.projector = mlp()
        self.predictor = LMOD.Predictor(
            num_frames=history, input_dim=embed_dim, hidden_dim=embed_dim, output_dim=embed_dim,
            depth=depth, heads=heads, mlp_dim=mlp_dim, dim_head=64, dropout=dropout, emb_dropout=0.0,
        )
        self.action_encoder = LMOD.Embedder(input_dim=self.action_dim, smoothed_dim=self.action_dim,
                                            emb_dim=embed_dim, mlp_scale=4)
        self.pred_proj = mlp()
        # States and raw actions are standardised with the training data's per-dimension
        # mean/std (the state analogue of the paper's pixel normalisation and of the planner's
        # StandardScaler). The buffers travel with the checkpoint, so evaluation needs no stats.
        self.register_buffer("obs_mean", torch.zeros(self.state_dim))
        self.register_buffer("obs_std", torch.ones(self.state_dim))
        self.register_buffer("act_mean", torch.zeros(self.raw_action_dim))
        self.register_buffer("act_std", torch.ones(self.raw_action_dim))

    @staticmethod
    def _stats(mean, std, size, device, what: str):
        mean = torch.as_tensor(mean, dtype=torch.float32).reshape(-1).to(device)
        std = torch.as_tensor(std, dtype=torch.float32).reshape(-1).to(device)
        if mean.shape != (size,) or std.shape != (size,) or bool((std <= 0).any()) or not torch.isfinite(mean).all():
            raise ValueError(f"{what} statistics must have {size} entries with a positive finite std")
        return mean, std

    def set_input_stats(self, obs_mean, obs_std, act_mean, act_std) -> None:
        """Per-dimension mean / std of the training states and raw actions (identity by default)."""
        args = []
        for mean, std, size, what in ((obs_mean, obs_std, self.state_dim, "observation"),
                                      (act_mean, act_std, self.raw_action_dim, "action")):
            args.extend(self._stats(mean, std, size, self.obs_mean.device, what))
        with torch.no_grad():
            for buffer, value in zip((self.obs_mean, self.obs_std, self.act_mean, self.act_std), args):
                buffer.copy_(value)

    def forward(self, state, action=None):
        """state (..., D_obs) frames -> {'emb': (..., D), 'emb_pre_cell': (..., D)}.

        The embedding is action-free, so a frame is encoded the same way whether it is a context,
        a goal, or a prediction target.
        """
        shp = state.shape
        x = ((state - self.obs_mean) / self.obs_std).reshape(-1, shp[-1])
        pre = self.state_encoder(x)
        emb = self.projector(pre)
        return {"emb": emb.reshape(*shp[:-1], -1), "emb_pre_cell": pre.reshape(*shp[:-1], -1)}

    def predict(self, ctx_emb, ctx_act):
        """ctx_emb (B, k, D) latents, ctx_act (B, k, stride * A) raw action blocks -> (B, k, D).

        Output position j is the latent one block after token j.
        """
        b, k, d = ctx_emb.shape
        if ctx_act.shape[-1] != self.action_dim:
            raise ValueError(f"LeWM expects action blocks of {self.action_dim} controls, got {ctx_act.shape[-1]}")
        raw = ctx_act.reshape(b, k, self.action_block, self.raw_action_dim)
        raw = ((raw - self.act_mean) / self.act_std).reshape(b, k, self.action_dim)
        hidden = self.predictor(ctx_emb, self.action_encoder(raw))
        return self.pred_proj(hidden.reshape(-1, d)).reshape(b, k, d)


def lewm_arch_from_checkpoint(ck_args: dict, state_dict: dict | None = None) -> dict:
    """Keyword arguments that rebuild the LeWM baseline a checkpoint was trained with."""
    arch = dict(
        stride=int(ck_args.get("lewm_stride") or LEWM_STRIDE),
        history=int(ck_args.get("lewm_history") or LEWM_HISTORY),
        dropout=float(ck_args.get("lewm_dropout", 0.1)),
    )
    if state_dict is not None and "predictor.pos_embedding" in state_dict:
        arch["history"] = int(state_dict["predictor.pos_embedding"].shape[1])
        arch["embed_dim"] = int(state_dict["predictor.pos_embedding"].shape[2])
        arch["depth"] = 1 + max(int(k.split(".")[3]) for k in state_dict
                                if k.startswith("predictor.transformer.layers."))
        layer0 = "predictor.transformer.layers.0."
        arch["mlp_dim"] = int(state_dict[layer0 + "mlp.net.4.weight"].shape[1])
        arch["heads"] = int(state_dict[layer0 + "attn.to_qkv.weight"].shape[0]) // (3 * 64)
    else:
        arch.update(embed_dim=int(ck_args.get("embed_dim") or 192),
                    depth=int(ck_args.get("lewm_depth") or 6),
                    heads=int(ck_args.get("lewm_heads") or 16),
                    mlp_dim=int(ck_args.get("lewm_mlp_dim") or 2048))
    return arch
