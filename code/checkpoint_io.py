"""Checkpoint input dimensions, and the one loader that puts trained weights back into a model.

Every evaluation entry point needs (state_dim, per-step action dim) to rebuild a model before it can
load weights strictly. Models name their first projections differently, and LeWM bundles several
raw actions per plan step, so the inference lives here once.

`event_align.build_model(..., state_dict=...)` only reads a state dict to infer the architecture: it
does NOT load weights (the 2026-10-02 M4 transient and the 2026-11-25 latent-QA incidents both scored
random networks this way). Evaluation code must go through `load_trained_model`.
"""
from __future__ import annotations

import torch

_STATE_KEYS = (
    "state_encoder.proj.0.weight", "state_projector.proj.0.weight",
    "state_projector.0.weight", "state_proj.0.weight", "state_encoder.0.weight",   # last: LeWM
)
_ACTION_KEYS = ("action_encoder.proj.0.weight", "action_encoder.0.weight", "action_proj.0.weight")
_LEWM_BLOCK_KEY = "action_encoder.embed.0.weight"      # LeWM: one plan step = lewm_stride raw actions


def infer_io_dims(state_dict: dict, ck_args: dict, state_fallback=None, action_fallback=None) -> tuple:
    """(state_dim, action_dim per environment step) of the checkpoint that owns `state_dict`."""
    state_dim = next((int(state_dict[k].shape[1]) for k in _STATE_KEYS if k in state_dict), None)
    if state_dim is None:
        state_dim = ck_args.get("pad_obs_to") or state_fallback
    if _LEWM_BLOCK_KEY in state_dict:
        stride = int(ck_args.get("lewm_stride") or 5)
        block_dim = int(state_dict[_LEWM_BLOCK_KEY].shape[1])
        if block_dim % stride:
            raise ValueError(f"LeWM action block has {block_dim} controls, not a multiple of stride {stride}")
        action_dim = block_dim // stride
    elif ck_args.get("model") == "mlp_baseline":
        action_dim = int(state_dict["net.0.weight"].shape[1] - state_dict["state_proj.2.weight"].shape[0])
    else:
        action_dim = next((int(state_dict[k].shape[1]) for k in _ACTION_KEYS if k in state_dict), None)
        if action_dim is None:
            action_dim = ck_args.get("action_dim") or action_fallback
    if state_dim is None or action_dim is None:
        raise ValueError("Cannot infer the checkpoint's input dimensions from its tensors or args")
    return int(state_dim), int(action_dim)


def load_trained_model(ckpt: dict, state_fallback=None, action_fallback=None, device="cpu"):
    """Rebuild the model of a loaded checkpoint and load its weights strictly.

    ckpt: the dict a `torch.load` of final.pt / stepN.pt returns (keys 'model' and 'args').
    Returns (model in eval mode on `device`, ck_args, state_dict with compile prefixes removed).
    """
    from code.scripts.event_align import build_model

    ck_args = ckpt.get("args", {}) or {}
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    state_dim, action_dim = infer_io_dims(sd, ck_args, state_fallback, action_fallback)
    model = build_model(ck_args.get("model"), state_dim, action_dim, ck_args, state_dict=sd)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), ck_args, sd
