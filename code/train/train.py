"""Single canonical trainer for STJEWM (pure SNN) and LeWM-style baseline.

Replaces the old stage34/stage39/stage47 trainers (now deleted).

Single trainer, model architecture arg controls whether we get the SNN or the
Transformer baseline. Hyperparams via args. Loss is the same LeWM-derived
two-term objective: pred_loss + lambda_sigreg * sigreg_loss + lambda_goal * goal_loss.

Usage:
    python -m code.train.train --model stjewm --data ... --out ...
    python -m code.train.train --model lewm_baseline --data ... --out ...
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Optional

# Register stable_worldmodel envs before any loader / eval can use them
import stable_worldmodel  # noqa: F401

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
sys.path.insert(0, "/home/lx/snn")

from code.core.encode import assert_model_compatible
from code.data import load_dataset
from code.sigreg import SIGReg
from code.native_losses import (
    NATIVE_LOSS_DISPATCH,
    stjewm_loss,
    alif_timecell_loss,
    lif_transformer_loss,
    stacked_lif_loss,
)

TRAINING_PROTOCOL_VERSION = "causal_grad_sigreg_B_20260916"
TRAINING_SOURCE_FILES = (
    "../LeWM/src/__init__.py",
    "../LeWM/src/encoder.py",
    "code/__init__.py",
    "code/core/__init__.py",
    "code/core/encode.py",
    "code/core/pixel_pre.py",
    "code/train/__init__.py",
    "code/train/train.py",
    "code/stjewm.py",
    "code/snn_cell.py",
    "code/lewm_baseline.py",
    "code/data/frameskip.py",
    "code/gru_baseline.py",
    "code/mlp_baseline.py",
    "code/stacked_lif_baseline.py",
    "code/lif_transformer_baseline.py",
    "code/alif_timecell_baseline.py",
    "code/native_losses.py",
    "code/sigreg.py",
)
DATA_SOURCE_FILES = (
    "code/data/__init__.py",
    "code/data/base.py",
    "code/data/loaders.py",
    "code/data/multi_env.py",
    "code/data/delayed_t_maze.py",
    "code/data/dmc_pixel.py",
    "code/core/envs/__init__.py",
    "code/core/envs/base.py",
    "code/core/envs/dmc_env.py",
    "code/core/envs/delayed_t_maze.py",
    "code/core/envs/swm_envs.py",
    "code/core/envs/reacher_env.py",
    "code/core/envs/gym_envs.py",
    "code/core/envs/event_window.py",
)


def source_sha256(relative_paths) -> dict:
    """Fingerprint the same audited source registry for every checkpoint."""
    root = Path(__file__).resolve().parents[2]
    return {
        relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
        for relative in sorted(relative_paths)
    }


def prediction_terms(model, emb, action, history_size, t_pred):
    """One-step-ahead (prediction, target) pair for the JEPA loss.

    `model.predict` is causal, so its output at position k is the prediction of frame k+1 --
    the convention the CEM planner relies on. Positions 0..t_pred-1 are therefore supervised
    against frames 1..t_pred. (`emb[:, history_size : history_size + t_pred]` would be an
    H-step-ahead target for H > 1, which the planner then misreads.)
    """
    pred = model.predict(emb[:, :history_size], action[:, :history_size])[:, :t_pred]
    return pred, emb[:, 1:1 + t_pred]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["stjewm", "lewm_baseline", "gru_baseline", "mlp_baseline",
                                       "stacked_lif_trace", "stacked_lif_free",
                                       "lif_transformer_baseline",
                                       "alif_timecell_baseline"], required=True,
                   help="Which model architecture to train")
    p.add_argument("--env-kind", required=False, default=None,
                   help="Loader kind: pusht, tworoom, reacher_4d, reacher_lewm, "
                        "reacher_full, ogb_cube, dmc, mujoco_3d, dmc_pixel, gym_live. "
                        "Required unless --multi-env-spec is set.")
    p.add_argument("--image-size", type=int, default=84,
                   help="For dmc_pixel: pixel render size (default 84 for speed; "
                        "use 224 for ViT-Tiny default, 56 for fastest).")
    p.add_argument("--multi-env-spec", default=None,
                   help="Path to a JSON file with shape "
                        "[{env_kind, path, history_size, goal_offset, max_windows, env_id}, ...]. "
                        "Mutually exclusive with --env-kind for the dataset layer; "
                        "when set, --pad-obs-to and --action-dim should be set too.")
    p.add_argument("--pad-obs-to", type=int, default=None,
                   help="If set, pad each loaded obs to this dim at the data layer. "
                        "Required for generalist training.")
    p.add_argument("--action-dim", type=int, default=None,
                   help="Override the per-env action_dim used to construct the model. "
                        "Required for generalist training; sets a fixed action_dim across envs.")
    p.add_argument("--embed-dim", type=int, default=None,
                   help="Override the embed_dim used by build_model (e.g. 192 for generalist LeWM). "
                        "If None, build_model picks per-model defaults.")
    p.add_argument("--data", default=None,
                   help="Path to data file (or env_id for gym_live; not required for env-based loaders like ogb_cube_env)")
    p.add_argument("--out", required=True)
    p.add_argument("--no-amp", action="store_true",
                   help="Disable bf16 autocast (fp32 forward) for unstable large-scale data")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=None,
                   help="AdamW learning rate (default: 5e-5 for lewm_baseline as in the paper, 3e-4 otherwise)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--n-layers", type=int, default=4,
                   help="Number of SNN/Transformer layers (default 4 for STJEWM, 6 for LeWM-style baseline)")
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="Per-model override for the main hidden channel width. "
                        "Used to reach a target parameter count. Applies to "
                        "all non-STJEWM models; ignored by STJEWM (uses embed_dim).")
    p.add_argument("--mlp-hidden", type=int, default=None,
                   help="Override for MLP hidden_dim specifically (default=512 for ~5M).")
    p.add_argument("--mlp-layers", type=int, default=None,
                   help="Override for MLP num_layers specifically (default=13 for ~5M).")
    p.add_argument("--stacked-lif-layers", type=int, default=None,
                   help="Override for Stacked-LIF n_layers specifically (default=8 for ~5M).")
    p.add_argument("--stacked-lif-din", type=int, default=None,
                   help="Override for Stacked-LIF d_in specifically (default=672 trace / 640 free).")
    p.add_argument("--lambda-sigreg", type=float, default=0.09)
    p.add_argument("--lambda-goal", type=float, default=0.5)
    p.add_argument("--block-mode", default="per_step",
                   choices=["per_step", "ordered", "mean_pool", "shuffled", "pulse", "hold"],
                   help="STJEWM action temporal encoding (v4-P3: block_k>1 arms)")
    p.add_argument("--block-k", type=int, default=1,
                   help="STJEWM action block length in env steps (v4-P3)")
    p.add_argument("--timescale-scale", type=float, default=1.0,
                   help="STJEWM neural timescale scale: 0.5 short / 1.0 nominal / 2.0 long")
    p.add_argument("--act-at-head", action="store_true",
                   help="action embedding bypasses the spiking stack (added to readout output)")
    p.add_argument("--action-film", action="store_true",
                   help="STJEWM: FiLM-modulate the state pathway with an action embedding "
                        "(multiplicative action injection; additive-only training lets "
                        "random-action data ignore the action pathway)")
    p.add_argument("--lambda-act-contrast", type=float, default=0.0,
                   help="STJEWM: hinge loss requiring the true-action prediction to beat a "
                        "shuffled-action prediction of the same states by --act-contrast-margin")
    p.add_argument("--act-contrast-margin", type=float, default=1.0)
    p.add_argument("--lambda-rollout", type=float, default=0.0,
                   help="STJEWM: free-running k-step latent rollout loss (closes the "
                        "teacher-forcing gap behind open-loop drift)")
    p.add_argument("--rollout-k", type=int, default=5)
    p.add_argument("--goal-offset", type=int, default=5)
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--t-pred", type=int, default=3,
                   help="Number of next-step predictions per loss term. Independent of goal_offset.")
    p.add_argument("--max-windows", type=int, default=None,
                   help="Cap dataset size (for fast smoke tests)")
    p.add_argument("--n-episodes", type=int, default=50,
                   help="Number of episodes to collect (for env-based data, e.g. ogb_cube_env)")
    p.add_argument("--max-steps-per-ep", type=int, default=200,
                   help="Max steps per collected episode (for env-based data)")
    p.add_argument("--readout-mode", type=str, default="hidden_leak",
                   choices=["trace_only", "hidden_leak", "membrane_readout",
                            "spike_only", "rate_only", "no_trace", "raw_spike", "fusion"],
                   help="STJEWM readout mode (membrane-forbidden protocol)")
    p.add_argument("--steps", type=int, default=None,
                   help="Optimizer-step budget. When set it replaces --epochs: the loader cycles "
                        "until this many updates have been made.")
    p.add_argument("--lewm-stride", type=int, default=5,
                   help="LeWM action block: raw actions per latent step (paper frame skip).")
    p.add_argument("--lewm-frames", type=int, default=4,
                   help="LeWM frames per training window (paper: history 3 + 1 prediction).")
    p.add_argument("--lewm-depth", type=int, default=6)
    p.add_argument("--lewm-heads", type=int, default=16)
    p.add_argument("--lewm-mlp-dim", type=int, default=2048)
    p.add_argument("--lewm-dropout", type=float, default=0.1)
    p.add_argument("--lewm-history", type=int, default=3)
    args = p.parse_args()
    # Validate that exactly one of --env-kind / --multi-env-spec is set
    if args.env_kind is None and args.multi_env_spec is None:
        p.error("One of --env-kind or --multi-env-spec is required.")
    if args.env_kind is not None and args.multi_env_spec is not None:
        p.error("--env-kind and --multi-env-spec are mutually exclusive.")
    return args

# Model builders
# ============================================================
def build_model(model_kind: str, obs_dim: int, action_dim: int, n_layers: int,
                readout_mode: str = "hidden_leak", embed_dim: Optional[int] = None,
                hidden_dim: Optional[int] = None,
                mlp_hidden: Optional[int] = None, mlp_layers: Optional[int] = None,
                stacked_lif_layers: Optional[int] = None, stacked_lif_din: Optional[int] = None,
                image_size: int = 0, lewm_arch: Optional[dict] = None,
                action_film: bool = False, block_mode: str = "per_step",
                block_k: int = 1, timescale_scale: float = 1.0,
                act_at_head: bool = False):
    """5M-aligned builders (v0.7.14).
    All non-STJEWM baselines can be widened/deepened via per-model flags to
    match STJEWM's 5.06M trainable. STJEWM itself is fixed: 4 layers x 192
    embed x 3 compartments = 5.06M (the rest of the 10.57M is the frozen ViT).
    """
    if model_kind == "stjewm":
        from code.stjewm import STJEWM
        # Route on pixel geometry, NOT on image_size>0: a state run may carry
        # --image-size (e.g. 224) purely to size the frozen ViT so ckpts match
        # the 5M-main 257-patch layout. Forcing state_dim=None whenever
        # image_size>0 made state vectors feed the ViT (crash) in such runs.
        # Pixel mode (obs_dim == 3*H^2) passes state_dim=None so the
        # state_dim heuristic inside STJEWM doesn't double-treat pixel as
        # state.
        is_pixel = image_size > 0 and obs_dim == 3 * image_size * image_size
        stjewm_state_dim = None if is_pixel else obs_dim
        return STJEWM(
            d_hid=192, embed_dim=192,
            action_dim=action_dim, action_emb_dim=192,
            state_dim=stjewm_state_dim,
            cell_n_layers=n_layers, n_d=3,
            trace_beta=0.9, freeze_encoder=True,
            image_size=image_size if image_size > 0 else 84,
            patch_size=14,
            readout_mode=readout_mode,
            action_film=action_film,
            block_mode=block_mode, block_k=block_k,
            timescale_scale=timescale_scale,
            act_at_head=act_at_head,
        )
    if model_kind == "lewm_baseline":
        # Published LeWM (predictor 10.79M of 12.69M): the baseline keeps its own size.
        from code.lewm_baseline import LeWMStateBaseline
        return LeWMStateBaseline(
            state_dim=obs_dim, action_dim=action_dim, embed_dim=(embed_dim or 192),
            **(lewm_arch or {}),
        )
    if model_kind == "gru_baseline":
        from code.gru_baseline import GRUBaseline
        # 5M: hidden_dim=560 num_layers=2 -> 5.13M
        return GRUBaseline(state_dim=obs_dim, action_dim=action_dim,
                           hidden_dim=(hidden_dim or 560), num_layers=2,
                           image_size=image_size)
    if model_kind == "mlp_baseline":
        from code.mlp_baseline import make_mlp_baseline
        # 5M: hidden=640 num_layers=12 -> 5.00M (no recurrence, still collapse-control)
        return make_mlp_baseline(
            state_dim=obs_dim, action_dim=action_dim,
            hidden_dim=(mlp_hidden if mlp_hidden is not None else (hidden_dim or 640)),
            num_layers=(mlp_layers if mlp_layers is not None else 12),
            image_size=image_size,
        )
    if model_kind == "stacked_lif_trace":
        from code.stacked_lif_baseline import make_stacked_lif_trace
        # 5M: d_in=672 num_layers=8 -> 5.11M
        return make_stacked_lif_trace(
            state_dim=obs_dim, action_dim=action_dim,
            d_in=(stacked_lif_din or 672), embed_dim=(stacked_lif_din or 672),
            n_layers=(stacked_lif_layers or 8), trace_beta=0.9, k_avg=4,
            image_size=image_size,
        )
    if model_kind == "stacked_lif_free":
        from code.stacked_lif_baseline import make_stacked_lif_free
        return make_stacked_lif_free(
            state_dim=obs_dim, action_dim=action_dim,
            d_in=(stacked_lif_din or 640), embed_dim=(stacked_lif_din or 640),
            n_layers=(stacked_lif_layers or 8), trace_beta=0.9,
            image_size=image_size,
        )
    if model_kind == "lif_transformer_baseline":
        from code.lif_transformer_baseline import make_lif_transformer
        # 5M: d_snn=288 d_tx=288 num_layers=3 -> 5.12M
        return make_lif_transformer(
            state_dim=obs_dim, action_dim=action_dim,
            d_snn=288, d_tx=288, num_layers=3, num_heads=8,
            image_size=image_size,
        )
    if model_kind == "alif_timecell_baseline":
        from code.alif_timecell_baseline import ALIFTimecellBaseline
        return ALIFTimecellBaseline(
            state_dim=obs_dim, action_dim=action_dim,
            d_hid=186, n_layers=2,
            image_size=image_size,
        )

def training_data_provenance(args, dataset) -> dict:
    """Record actual dataset protocols/counts and the full audited data sources."""
    from code.data.delayed_t_maze import MAZE_DATA_PROTOCOL_VERSION
    from code.data.dmc_pixel import PIXEL_DATA_PROTOCOL_VERSION
    from code.data.loaders import DATA_LOADER_PROTOCOL_VERSION

    spec_identity = None
    if args.multi_env_spec is not None:
        spec_path = Path(args.multi_env_spec).resolve()
        spec_bytes = spec_path.read_bytes()
        raw = json.loads(spec_bytes)
        entries = raw["specs"] if isinstance(raw, dict) else raw
        spec_identity = {
            "path": str(spec_path),
            "sha256": hashlib.sha256(spec_bytes).hexdigest(),
        }
    else:
        entries = [{
            "env_kind": args.env_kind, "path": args.data,
            "history_size": args.history_size, "goal_offset": args.goal_offset,
            "max_windows": args.max_windows,
        }]
    children = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    if len(children) != len(entries):
        raise ValueError("Dataset children do not match the recorded training input specs")
    inputs = []
    protocols = set()
    for entry, child in zip(entries, children):
        while hasattr(child, "_base"):
            child = child._base
        protocol = getattr(child, "data_protocol_version", DATA_LOADER_PROTOCOL_VERSION)
        protocols.add(protocol)
        identity = dict(entry)
        identity["data_protocol_version"] = protocol
        identity["emitted_windows"] = len(child)
        if hasattr(child, "total_valid_windows"):
            identity["legal_windows"] = int(child.total_valid_windows)
        if hasattr(child, "collection_metadata"):
            identity["collection_metadata"] = child.collection_metadata
        source = entry.get("path") or entry.get("data")
        if source is not None:
            path = Path(source).resolve()
            if path.exists():
                stat = path.stat()
                identity["resolved_data"] = {
                    "path": str(path), "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            else:
                identity["environment_or_loader_source"] = source
        inputs.append(identity)
    if protocols == {PIXEL_DATA_PROTOCOL_VERSION}:
        loader_protocol = PIXEL_DATA_PROTOCOL_VERSION
    elif MAZE_DATA_PROTOCOL_VERSION in protocols and protocols <= {
        DATA_LOADER_PROTOCOL_VERSION, MAZE_DATA_PROTOCOL_VERSION,
    }:
        loader_protocol = MAZE_DATA_PROTOCOL_VERSION
    elif protocols == {DATA_LOADER_PROTOCOL_VERSION}:
        loader_protocol = DATA_LOADER_PROTOCOL_VERSION
    else:
        raise ValueError(f"Unsupported mixture of training data protocols: {sorted(protocols)}")
    return {
        "loader_protocol": loader_protocol,
        "loader_source_sha256": source_sha256(DATA_SOURCE_FILES),
        "spec": spec_identity,
        "inputs": inputs,
        "emitted_windows": len(dataset),
    }


def training_source_provenance() -> dict:
    """Record the full audited trainer/model/loss registry, including all variants."""
    return {
        "protocol_version": TRAINING_PROTOCOL_VERSION,
        "source_sha256": source_sha256(TRAINING_SOURCE_FILES),
    }


# ============================================================
# Training loop (single canonical)
# ============================================================
def train(
    model,
    loader: DataLoader,
    args,
    device: str,
    save_dir: Path,
    n_windows_per_epoch: int,
):
    """Canonical training loop.
    Loss dispatch (v0.7+): each SNN baseline uses its native loss via
    code.native_losses.NATIVE_LOSS_DISPATCH.
        - lewm_baseline: published objective (next-embedding MSE + SIGReg on the planned embedding)
        - stjewm / gru / mlp: 3-term pred + sigreg + goal
        - alif_timecell_baseline: 2-term pred + L1 spike sparsity
        - lif_transformer_baseline: 4-term pred + KL + recon + sparse
        - stacked_lif_{trace,free}: 3-term pred + sparse + action (action=0 in CEM-eval)
    """
    from code.sigreg import SIGReg
    data_provenance = training_data_provenance(args, loader.dataset)
    training_provenance = training_source_provenance()
    print(f"[train/{args.model}] data provenance: "
          f"{json.dumps(data_provenance, sort_keys=True)}", flush=True)
    print(f"[train/{args.model}] training provenance: "
          f"{json.dumps(training_provenance, sort_keys=True)}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_name = type(model).__name__
    print(
        f"[train/{args.model}] {model_name} params total={n_params/1e6:.2f}M "
        f"trainable={n_train/1e6:.2f}M, {n_windows_per_epoch} windows/epoch, "
        f"batch={args.batch}, steps={args.epochs * len(loader) if args.steps is None else args.steps}, lr={args.lr}, "
        f"lambda_sigreg={args.lambda_sigreg}, lambda_goal={args.lambda_goal}, "
        f"goal_offset={args.goal_offset}, history={args.history_size}",
        flush=True,
    )
    t0 = time.time()
    step = 0
    H = args.history_size
    T_pred = min(H, args.t_pred, args.goal_offset)  # never exceed history, t_pred, or goal_offset
    losses_log = []
    per_epoch = len(loader)
    if per_epoch == 0:
        raise ValueError("The training loader is empty (dataset smaller than one batch?)")
    total_steps = args.epochs * per_epoch if args.steps is None else args.steps
    epoch = 0
    while step < total_steps:
        epoch += 1
        for batch in loader:
            state = batch["state"].to(device)            # (B, W, D)
            action = batch["action"].to(device)          # (B, W, A)
            optimizer.zero_grad()
            amp_ctx = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
                       if not args.no_amp else contextlib.nullcontext())
            with amp_ctx:
                out = model(state, action)
                emb = out["emb"]
                emb_pre = out["emb_pre_cell"]
                # JEPA prediction term: one-step-ahead targets (see prediction_terms).
                pred_emb, tgt_emb = prediction_terms(model, emb, action, H, T_pred)
                pred_loss = F.mse_loss(pred_emb, tgt_emb)

                # ============== Native-loss dispatch ==============
                # v0.7: Each SNN baseline has its own native loss; the
                # trainer dispatches on args.model and uses the appropriate
                # function from code/native_losses. STJEWM and the
                # Transformer/RNN/MLP baselines still use the 3-term loss
                # (pred + sigreg + goal). ALIFTimecell, LIFTransformer, Stacked-LIF
                # use their paper-native losses.
                model_kind = args.model
                loss_fn = NATIVE_LOSS_DISPATCH.get(model_kind, stjewm_loss)
                if args.model == "lewm_baseline":
                    # Published LeWM objective: prediction_terms already pairs position j with
                    # frame j+1; SIGReg acts on the embedding that is predicted and planned with.
                    sigreg_loss = sigreg(emb.transpose(0, 1))
                    loss = pred_loss + args.lambda_sigreg * sigreg_loss
                    parts = {"pred": pred_loss.item(), "sigreg": sigreg_loss.item(), "total": loss.item()}
                elif loss_fn is stjewm_loss:
                    # 3-term JEPA loss: pred + lambda_sigreg*sigreg + lambda_goal*goal
                    sigreg_loss = sigreg(emb_pre.transpose(0, 1))
                    with torch.no_grad():
                        goal_state = state[:, H + args.goal_offset:H + args.goal_offset + 1]
                        zero_act_g = torch.zeros(
                            goal_state.shape[0], 1, action.shape[-1],
                            device=device, dtype=action.dtype,
                        )
                        out_goal = model(goal_state, zero_act_g)
                        goal_emb_target = out_goal["emb"][:, 0]
                    full_state = state[:, :H + args.goal_offset]
                    full_action = action[:, :H + args.goal_offset]
                    out_full = model(full_state, full_action)
                    goal_pred = out_full["emb"][:, -1]
                    loss, parts = loss_fn(
                        pred_emb, tgt_emb, emb_pre, sigreg,
                        goal_pred, goal_emb_target,
                        args.lambda_sigreg, args.lambda_goal,
                    )
                    if args.lambda_act_contrast > 0 or args.lambda_rollout > 0:
                        # v4 improvement arms: make the action pathway load-bearing
                        # (contrast) and close the teacher-forcing gap (rollout).
                        if args.lambda_act_contrast > 0:
                            perm = torch.randperm(pred_emb.shape[0], device=device)
                            act_s = action[:, :H][perm]
                            emb_s = model(state[:, :H], act_s)["emb"]
                            pred2, _ = prediction_terms(model, emb_s, act_s, H, T_pred)
                            contrast = F.relu(args.act_contrast_margin
                                              + F.mse_loss(pred2, tgt_emb.detach())
                                              - pred_loss).mean()
                            loss = loss + args.lambda_act_contrast * contrast
                            parts["act_con"] = contrast.item()
                        if args.lambda_rollout > 0:
                            z_hist = emb[:, :H].clone()
                            tot = pred_emb.new_zeros(())
                            for j in range(args.rollout_k):
                                a_win = action[:, j: j + H]
                                nxt = model.predict(z_hist, a_win)[:, -1]
                                tot = tot + F.mse_loss(nxt, tgt_emb[:, min(j, tgt_emb.shape[1] - 1)].detach())
                                z_hist = torch.cat([z_hist[:, 1:], nxt.unsqueeze(1)], dim=1)
                            rollout_loss = tot / args.rollout_k
                            loss = loss + args.lambda_rollout * rollout_loss
                            parts["rollout"] = rollout_loss.item()
                elif loss_fn is alif_timecell_loss:
                    # 2-term: pred + L1 spike sparsity. No sigreg / no goal.
                    loss, parts = loss_fn(
                        pred_emb, tgt_emb,
                        spike_layers=out.get("spike_layers", []),
                        goal_pred=None, goal_emb=None,
                        lambda_pred=1.0, lambda_sparse=1e-3, lambda_goal=0.0,
                    )
                elif loss_fn is lif_transformer_loss:
                    # 4-term: pred + KL + recon + sparse. State-based obs
                    # means no recon. LIF encoder is deterministic (no VAE),
                    # so mu=logvar=None and lambda_kl * 0 is fine.
                    spike_count = out.get("spike_count", out.get("spike"))
                    loss, parts = loss_fn(
                        pred_emb, tgt_emb,
                        obs_recon=None, obs_target=None,
                        mu=out.get("mu"), logvar=out.get("logvar"),
                        spike_count=spike_count,
                        lambda_recon=0.0, lambda_kl=1e-3,
                        lambda_pred=1.0, lambda_sparse=1e-3,
                    )
                elif loss_fn is stacked_lif_loss:
                    # 3-term: pred + sparse + action. No action supervision
                    # in CEM-eval, so action term is 0. Reduces to pred + sparse.
                    loss, parts = loss_fn(
                        pred_emb, tgt_emb,
                        spike_count=out.get("spike"),
                        action_pred=None, action_target=None,
                        lambda_pred=1.0, lambda_sparse=1e-4, lambda_action=0.0,
                    )
                else:
                    # Fallback: plain MSE.
                    loss = pred_loss
                    parts = {"pred": pred_loss.item(), "total": pred_loss.item()}

                sparsity = 1.0 - out["spike"].float().mean().item() if "spike" in out else None
            # [FIX 2026-09-02] Training was a silent no-op: loss.backward() was
            # missing, so gradients were always None and optimizer.step() never
            # changed any weight (verified: step2000.pt == final.pt, flat loss).
            # bf16 autocast does not need a GradScaler; plain backward suffices.
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % args.log_every == 0:
                elapsed = time.time() - t0
                speed = step / elapsed if elapsed > 0 else 0
                eta = (total_steps - step) / speed if speed > 0 else 0
                sparsity = 1.0 - out["spike"].float().mean().item() if "spike" in out else None
                sparsity_str = f" sparsity={sparsity:.3f}" if sparsity is not None else ""
                # Build a flat string from whatever loss terms are in `parts`.
                # STJEWM/JePA: pred/sigreg/goal. ALIFTimecell: pred/sparse.
                # LIFTransformer: pred/kl/recon/sparse. Stacked-LIF: pred/sparse/action.
                def _fmt(p: dict) -> str:
                    keys = ("pred", "sigreg", "goal", "sparse", "kl", "recon", "action",
                            "act_con", "rollout")
                    return " ".join(
                        f"{k}={p[k]:.4f}" for k in keys if k in p and p[k] is not None
                    )
                print(
                    f"[train/{args.model}] ep {epoch} step {step}/{total_steps} "
                    f"{_fmt(parts)} total={loss.item():.4f} "
                    f"speed={speed:.2f}/s ETA={eta/3600:.1f}h{sparsity_str}",
                    flush=True,
                )
                log_entry = {"step": step, "total": float(loss.item())}
                log_entry.update({k: float(v) for k, v in parts.items()})
                losses_log.append(log_entry)
            if args.save_every > 0 and step % args.save_every == 0:
                ck_path = save_dir / f"step{step}.pt"
                torch.save({
                    "model": model.state_dict(),
                    "args": vars(args),
                    "step": step,
                    "training_protocol_version": TRAINING_PROTOCOL_VERSION,
                    "training_provenance": training_provenance,
                    "data_protocol_version": data_provenance["loader_protocol"],
                    "data_provenance": data_provenance,
                }, ck_path)
                print(f"[train/{args.model}] saved {ck_path}", flush=True)
            if step >= total_steps:
                break
    final_path = save_dir / "final.pt"
    torch.save({
        "model": model.state_dict(),
        "args": vars(args),
        "step": step,
        "training_protocol_version": TRAINING_PROTOCOL_VERSION,
        "training_provenance": training_provenance,
        "data_protocol_version": data_provenance["loader_protocol"],
        "data_provenance": data_provenance,
    }, final_path)
    print(f"[train/{args.model}] final saved {final_path}", flush=True)
    log_path = save_dir / "loss_log.json"
    with open(log_path, "w") as f:
        json.dump({"step": step, "losses": losses_log}, f)
    print(f"[train/{args.model}] loss log saved {log_path}")


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    if args.lr is None:
        args.lr = 5e-5 if args.model == "lewm_baseline" else 3e-4
    if args.model == "lewm_baseline":
        # Window layout: `--lewm-frames` frames; positions 0..frames-2 predict frames 1..frames-1.
        args.history_size = args.lewm_frames - 1
        args.t_pred = args.lewm_frames - 1
        args.goal_offset = max(args.goal_offset, args.lewm_stride * args.lewm_frames)
    print(f"[train/{args.model}] cmd: {vars(args)}", flush=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load dataset via unified loader (specialist OR generalist)
    if args.model == "lewm_baseline":
        # One LeWM latent step spans `--lewm-stride` environment steps: frame-skip windows.
        from code.data.frameskip import FrameSkipWindows
        if args.multi_env_spec is not None:
            from code.data import load_multi_env_frameskip_dataset_from_json
            ds = load_multi_env_frameskip_dataset_from_json(
                args.multi_env_spec, stride=args.lewm_stride, n_frames=args.lewm_frames,
                pad_obs_to=args.pad_obs_to, action_dim_target=args.action_dim,
            )
        else:
            base = load_dataset(args.env_kind, path=args.data, history_size=1,
                                goal_offset=args.goal_offset, max_windows=args.max_windows)
            ds = FrameSkipWindows(base, stride=args.lewm_stride, n_frames=args.lewm_frames)
    elif args.multi_env_spec is not None:
        # Generalist path: union of per-env datasets, padded to common obs_dim and action_dim
        from code.data import load_multi_env_dataset_from_json
        if args.pad_obs_to is None:
            raise ValueError("--pad-obs-to is required when --multi-env-spec is set")
        if args.action_dim is None:
            raise ValueError("--action-dim is required when --multi-env-spec is set")
        ds = load_multi_env_dataset_from_json(
            args.multi_env_spec,
            pad_obs_to=args.pad_obs_to,
            action_dim_target=args.action_dim,
            seed=args.seed,
        )
    elif args.env_kind == "gym_live":
        ds = load_dataset("gym_live", path=args.data, history_size=args.history_size,
                          goal_offset=args.goal_offset, n_episodes=50, seed=args.seed)
    elif args.env_kind in ("ogb_cube_env", "ogb_scene_env"):
        # env-based OGBench loader: collect from env, no path needed
        ds = load_dataset(args.env_kind, n_episodes=args.n_episodes,
                          max_steps_per_ep=args.max_steps_per_ep,
                          history_size=args.history_size,
                          goal_offset=args.goal_offset,
                          seed=args.seed)
    elif args.env_kind == "dmc_pixel":
        # v0.7.15 cross-modality: --data is the DMC env name (cartpole, cheetah, ...).
        # obs_dim is auto-set to 3*image_size*image_size, and STJEWM's
        # state_dim heuristic routes to the frozen pixel encoder.
        image_size = getattr(args, "image_size", 84)
        ds = load_dataset("dmc_pixel", path=args.data,
                          n_episodes=args.n_episodes,
                          max_episode_steps=args.max_steps_per_ep,
                          history_size=args.history_size,
                          goal_offset=args.goal_offset,
                          image_size=image_size,
                          max_windows=args.max_windows,
                          seed=args.seed)
    else:
        ds = load_dataset(args.env_kind, path=args.data, history_size=args.history_size,
                          goal_offset=args.goal_offset, max_windows=args.max_windows)

    loader = DataLoader(
        ds, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
    )

    # Determine obs_dim / action_dim from first batch.
    # For pixel obs, sample["state"] is (W, 3, H, W) 4D — total obs_dim
    # is 3 * H * W. For state obs, sample["state"] is (W, D) 2D.
    sample = ds[0]
    state_shape = sample["state"].shape  # 2D (state) or 4D (pixel)
    if len(state_shape) == 4:
        # pixel: (W, 3, H, W) — flatten channels × spatial
        obs_dim = 3 * state_shape[-1] * state_shape[-1]
    else:
        obs_dim = state_shape[-1]
    sample_action_dim = sample["action"].shape[-1] // (args.lewm_stride if args.model == "lewm_baseline" else 1)
    # In generalist mode, --action-dim overrides whatever the data layer produced
    action_dim = args.action_dim if args.action_dim is not None else sample_action_dim
    if args.action_dim is not None and args.action_dim != sample_action_dim:
        raise RuntimeError(
            f"--action-dim={args.action_dim} but dataset action_dim={sample_action_dim}; "
            "the multi-env factory should have produced this shape. Check load_multi_env_dataset."
        )

    # Build model — both architectures use 4 layers for ~5M-param match.
    # STJEWM = 4-layer SNN stack. LeWM-style = 4-layer Transformer (4-layer
    # 256-hidden is the closest match to STJEWM 5.03M: LeWM 5.07M = 0.7% delta).
    n_layers = args.n_layers
    # Save the actual n_layers used (not the user-provided default)
    args.n_layers = n_layers
    # Save embed_dim for eval (default 192, which is also LeWM's paper value; a CLI override wins)
    if args.embed_dim is None:
        args.embed_dim = 192
    # Detect pixel obs from sample shape. Per-sample state is (W, 3, H, W) for
    # pixel and (W, D) for state. Batched is (B, T, 3, H, W) and (B, T, D).
    obs_first = sample["state"]
    is_pixel_obs = (obs_first.ndim == 4 and obs_first.shape[-3] == 3)
    # State (non-pixel) mode: only STJEWM honors the CLI --image-size (default
    # 84) to size its frozen ViT so ckpts match the 224px 5M-main layout (257
    # patches) used by event_align. Other models must keep image_size=0 in state
    # mode — several baselines (e.g. StackedLIFBase) branch on `image_size > 0`
    # to route through their pixel encoder and would crash on 2D state obs
    # otherwise. Pixel mode keeps inferring from the obs shape.
    if is_pixel_obs:
        image_size = obs_first.shape[-1]
    elif args.model == "stjewm":
        image_size = getattr(args, "image_size", 0) or 0
    else:
        image_size = 0
    lewm_arch = None
    if args.model == "lewm_baseline":
        lewm_arch = dict(stride=args.lewm_stride, depth=args.lewm_depth, heads=args.lewm_heads,
                         mlp_dim=args.lewm_mlp_dim, dropout=args.lewm_dropout, history=args.lewm_history)
    model = build_model(
        args.model, obs_dim, action_dim, n_layers, args.readout_mode,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        mlp_hidden=args.mlp_hidden, mlp_layers=args.mlp_layers,
        stacked_lif_layers=args.stacked_lif_layers, stacked_lif_din=args.stacked_lif_din,
        image_size=image_size,
        lewm_arch=lewm_arch,
        action_film=bool(getattr(args, "action_film", False)),
        block_mode=getattr(args, "block_mode", "per_step"),
        block_k=getattr(args, "block_k", 1),
        timescale_scale=getattr(args, "timescale_scale", 1.0),
        act_at_head=bool(getattr(args, "act_at_head", False)),
    ).to(device)
    assert_model_compatible(model)
    if args.model == "lewm_baseline":
        from code.data.frameskip import pooled_input_stats
        stats = pooled_input_stats(ds)
        model.set_input_stats(**stats)
        print(f"[train/{args.model}] input standardisation (per raw dim): "
              f"obs_std[:6]={np.round(stats['obs_std'][:6], 4).tolist()} act_std={np.round(stats['act_std'], 4).tolist()}",
              flush=True)

    save_dir = Path(args.out)
    save_dir.mkdir(parents=True, exist_ok=True)
    train(model, loader, args, device, save_dir, n_windows_per_epoch=len(ds))


if __name__ == "__main__":
    main()
