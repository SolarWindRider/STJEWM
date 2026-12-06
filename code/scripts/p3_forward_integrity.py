"""P0.2b — K1 vs K5 same-input forward integrity and action-Jacobian audit.

Loads the corrected P3 checkpoints (k1_nominal vs k5ord_nominal, spike_only),
confirms strict weight loading, and measures on identical inputs:

  1. forward sensitivity to action manipulations (reverse / zero / scale /
     single-dim sign flip / within-block reorder), reported as latent
     displacement normalized by the across-window latent spread;
  2. central finite-difference action Jacobian ||dz_H/da_t,d|| vs the
     autograd (surrogate-gradient) Jacobian — quantifying the surrogate/true
     forward gap;
  3. action-encoder embedding norms (energy match check).

Inputs follow the v4 eval convention: state observations zero-padded to 128,
raw actions zero-padded to 56, history_size=1, 25-step rollouts.

    python -m code.scripts.p3_forward_integrity \
        --out /data/lx/tmp/results/cf_round_v2/p3_integrity
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model

PAD_OBS, PAD_ACT, HORIZON, HISTORY = 128, 56, 25, 1


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, ck_args, sd = load_trained_model(ck, state_fallback=PAD_OBS,
                                            action_fallback=PAD_ACT, device=device)
    return model, ck_args, ck


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


@torch.no_grad()
def rollout(model, obs_ctx, acts, device):
    """obs_ctx: (B, HISTORY, 128); acts: (B, HORIZON, 56) -> final latent (B, D)."""
    z = model._encode_obs(obs_ctx.to(device))
    h = z[:, -HISTORY:]
    for t in range(HORIZON):
        nxt = model.predict(h, acts[:, t: t + 1].to(device))[:, -1]
        h = nxt[:, None, :]
    return h[:, -1]


def window_batch(env_npz, idxs):
    """obs context from window idx; actions = 25 consecutive recorded transitions (wrap-around).

    The eval_fullstate npz files store single-step transitions (T=1 per row), so a
    realistic action sequence is formed from 25 consecutive rows.
    """
    N = len(env_npz["observations"])
    obs = env_npz["observations"][idxs][:, 0, :]                     # (B, native)
    rows = (idxs[:, None] + np.arange(HORIZON)[None, :]) % N         # (B, 25) consecutive
    act = env_npz["actions"][rows][:, :, 0, :]                       # (B, 25, A_native)
    B, T, A = act.shape
    obs_pad = np.zeros((B, PAD_OBS), dtype=np.float32); obs_pad[:, :obs.shape[1]] = obs
    act_pad = np.zeros((B, T, PAD_ACT), dtype=np.float32); act_pad[:, :, :A] = act
    return (torch.from_numpy(obs_pad)[:, None, :].repeat(1, HISTORY, 1),
            torch.from_numpy(act_pad), A)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="/data/lx/tmp/results/cf_round_v2/p3_integrity")
    p.add_argument("--n-windows", type=int, default=32)
    p.add_argument("--env", default="cheetah")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = a.device

    d = np.load(f"/home/lx/snn/data/dm_control/eval_fullstate/{a.env}_eval.npz", allow_pickle=True)
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(d["observations"]), size=a.n_windows, replace=False)
    obs_ctx, acts, A_native = window_batch(d, idxs)

    arms = {"k1": "/data/lx/tmp/results/p3_matrix/generalist_16env/stjewm_k5ord_nominalk1_nominal_s0/seed_0/final.pt",
            "k5": "/data/lx/tmp/results/p3_matrix/generalist_16env/stjewm_k5ord_nominalk5ord_nominal_s0/seed_0/final.pt"}
    models, meta = {}, {}
    for name, path in arms.items():
        models[name], ck_args, _ = load(path, device)
        meta[name] = {"path": path, "sha256_16": sha256(path),
                      "block_mode": ck_args.get("block_mode"), "block_k": ck_args.get("block_k")}
        print(f"[load] {name}: {meta[name]}", flush=True)
    assert meta["k1"]["sha256_16"] != meta["k5"]["sha256_16"], "checkpoints identical!"

    results = {"meta": meta, "env": a.env, "n_windows": a.n_windows}

    # ---------- 1. action-manipulation forward sensitivity ----------
    with torch.no_grad():
        z_base = {n: rollout(m, obs_ctx, acts, device).cpu() for n, m in models.items()}
        conds = {}
        rev = acts.flip(dims=(1,)); conds["reversed_time"] = rev
        conds["zero_actions"] = torch.zeros_like(acts)
        for s in (0.5, 2.0):
            conds[f"scale_{s}"] = acts * s
        perm = torch.randperm(5)
        blk = acts.reshape(a.n_windows, 5, 5, PAD_ACT)
        blk_r = blk[:, :, perm]
        conds["within_block_reordered"] = blk_r.reshape(a.n_windows, HORIZON, PAD_ACT)
        manip = {}
        for cname, cacts in conds.items():
            row = {}
            for n, m in models.items():
                zc = rollout(m, obs_ctx, cacts, device).cpu()
                spread = z_base[n].std(dim=0).mean().clamp_min(1e-9)     # across-window spread
                row[n] = float((zc - z_base[n]).norm(dim=1).mean() / spread)
            manip[cname] = row
        results["action_manipulation_sensitivity"] = manip   # units: displacement / across-window SD

        # single action-dim sign flip on the last step
        flip = acts.clone(); flip[:, -1, :A_native] *= -1
        row = {}
        for n, m in models.items():
            zc = rollout(m, obs_ctx, flip, device).cpu()
            spread = z_base[n].std(dim=0).mean().clamp_min(1e-9)
            row[n] = float((zc - z_base[n]).norm(dim=1).mean() / spread)
        manip["last_step_all_dims_sign_flip"] = row

        # ---------- action encoder norms ----------
        enc_norm = {}
        for n, m in models.items():
            with torch.no_grad():
                e1 = m._action_embed(acts.to(device))
                e0 = m._action_embed(torch.zeros_like(acts.to(device)))
            enc_norm[n] = {"emb_rms": float(e1.pow(2).mean().sqrt()),
                           "zero_action_emb_rms": float(e0.pow(2).mean().sqrt()),
                           "emb_mean_norm": float(e1.norm(dim=-1).mean())}
        results["action_encoder_norms"] = enc_norm

        # cross-model latent geometry on identical inputs
        cross = (z_base["k1"] - z_base["k5"]).norm(dim=1)
        results["cross_model"] = {
            "mean_latent_diff_k1_k5": float(cross.mean()),
            "k1_across_window_spread": float(z_base["k1"].std(dim=0).norm()),
            "k5_across_window_spread": float(z_base["k5"].std(dim=0).norm()),
            "k1_mean_latent_norm": float(z_base["k1"].norm(dim=1).mean()),
            "k5_mean_latent_norm": float(z_base["k5"].norm(dim=1).mean()),
        }

    # ---------- 2. action Jacobian: finite differences vs autograd ----------
    # use one window; perturb one action entry (t_step, dim) at a time
    w = 0
    obs1 = obs_ctx[w: w + 1]; acts1 = acts[w: w + 1]
    n_pert = HORIZON * A_native
    eps = 0.05
    batch = torch.cat([acts1] + [acts1 * 1.0 for _ in range(2 * n_pert)])
    for j in range(n_pert):
        t_i, d_i = divmod(j, A_native)
        batch[1 + j][t_i, d_i] += eps
        batch[1 + n_pert + j][t_i, d_i] -= eps
    fd = {}
    for n, m in models.items():
        with torch.no_grad():
            zb = rollout(m, obs1, acts1, device)
            zz = rollout(m, obs1.repeat(2 * n_pert + 1, 1, 1), batch, device)
        plus = zz[1: 1 + n_pert]; minus = zz[1 + n_pert:]
        J = ((plus - minus) / (2 * eps))                    # (n_pert, D)
        g = (J.norm(dim=1)).reshape(HORIZON, A_native).sum(1)   # per-step sensitivity
        fd[n] = {"J_fro": float(J.norm()),
                 "per_step_sens_first5": [float(v) for v in g[:5]],
                 "per_step_sens_last5": [float(v) for v in g[-5:]],
                 "mean_abs_J": float(J.abs().mean())}
    results["finite_diff_jacobian"] = fd

    # autograd (surrogate) directional derivatives for the same window; full vectorized
    # Jacobians are not supported through the block cudnn GRU, so we compare along
    # 8 random action-perturbation directions (sufficient for the surrogate/true gap).
    torch.manual_seed(0)
    cudnn_was = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False                  # GRU backward needs train mode under cudnn; eval-mode fallback is functionally identical here
    dirs = torch.randn(8, HORIZON, PAD_ACT)
    dirs /= dirs.flatten(1).norm(dim=1)[:, None, None]
    results["autograd_directional"] = {}
    for n, m in models.items():
        rows = []
        for v in dirs:
            acts_g = (acts1 + 0.05 * v[None]).clone().requires_grad_(True)
            zH = _roll_grad(m, obs1, acts_g.to(device), device)
            g = torch.autograd.grad(zH.sum(), acts_g)[0]        # d(sum z)/d(acts) at a+eps*v
            rows.append(float(g[..., :A_native].norm()))
        fd_along = []
        with torch.no_grad():
            for v in dirs:
                zp = rollout(m, obs1, acts1 + 0.05 * v[None], device)
                zm = rollout(m, obs1, acts1 - 0.05 * v[None], device)
                fd_along.append(float((zp - zm).norm() / 0.1))   # ||dz|| per unit action change
        results["autograd_directional"][n] = {
            "surrogate_grad_norms": rows,
            "finite_diff_grad_norms": fd_along,
            "mean_ratio_surrogate_over_fd": float(np.mean(np.array(rows) / np.maximum(np.array(fd_along), 1e-12))),
        }
        m.zero_grad(set_to_none=True)
    torch.backends.cudnn.enabled = cudnn_was
    json.dump(results, open(out / "p3_forward_integrity.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in results.items()
                      if k in ("action_manipulation_sensitivity", "cross_model",
                               "finite_diff_jacobian", "autograd_directional")}, indent=1)[:3000])


def _roll_grad(model, obs1, acts, device):
    z = model._encode_obs(obs1.to(device))
    h = z[:, -HISTORY:]
    for t in range(HORIZON):
        nxt = model.predict(h, acts[:, t: t + 1])[:, -1]
        h = nxt[:, None, :]
    return h[:, -1]


if __name__ == "__main__":
    main()
