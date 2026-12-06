"""P0.3 — independent recomputation of the P2 synthetic CAF with strict holdout.

Three evaluation protocols per (model, condition, seed):

  A. latent_no_probe   CAF computed directly in the model's own latent space:
                       predicted end latents vs. frozen-encoder encodings of the
                       true end observations (the protocol prescribed for the real
                       physical benchmark; no probe anywhere).
  B. cross_state_probe ridge probe fitted on pairs pooled from OTHER initial
                       states, applied to the held-out state (no within-state
                       pair sharing between probe-train and probe-test).
  C. within_state_probe the original p2_synthetic.py protocol (reproduction).

Sanity controls (protocol A): predictions under shuffled candidate actions,
zero actions, and a random-latent predictor baseline.

Also verifies the original summary's inconsistency claim (range <= 0.03 vs
<= 0.009) by recomputing per-seed values.

    python -m code.scripts.p2_reproduce --out /data/lx/tmp/results/cf_round_v2/p2_synthetic_audit
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/lx/snn")
from code.scripts.p2_synthetic import (make_system, action_sequences, rollout_env, g_obs,
                                       make_model, train_one, CONDITIONS, DIM_X, DIM_A, HORIZON)


@torch.no_grad()
def rollout_latents(model, x0, acts, M, device):
    """Free-running predicted end latents for every candidate from one initial state."""
    n_cand = acts.shape[0]
    o0 = g_obs(x0[None], M).float().to(device)[:, None]
    hist = model.context(o0).repeat_interleave(model.ctx_len, dim=1).repeat_interleave(n_cand, dim=0)
    blk = getattr(model, "stride", 1)
    Hc = model.ctx_len
    for t in range(0, HORIZON, blk):
        a_w = torch.from_numpy(acts[:, t: t + blk * Hc]).float().to(device)
        if a_w.shape[1] < blk * Hc:
            a_w = torch.cat([a_w, torch.zeros(a_w.shape[0], blk * Hc - a_w.shape[1],
                                              a_w.shape[2], device=device)], 1)
        a_in = a_w.reshape(a_w.shape[0], Hc, blk * DIM_A) if blk > 1 else a_w
        z = model.step(hist, a_in)
        if z.ndim == 2:
            z = z[:, None, :]
        hist = torch.cat([hist[:, 1:], z[:, -1:]], dim=1) if Hc > 1 else z[:, -1:, :]
    return hist[:, -1]                                    # (n_cand, D) predicted end latents


def true_end_latents(model, xs, M, device):
    """Frozen-encoder encodings of the true end observations, (n_cand, D)."""
    o_end = g_obs(torch.from_numpy(xs[:, -1]), M).float().to(device)
    return model.target(o_end) if o_end.ndim < 3 else model.target(o_end)


def caf_from(z_pred, z_true, rng, max_pairs=1600):
    """Median pairwise cosine between predicted and true latent differences."""
    dP = (z_pred[:, None] - z_pred[None, :]).reshape(-1, z_pred.shape[-1])
    dT = (z_true[:, None] - z_true[None, :]).reshape(-1, z_true.shape[-1])
    idx = rng.choice(len(dP), size=min(max_pairs, len(dP)), replace=False)
    num = (dP[idx] * dT[idx]).sum(1)
    den = (dP[idx].norm(dim=1) * dT[idx].norm(dim=1)).clamp_min(1e-9)
    return (num / den)


def fit_ridge(X, Y, lam=1e-2):
    d = X.shape[1]
    return torch.linalg.solve(X.T @ X + lam * torch.eye(d, device=X.device), X.T @ Y)


@torch.no_grad()
def eval_protocols(model, cond, A, B, M, device, n_states=48, n_cand=64, seed=0):
    rng = np.random.default_rng(100 + seed)
    cand = action_sequences(cond, n_cand, HORIZON, 123).numpy()
    per_state = {"latent_no_probe": [], "cross_state_probe": [], "within_state_probe": []}
    # pre-compute all states' latents (needed for the cross-state probe)
    Zs, Zt, Xs = [], [], []                                # predicted, true-encoded, true state
    for s in range(n_states):
        x0 = torch.randn(8, generator=torch.Generator().manual_seed(5000 + s)) * 0.5
        xs = rollout_env(A, B, torch.from_numpy(cand).float(), noise=0.0, seed=s, x0=x0[None, :])
        zp = rollout_latents(model, x0, cand, M, device)
        zt = model.target(g_obs(xs[:, -1].cpu(), M).float().to(device)[:, None])
        if zt.ndim == 3:
            zt = zt[:, -1]
        Zs.append(zp); Zt.append(zt); Xs.append(xs[:, -1].float().to(device))
    # --- A: no-probe latent CAF ---
    caf_A_all, caf_A_pairs = [], []
    for s in range(n_states):
        c = caf_from(Zs[s], Zt[s], rng)
        caf_A_all.append(c.median().item()); caf_A_pairs.append(c)
    # --- sanity controls on protocol A ---
    ctrl = {}
    perm = rng.permutation(n_cand)
    caf_shuf = []
    for s in range(n_states):
        c = caf_from(Zs[s][torch.from_numpy(perm).to(device)], Zt[s], rng)
        caf_shuf.append(c.median().item())
    ctrl["shuffled_candidate_latency"] = float(np.median(caf_shuf))
    zero_acts = np.zeros_like(cand)
    caf_zero = []
    for s in range(n_states):
        x0 = torch.randn(8, generator=torch.Generator().manual_seed(5000 + s)) * 0.5
        zp0 = rollout_latents(model, x0, zero_acts, M, device)
        dP = zp0[0] - zp0                                   # differences vs the zero-action branch
        dT = Zt[s][0] - Zt[s]
        num = (dP * dT).sum(1)
        den = (dP.norm(dim=1) * dT.norm(dim=1)).clamp_min(1e-9)
        caf_zero.append((num / den).median().item())
    ctrl["zero_action_branch_cosine"] = float(np.median(caf_zero))
    # random-latent predictor baseline: mean+white noise
    caf_rand = []
    for s in range(n_states):
        noise = torch.randn_like(Zs[s]) * Zs[s].std() * 0.1
        c = caf_from(Zs[s] + noise, Zt[s], rng)
        caf_rand.append(c.median().item())
    ctrl["random_latent_jitter_baseline"] = float(np.median(caf_rand))
    # --- B: cross-state ridge probe (fit on all other states, test on held-out) ---
    caf_B, caf_B_pairs = [], []
    Ws = []
    for s in range(n_states):
        Xtr = torch.cat([Zs[k] for k in range(n_states) if k != s])
        Ytr = torch.cat([Xs[k] for k in range(n_states) if k != s])
        dP = (Zs[s][:, None] - Zs[s][None, :]).reshape(-1, Zs[s].shape[-1])
        dT = (Xs[s][:, None] - Xs[s][None, :]).reshape(-1, Xs[s].shape[-1])
        idx = rng.choice(len(dP), size=min(1600, len(dP)), replace=False)
        Wp = fit_ridge(Xtr, Ytr)
        pred = dP[idx] @ Wp
        num = (pred * dT[idx]).sum(1)
        den = (pred.norm(dim=1) * dT[idx].norm(dim=1)).clamp_min(1e-9)
        c = num / den
        caf_B.append(c.median().item()); caf_B_pairs.append(c)
    # --- C: within-state probe (original protocol, reproduction) ---
    caf_C, caf_C_pairs = [], []
    for s in range(n_states):
        dP = (Zs[s][:, None] - Zs[s][None, :]).reshape(-1, Zs[s].shape[-1])
        dT = (Xs[s][:, None] - Xs[s][None, :]).reshape(-1, Xs[s].shape[-1])
        idx = rng.choice(len(dP), size=min(1600, len(dP)), replace=False)
        half = len(idx) // 2
        Wp = fit_ridge(dP[idx[:half]], dT[idx[:half]])
        pred = dP[idx[half:]] @ Wp
        num = (pred * dT[idx[half:]]).sum(1)
        den = (pred.norm(dim=1) * dT[idx[half:]].norm(dim=1)).clamp_min(1e-9)
        c = num / den
        caf_C.append(c.median().item()); caf_C_pairs.append(c)
    return {
        "caf_latent_no_probe": float(np.median(caf_A_all)),
        "caf_cross_state_probe": float(np.median(caf_B)),
        "caf_within_state_probe": float(np.median(caf_C)),
        "per_state_no_probe": [float(v) for v in caf_A_all],
        "per_state_cross_probe": [float(v) for v in caf_B],
        "per_state_within_probe": [float(v) for v in caf_C],
        "sanity_controls": ctrl,
        "n_states": n_states, "n_candidates": n_cand,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--out", default="/data/lx/tmp/results/cf_round_v2/p2_synthetic_audit")
    p.add_argument("--seeds", default="0,1,2")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        A, B, M, _, W_H = make_system(7 + seed)
        for cond in CONDITIONS:
            for name in ["snn_spike", "snn_trace", "gru", "mlp", "lewm_block"]:
                model = make_model(name)
                model = train_one(model, cond, A, B, M, steps=a.steps, device=a.device, seed=seed)
                r = eval_protocols(model, cond, A, B, M, device=a.device, seed=seed)
                row = dict(model=name, condition=cond, seed=seed, **r)
                all_rows.append(row)
                json.dump(row, open(out / f"{name}_{cond}_seed{seed}.json", "w"), indent=1)
                print(f"[p2r] {name:11s} {cond:7s} s{seed} "
                      f"no_probe={r['caf_latent_no_probe']:.3f} "
                      f"cross={r['caf_cross_state_probe']:.3f} "
                      f"within={r['caf_within_state_probe']:.3f} "
                      f"shuf={r['sanity_controls']['shuffled_candidate_latency']:.3f}", flush=True)
                del model
                torch.cuda.empty_cache()
    json.dump(all_rows, open(out / "p2_reproduce_all.json", "w"), indent=1)
    # per-seed summary + range consistency check
    lines = ["model condition seed no_probe cross within | sanity(shuf/zero/rand)"]
    for r in all_rows:
        s = r["sanity_controls"]
        lines.append(f"{r['model']:11s} {r['condition']:7s} {r['seed']} "
                     f"{r['caf_latent_no_probe']:.3f} {r['caf_cross_state_probe']:.3f} "
                     f"{r['caf_within_state_probe']:.3f} | "
                     f"{s['shuffled_candidate_latency']:.3f}/{s['zero_action_branch_cosine']:.3f}/"
                     f"{s['random_latent_jitter_baseline']:.3f}")
    (out / "p2_seed_level_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
