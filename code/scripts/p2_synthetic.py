"""P2 — synthetic mechanism benchmark with known dynamics and controllability.

Ground truth: stable linear system x_{t+1} = A x_t + B a_t (+ small noise),
state dim 8, action dim 2, A has fast+slow diagonal modes, B full column rank.
Observation o_t = tanh(M x_t) with a fixed random invertible M (reversible), so
the models see an 8-dim invertible transform of the state only.

Action temporal conditions (matched marginal RMS, verified at data build):
  iid (rho=0), ar1 (rho=0.8 smooth), block5 (piecewise constant, 5-step blocks).

Models (reduced dims, same family as v4): STJEWM spike_gated, STJEWM trace_only,
GRU predictor, per-step MLP predictor, LeWM-style stride-5 block predictor.

Per (model, condition): train on windows, then evaluate with a 64-candidate
action bank from the same initial states:

  * CAF_25   cosine between model-predicted pairwise latent differences and the
             true pairwise end-state differences (probe ridge latent->state);
  * cf_err   probed MSE of predicted end states;
  * gramian_overlap  subspace overlap between the model's action-response
             covariance (top-2 dims) and the true W_H top-2 subspace.

    python -m code.scripts.p2_synthetic --out /data/lx/tmp/results/p2_synth
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/lx/snn")

DIM_X, DIM_A = 8, 2
HORIZON = 25
EP_LEN = 250
N_EP = 220
BATCH = 256
STEPS = 4000


def make_system(seed: int):
    g = torch.Generator().manual_seed(seed)
    eig = torch.tensor([0.30, 0.55, 0.75, 0.88, 0.93, 0.96, 0.98, 0.99])
    R = torch.linalg.qr(torch.randn(8, 8, generator=g))[0]
    A = R @ torch.diag(eig) @ R.T
    Q, _ = torch.linalg.qr(torch.randn(8, DIM_A, generator=g))
    B = Q.clone()                                     # (8, 2), orthonormal full column rank
    while torch.linalg.matrix_rank(B) < DIM_A:
        Q, _ = torch.linalg.qr(torch.randn(8, DIM_A, generator=g))
        B = Q.clone()
    M = torch.linalg.qr(torch.randn(8, 8, generator=g))[0] * 1.5
    W_H = torch.zeros(8, 8)
    Ak = torch.eye(8)
    for k in range(HORIZON):
        W_H += Ak @ B @ B.T @ Ak.T
        Ak = A @ Ak
    return A, B, M, eig, W_H


def action_sequences(cond: str, n: int, T: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if cond == "iid":
        a = torch.randn(n, T, DIM_A, generator=g)
    elif cond == "ar1":
        a = torch.empty(n, T, DIM_A)
        a[:, 0] = torch.randn(n, DIM_A, generator=g)
        for t in range(1, T):
            a[:, t] = 0.8 * a[:, t - 1] + math.sqrt(1 - 0.8 ** 2) * torch.randn(n, DIM_A, generator=g)
    elif cond == "block5":
        nb = math.ceil(T / 5)
        a = torch.randn(n, nb, DIM_A, generator=g).repeat_interleave(5, dim=1)[:, :T]
    else:
        raise ValueError(cond)
    a = a / a.pow(2).mean().sqrt()
    return (a.clamp(-2.0, 2.0) * 0.7).float()


def rollout_env(A, B, acts: torch.Tensor, noise: float, seed: int, x0: torch.Tensor | None = None):
    g = torch.Generator().manual_seed(seed)
    n, T, _ = acts.shape
    x = (x0.clone().float() if x0 is not None else torch.randn(n, 8, generator=g) * 0.5)
    x = x.expand(n, -1).contiguous().to(acts.device)
    xs = [x]
    for t in range(T):
        x = (A @ x.T).T + acts[:, t] @ B.T + noise * torch.randn(n, 8, generator=g)
        xs.append(x)
    return torch.stack(xs, 1)


def g_obs(x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x @ M.T)


# ---------------- models ----------------
class MLPPredictor(nn.Module):
    def __init__(self, d_obs=8, d_a=2, d_hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_obs + d_a, d_hid), nn.SiLU(),
                                 nn.Linear(d_hid, d_hid), nn.SiLU(), nn.Linear(d_hid, d_obs))
        self.ctx_len = 1

    def target(self, o):
        return o

    def context(self, o0):
        return o0

    def step(self, ctx, a):
        if a.ndim == 3:
            a = a[:, -1]
        return self.net(torch.cat([ctx[:, -1], a], -1))


class GRUPredictor(nn.Module):
    def __init__(self, d_obs=8, d_a=2, d_hid=128):
        super().__init__()
        self.gru = nn.GRU(d_obs + d_a, d_hid, batch_first=True)
        self.out = nn.Linear(d_hid, d_obs)
        self.ctx_len = 3

    def context(self, o0):
        return o0

    def step(self, ctx, a):
        h, _ = self.gru(torch.cat([ctx, a], -1))
        return self.out(h[:, -1])

    def target(self, o):
        return o


class SNNPredictor(nn.Module):
    def __init__(self, d_obs=8, d_a=2, d_hid=64, readout="spike_gated"):
        super().__init__()
        from code.stjewm import STJEWM
        self.core = STJEWM(d_hid=d_hid, embed_dim=d_hid, action_dim=d_a,
                           action_emb_dim=d_hid, state_dim=d_obs,
                           cell_n_layers=2, n_d=3, trace_beta=0.9,
                           freeze_encoder=False, image_size=84,
                           patch_size=14, readout_mode=readout)
        self.d_hid = d_hid
        self.ctx_len = 1
        self.core.encoder = nn.Linear(d_obs, 16)
        self.core.projector = nn.Sequential(nn.Linear(16, d_hid), nn.SiLU(),
                                            nn.Linear(d_hid, d_hid))

    def _encode(self, o: torch.Tensor) -> torch.Tensor:
        B, T = o.shape[0], o.shape[1]
        return self.core.projector(self.core.encoder(o.reshape(B * T, -1))).reshape(B, T, self.d_hid)

    def context(self, o0):
        return self._encode(o0)

    def target(self, o):
        return self._encode(o[:, None])

    def step(self, ctx, a):
        z = ctx
        act_emb = self.core.action_encoder(a)
        h_in = z + act_emb
        import sys as _s; print("SNN h_in", tuple(h_in.shape), file=_s.stderr, flush=True)
        if self.core.act_film is not None:
            g, b = self.core.act_film(act_emb).chunk(2, -1)
            h_in = h_in * (1 + g) + b
        out = self.core.stack(h_in)
        h = out["h"]
        trace = self.core.gated_trace(out["spike"], torch.cat([act_emb, h], -1))
        return self.core._readout(h, out["spike"], trace)


class LeWMPredictor(nn.Module):
    def __init__(self, d_obs=8, d_a=2, stride=5, hist=3, d_hid=128):
        super().__init__()
        from code.lewm_baseline import LeWMStateBaseline
        self.core = LeWMStateBaseline(state_dim=d_obs, action_dim=d_a, stride=stride,
                                      embed_dim=d_hid, depth=2, heads=4, mlp_dim=256,
                                      dropout=0.0, history=hist)
        self.stride, self.hist = stride, hist
        self.ctx_len = hist

    def context(self, o0):
        zeros_a = torch.zeros(o0.shape[0], o0.shape[1], self.core.raw_action_dim, device=o0.device)
        return self.core.forward(o0, zeros_a)["emb"]

    def step(self, ctx, a_block):
        if a_block.ndim == 3 and a_block.shape[-1] != self.core.action_dim:
            a_block = a_block.reshape(a_block.shape[0], self.ctx_len, self.core.action_dim)
        return self.core.predict(ctx, a_block)[:, -1]

    def target(self, o):
        o = o[:, None, :]                                   # (B, 1, D)
        zeros_a = torch.zeros(o.shape[0], o.shape[1], self.core.raw_action_dim, device=o.device)
        return self.core.forward(o, zeros_a)["emb"][:, -1]


def make_model(name: str):
    return {"snn_spike": lambda: SNNPredictor(readout="spike_gated"),
            "snn_trace": lambda: SNNPredictor(readout="trace_only"),
            "gru": GRUPredictor,
            "mlp": MLPPredictor,
            "lewm_block": LeWMPredictor}[name]()


CONDITIONS = ["iid", "ar1", "block5"]


def train_one(model, cond, A, B, M, steps=STEPS, device="cuda:0", seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    acts = action_sequences(cond, N_EP, EP_LEN, seed).numpy()
    xs = rollout_env(A, B, torch.from_numpy(acts), noise=1e-3, seed=seed).numpy()
    obs = g_obs(torch.from_numpy(xs), M).numpy()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n_ep, L = acts.shape[:2]
    model.to(device).train()
    blk = getattr(model, "stride", 1)
    win = model.ctx_len * blk if blk > 1 else model.ctx_len
    for it in range(steps):
        es = rng.integers(0, n_ep, size=32)
        ts = rng.integers(0, L - win - 1, size=32)
        o0 = torch.from_numpy(np.stack([obs[e, t: t + blk * model.ctx_len: blk]
                                        for e, t in zip(es, ts)])).float().to(device)
        a = torch.from_numpy(np.stack([acts[e, t: t + blk * model.ctx_len]
                                       for e, t in zip(es, ts)])).float().to(device)
        ctx = model.context(o0)
        pred = model.step(ctx, a)
        tgt = model.target(torch.from_numpy(np.stack([obs[e, t + blk * model.ctx_len]
                                                      for e, t in zip(es, ts)])).float().to(device))
        if pred.shape != tgt.shape:
            print("SHAPE MISMATCH pred", tuple(pred.shape), "tgt", tuple(tgt.shape), file=sys.stderr)
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def eval_one(model, cond, A, B, M, W_H, device="cuda:0", n_states=48, n_cand=64, probe_seed=0):
    rng = np.random.default_rng(100 + probe_seed)
    cand = action_sequences(cond, n_cand, HORIZON, 123).numpy()
    model.to(device).eval()
    caf, overlap, cf_err = [], [], []
    blk = getattr(model, "stride", 1)
    for s in range(n_states):
        x0 = torch.randn(8, generator=torch.Generator().manual_seed(5000 + s)) * 0.5
        acts = cand + x0.numpy()[:DIM_A] * 0.0          # identical candidate bank for all states
        xs = rollout_env(A, B, torch.from_numpy(acts).float(), noise=0.0, seed=s, x0=x0[None, :])
        true_end = xs[:, -1].numpy()                    # (n_cand, 8)
        o0 = g_obs(x0[None], M).float().to(device)[:, None]
        # shared initial context: the current state repeated H times (the repo's
        # closed_loop convention: history_states = [current state] * history_size),
        # then expanded per candidate
        hist = model.context(o0).repeat_interleave(model.ctx_len, dim=1).repeat_interleave(n_cand, dim=0)
        z_end = []
        step_raw = blk                                  # raw actions consumed per model step
        Hc = model.ctx_len
        for t in range(0, HORIZON, step_raw):
            a_w = torch.from_numpy(acts[:, t: t + step_raw * Hc]).float().to(device)
            if a_w.shape[1] < step_raw * Hc:
                a_w = torch.cat([a_w, torch.zeros(a_w.shape[0], step_raw * Hc - a_w.shape[1],
                                                  a_w.shape[2], device=device)], 1)
            a_in = a_w.reshape(a_w.shape[0], Hc, step_raw * DIM_A) if blk > 1 else a_w
            z = model.step(hist, a_in)                  # (n, H, D) per-position predictions
            if z.ndim == 2:                             # per-step heads (GRU/MLP) return (n, D)
                z = z[:, None, :]
            z_end.append(z[:, -1])
            if Hc > 1:
                hist = torch.cat([hist[:, 1:], z[:, -1:]], dim=1)
            else:
                hist = z[:, -1:, :]
        Zend = z_end[-1]                                # (n_cand, D) predicted end latents
        dZ = (Zend[:, None] - Zend[None, :]).reshape(-1, Zend.shape[-1])
        dx = torch.from_numpy((true_end[:, None] - true_end[None, :]).reshape(-1, 8)).float().to(device)
        idx = rng.choice(len(dx), size=min(1600, len(dx)), replace=False)
        Xtr, Xte = dZ[idx[: len(idx) // 2]], dZ[idx[len(idx) // 2:]]
        Ytr, Yte = dx[idx[: len(idx) // 2]], dx[idx[len(idx) // 2:]]
        Wp = torch.linalg.solve(Xtr.T @ Xtr + 1e-2 * torch.eye(Xtr.shape[1], device=device), Xtr.T @ Ytr)
        pred = Xte @ Wp
        num = (pred * Yte).sum(1)
        den = (pred.norm(dim=1) * Yte.norm(dim=1)).clamp_min(1e-9)
        caf.append((num / den).median().item())
        cf_err.append(F.mse_loss(pred, Yte).item())
        # action-response directions, probed into state space (dim-consistent with W_H)
        Wp = torch.linalg.solve(Xtr.T @ Xtr + 1e-2 * torch.eye(Xtr.shape[1], device=device), Xtr.T @ Ytr)
        pred_end = Zend @ Wp                                    # (n, 8) predicted end states
        Cz = (pred_end - pred_end.mean(0)).T @ (pred_end - pred_end.mean(0)) / (pred_end.shape[0] - 1)
        _, vec = torch.linalg.eigh(Cz)
        top = vec[:, -2:]
        _, vecW = torch.linalg.eigh(W_H.to(device))
        Wsub = vecW[:, -2:]
        overlap.append((top.T @ Wsub).abs().sum(0).clamp(max=1.0).mean().item())
    return dict(caf_median=float(np.median(caf)), gramian_overlap=float(np.mean(overlap)),
                cf_err_median=float(np.median(cf_err)), n_states=n_states, n_candidates=n_cand)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--out", default="/data/lx/tmp/results/p2_synth")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    A, B, M, _, W_H = make_system(7 + a.seed)
    results = []
    for cond in CONDITIONS:
        for name in ["snn_spike", "snn_trace", "gru", "mlp", "lewm_block"]:
            model = make_model(name)
            model = train_one(model, cond, A, B, M, steps=a.steps, device=a.device, seed=a.seed)
            res = eval_one(model, cond, A, B, M, W_H, device=a.device, probe_seed=a.seed)
            r = dict(model=name, condition=cond, **res)
            results.append(r)
            json.dump(r, open(out / f"{name}_{cond}.json", "w"), indent=1)
            print(f"[p2] {name:12s} {cond:7s} CAF={r['caf_median']:.3f} "
                  f"cf_err={r['cf_err_median']:.4g} gramian_overlap={r['gramian_overlap']:.3f}", flush=True)
    json.dump(results, open(out / "p2_summary.json", "w"), indent=1)
    print("\n".join(f"{r['model']:12s} {r['condition']:7s} CAF={r['caf_median']:.3f} "
                    f"cf_err={r['cf_err_median']:.4g} overlap={r['gramian_overlap']:.3f}"
                    for r in results))


if __name__ == "__main__":
    main()
