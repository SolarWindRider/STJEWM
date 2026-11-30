"""P1 — action frequency-response diagnosis for frozen v4 checkpoints (no training).

For each (checkpoint, environment): from N real initial states of the eval data,
roll the model's own latent dynamics (open loop, planner convention: context grows
1,2,... capped at predict_context_len) under controlled action signals:

    DC, sinusoid at omega in {pi/8, pi/4, pi/2, pi}, alternating, IID white, AR(1) smooth.

All signals share the environment's training-action RMS and are randomized in
direction/phase. Measured per (model, seed, env, signal):

  * steady-state frequency gain |G(e^{i w})| and phase lag (first harmonic of the
    latent response / drive amplitude), per latent dim aggregated;
  * DC gain;
  * impulse response J[K][j] = ||dz_K|| / eps for a pulse at position j (finite
    difference), horizon retention ||J[K][0]|| for K in {5, 10, 25};
  * response covariance spectrum under IID drive (eigenvalues, effective rank,
    condition number) over horizons K in {5, 10, 25};
  * action-vs-state response ratio.

    python -m code.scripts.p1_freq_response --root /data/lx/tmp/results/v4 \
        --model stjewm_spike_only --seeds 0 1 2 --splits generalist_16env \
        --out /data/lx/tmp/results/p1_freq
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")

REPO = Path("/home/lx/snn")
OUT_DEFAULT = "/data/lx/tmp/results/p1_freq"
ENV_SOURCE = {"cartpole": "cartpole_2d", "pendulum": "pendulum_2d", "humanoid_cmu": "humanoid_CMU",
              "cheetah_qpos_masked": "cheetah", "delayed_t_maze": "delayed_t_maze"}
OMEGAS = {"sin_pi8": np.pi / 8, "sin_pi4": np.pi / 4, "sin_pi2": np.pi / 2, "sin_pi": np.pi}


def spec_path(env_id: str) -> tuple[str, str]:
    import json
    for cfg in sorted((REPO / "configs" / "v4").glob("*.json")):
        raw = json.loads(cfg.read_text())
        for e in (raw.get("specs", []) if isinstance(raw, dict) else raw):
            if e["env_id"] == env_id:
                return str(cfg), e["path"]
    raise KeyError(env_id)


def load_windows(env_id: str, n: int, device: str):
    """Initial observation windows (H frames) + per-env action RMS, from real eval data."""
    from code.data import load_dataset
    cfg_path, path = spec_path(env_id)
    raw = json.loads(Path(cfg_path).read_text())
    entries = raw.get("specs", []) if isinstance(raw, dict) else raw
    entry = next(e for e in entries if e["env_id"] == env_id)
    kwargs = {k: v for k, v in entry.items() if k not in ("env_id", "max_windows", "history_size", "goal_offset")}
    kwargs.update(history_size=1, goal_offset=25, max_windows=None, env_id=env_id)
    base = load_dataset(**kwargs)
    starts = np.asarray(base.legal_starts)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(starts), size=min(n, len(starts)), replace=False)
    frames = starts[idx][:, None] + np.arange(2)[None, :]        # current + next obs frame
    obs = np.asarray(base.obs)[frames.reshape(-1)].reshape(len(idx), 2, -1)
    acts = np.asarray(base.actions)
    A = acts.shape[-1] if acts.ndim == 2 else acts.reshape(acts.shape[0], -1).shape[-1]
    araw = acts.reshape(acts.shape[0], -1).astype(np.float64)
    rms = float(np.sqrt((araw[: len(araw) // 2] ** 2).mean()))
    return obs.astype(np.float32), rms, path


def make_signals(T: int, A: int, rms: float, n: int, seed: int, device: str) -> dict[str, torch.Tensor]:
    """Returns {class: (n, T, A)} signals, all RMS-matched to `rms` over time."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    dc = torch.randn(n, A, generator=g)
    dc = dc / dc.norm(dim=1, keepdim=True) * np.sqrt(A) * rms
    out["dc"] = dc[:, None, :].expand(n, T, A).float().to(device)
    for name, w in OMEGAS.items():
        t = torch.arange(T, dtype=torch.float64)
        s = torch.stack([torch.sin(w * t + p) for p in torch.rand(n, generator=g) * 2 * np.pi])
        dirs = torch.randn(n, A, generator=g)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        sig = torch.einsum("nt,na->nta", s, dirs)
        sig = sig / sig.pow(2).mean(dim=(1, 2), keepdim=True).sqrt() * rms
        out[name] = sig.float().to(device)
    alt = torch.sign(torch.cos(np.pi * torch.arange(T, dtype=torch.float64)))
    sig = torch.einsum("t,na->nta", alt, torch.randn(n, A, generator=g))
    out["alt"] = (sig / sig.pow(2).mean(dim=(1, 2), keepdim=True).sqrt() * rms).float().to(device)
    iid = torch.randn(n, T, A, generator=g)
    out["iid"] = (iid / iid.pow(2).mean().sqrt() * rms).float().to(device)
    ar = torch.empty(n, T, A)
    ar[:, 0] = torch.randn(n, A, generator=g)
    rho = 0.8
    innov = np.sqrt(1 - rho ** 2)
    for t in range(1, T):
        ar[:, t] = rho * ar[:, t - 1] + innov * torch.randn(n, A, generator=g)
    out["ar1"] = (ar / ar.pow(2).mean().sqrt() * rms).float().to(device)
    return out


def rollout(model, ctx0: torch.Tensor, act: torch.Tensor, ctx_len: int, block: int) -> torch.Tensor:
    """ctx0 (B, H, D) initial context; act (B, T, A_raw) -> predicted latents (B, T, D)."""
    hist = deque([ctx0[:, i] for i in range(ctx0.shape[1])], maxlen=ctx_len)
    outs = []
    for t in range(act.shape[1]):
        ctx = torch.stack(list(hist), 1)
        a_win = act[:, t: t + ctx_len]
        if a_win.shape[1] < ctx_len:
            pad = torch.zeros(ctx.shape[0], ctx_len - a_win.shape[1], a_win.shape[2], device=act.device)
            a_win = torch.cat([a_win, pad], 1)
        z = model.predict(ctx, a_win)[:, -1]
        outs.append(z)
        hist.append(z)
    return torch.stack(outs, 1)


def first_harmonic(z: torch.Tensor, omega: float, skip: int, amp: float) -> tuple[float, float]:
    """(|G|, phase) of the latent response at the drive frequency, aggregated over dims."""
    zz = z[:, skip:].double()
    t = torch.arange(zz.shape[1], dtype=torch.float64, device=zz.device)
    c = torch.cos(omega * t).view(1, -1, 1)
    s = torch.sin(omega * t).view(1, -1, 1)
    re = (zz * c).mean(dim=1) / amp                             # (B, D)
    im = (zz * s).mean(dim=1) / amp
    gain = torch.sqrt(re ** 2 + im ** 2)                        # (B, D)
    phase = torch.atan2(-im, re)                                # lag>0
    return float(gain.median()), float(phase.median())


def spectra(z: torch.Tensor) -> dict:
    zz = z.double() - z.double().mean(dim=0, keepdim=True)
    cov = (zz.transpose(0, 1) @ zz) / max(zz.shape[0] - 1, 1)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    tot = ev.sum().clamp_min(1e-12)
    pr = (ev.sum() ** 2 / (ev ** 2).sum()).item()
    return dict(eig_top=[float(v) for v in ev[:8]], effective_rank=pr,
                cond=float(ev[0] / ev[-1].clamp_min(1e-12)), total=float(ev.sum()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/data/lx/tmp/results/v4")
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--splits", nargs="*", default=["generalist_16env"])
    p.add_argument("--env", default="reacher")
    p.add_argument("--n-states", type=int, default=128)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=OUT_DEFAULT)
    a = p.parse_args()
    from code.checkpoint_io import load_trained_model, infer_io_dims

    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    from code.checkpoint_io import load_trained_model
    seed0_matches = sorted(Path(a.root).glob(f"*/{a.model}/seed_0/final.pt"))
    ck0 = torch.load(seed0_matches[0], map_location="cpu", weights_only=False)
    model0, _, _ = load_trained_model(ck0, device="cpu")
    state_dim = int(model0.state_dim)
    del model0
    obs, rms, _ = load_windows(a.env, a.n_states, a.device)
    import torch.nn.functional as Fnn
    obs = np.pad(obs, ((0, 0), (0, 0), (0, max(state_dim - obs.shape[-1], 0)))).astype(np.float32)
    print(f"env={a.env} init windows={obs.shape[0]} action rms={rms:.3f} state_dim={state_dim}", flush=True)
    for seed in a.seeds:
        matches = sorted(Path(a.root).glob(f"*/{a.model}/seed_{seed}/final.pt"))
        if not matches:
            print(f"[skip] {a.model} seed{seed}: no ckpt", flush=True)
            continue
        f = matches[0]
        from code.checkpoint_io import load_trained_model
        ck = torch.load(f, map_location="cpu", weights_only=False)
        model, ck_args, sd = load_trained_model(ck, device=a.device)
        state_dim, action_dim = infer_io_dims(sd, ck_args)
        ctx_len = int(getattr(model, "predict_context_len", 1) or 1)
        block = int(getattr(model, "action_block", 1))
        H = ctx_len
        with torch.no_grad():
            x0 = torch.from_numpy(obs[:, -1:, :]).to(a.device)      # current frame(s): use last obs
            if H > 1:
                x0 = torch.from_numpy(obs).to(a.device)             # (n, 2, D) available frames
                if x0.shape[1] < H:
                    x0 = x0.repeat(1, H, 1)[:, :H]
            ctx0 = model(x0, torch.zeros(x0.shape[0], x0.shape[1], action_dim * block, device=a.device))["emb"][:, -H:]
            A_eff = action_dim * block
            sigs = make_signals(a.horizon, A_eff, rms, obs.shape[0], seed, a.device)
            res = {}
            for name, sig in sigs.items():
                # block models (LeWM action_block=5) consume the whole A_eff block per
                # predict step; their frequency axis is in block steps (5 env steps each)
                z = rollout(model, ctx0, sig, H, block)
                if name in OMEGAS:
                    g, ph = first_harmonic(z, OMEGAS[name], skip=2 * int(round(2 * np.pi / OMEGAS[name])), amp=rms)
                    res[name] = dict(gain=g, phase_lag=ph)
                elif name == "dc":
                    res[name] = dict(dc_gain=float((z[:, -8:].mean(dim=1) - ctx0.mean(dim=1)).norm(dim=1).median().item() / max(rms, 1e-9)))
                else:
                    res[name] = dict(response_norm=float(z[:, -8:].pow(2).mean(dim=(1, 2)).sqrt().median().item()))
            # impulse response J[K][j] by finite difference on the first input frame's action
            J = {}
            for K in (5, 10, 25):
                row = []
                base_sig = sigs["iid"][:, :K, :]
                for j in range(K):
                    eps = torch.zeros_like(base_sig)
                    dirs = torch.randn(base_sig.shape[0], base_sig.shape[2], device=a.device)
                    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-9)
                    eps[:, j, :] = 0.5 * dirs * np.sqrt(base_sig.shape[2])
                    zp = rollout(model, ctx0, base_sig + eps, H, block)[:, -1]
                    zm = rollout(model, ctx0, base_sig - eps, H, block)[:, -1]
                    row.append(float(((zp - zm) / (2 * 0.5)).norm(dim=1).median().item()))
                J[K] = row
            res["impulse_response"] = J
            res["horizon_retention"] = {K: J[K][0] for K in (5, 10, 25)}
            for K in (5, 10, 25):
                z = rollout(model, ctx0, sigs["iid"][:, :K, :], H, block)[:, -1]
                res[f"spectrum_K{K}"] = spectra(z)
            # action-vs-state response ratio (IID drive, horizon 25)
            z_state = rollout(model, ctx0, torch.zeros_like(sigs["iid"][:, :25, :]), H, block)[:, -1]
            z_act = rollout(model, ctx0, sigs["iid"][:, :25, :], H, block)[:, -1]
            res["action_over_state_response"] = float(
                (z_act - ctx0.mean(dim=1)).norm(dim=1).median().item() /
                max((z_state - ctx0.mean(dim=1)).norm(dim=1).median().item(), 1e-9))
            payload = dict(model=a.model, seed=seed, env=a.env, ctx_len=H, action_block=block,
                           action_rms=rms, n_states=int(obs.shape[0]), horizon=a.horizon, **res)
            json.dump(payload, open(out / f"{a.env}_seed{seed}.json", "w"), indent=1)
            gain_line = " ".join(f"{k}={res[k]['gain']:.3f}" for k in OMEGAS)
            print(f"[p1] {a.model} seed{seed} {a.env}: gains {gain_line} | dc={res['dc']['dc_gain']:.3f} "
                  f"| retention(5/10/25)={res['horizon_retention'][5]:.2f}/{res['horizon_retention'][10]:.2f}/"
                  f"{res['horizon_retention'][25]:.2f} | act/state={res['action_over_state_response']:.2f} "
                  f"| eff_rank(K25 iid)={res['spectrum_K25']['effective_rank']:.1f}", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
