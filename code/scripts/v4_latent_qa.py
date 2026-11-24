"""Latent-dynamics quality control for every v4 checkpoint.

The 2026-11-24 audit found that all 13 models' one-step latent predictions were WORSE than copying
the previous latent (R^2 < 0 on PushT). This script makes that check routine: for a checkpoint and
each of its training environments it reports, on held-out windows of the training data,

    r2_1step        1 - SSE(model one-step prediction) / SSE(persistence)   (> 0 beats copying)
    rollout_rel_err ||rollout_T - z_T||^2 / ||z_0 - z_T||^2 over one planning horizon
                    (25 environment steps: 25 latent steps, or 5 action blocks for block models)

    python -m code.scripts.v4_latent_qa --root /data/lx/tmp/results/v4 --split generalist_16env
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")

from code.data import load_dataset  # noqa: E402
from code.scripts.event_align import build_model  # noqa: E402
from code.scripts.v4_run import E1, MODELS, REPO, run_dir  # noqa: E402

WORKER = r'''
import json, sys
sys.path.insert(0, "/home/lx/snn")
import numpy as np, torch
from code.data import load_dataset
from code.scripts.event_align import build_model

def spec(split, env_id):
    raw = json.loads(open(f"/home/lx/snn/configs/v4/{split}.json").read())
    return next(e for e in (raw["specs"] if isinstance(raw, dict) else raw) if e["env_id"] == env_id)

def main(ckpt_path, split, env_id, n, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {})
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    from code.checkpoint_io import infer_io_dims
    state_dim, action_dim = infer_io_dims(sd, args)
    model = build_model(args["model"], state_dim, action_dim, args, state_dict=sd).to(device).eval()
    e = spec(split, env_id)
    kwargs = {k: v for k, v in e.items() if k not in ("env_id", "max_windows", "history_size", "goal_offset")}
    kwargs.update(history_size=1, goal_offset=25, max_windows=None, env_id=env_id)
    base = load_dataset(**kwargs)                       # 27-row windows, native scaling
    block = int(getattr(model, "action_block", 1))
    ctx = int(getattr(model, "predict_context_len", 1))
    starts = base.legal_starts
    rng = np.random.default_rng(0)
    idx = rng.choice(len(starts), size=min(n, len(starts)), replace=False)
    t = np.asarray(starts)[idx]
    steps = block * (25 // block + 1)                   # frames at t, t+block, ...
    frames = t[:, None] + block * np.arange(25 // block + 1)[None, :]
    obs = torch.from_numpy(np.asarray(base.obs)[frames]).float().to(device)            # (N, F, D)
    raw_act = torch.from_numpy(np.asarray(base.actions)[frames[:, :-1, None] + np.arange(block)[None, None, :]]).float().to(device)  # (N, T, block, A)
    pad_obs, pad_act = (state_dim - obs.shape[-1], action_dim - raw_act.shape[-1])
    if pad_obs < 0 or pad_act < 0:
        raise SystemExit("checkpoint smaller than the environment")
    obs = torch.nn.functional.pad(obs, (0, pad_obs))
    acts = torch.nn.functional.pad(raw_act, (0, pad_act)).reshape(obs.shape[0], -1, block * action_dim)
    T = acts.shape[1]
    with torch.no_grad():
        z = model(obs, torch.zeros(obs.shape[0], obs.shape[1], action_dim * block, device=device))["emb"]  # (N, F, Dz)
        # one-step-ahead at every position with the model's context length
        errs, pers = [], []
        for j in range(T):
            lo = max(0, j + 1 - ctx)
            pred = model.predict(z[:, lo:j + 1], acts[:, lo:j + 1])[:, -1]
            errs.append(((pred - z[:, j + 1]) ** 2).sum(-1))
            pers.append(((z[:, j] - z[:, j + 1]) ** 2).sum(-1))
        r2 = 1 - torch.cat(errs).sum() / torch.cat(pers).sum()
        seq = [z[:, 0]]
        for j in range(T):
            k = min(ctx, len(seq))
            seq.append(model.predict(torch.stack(seq[j + 1 - k:j + 1], 1), acts[:, j + 1 - k:j + 1])[:, -1])
        rel = (((seq[-1] - z[:, T]) ** 2).sum(-1) / ((z[:, 0] - z[:, T]) ** 2).sum(-1).clamp_min(1e-12)).mean()
    print(json.dumps(dict(r2_1step=float(r2), rollout_rel_err=float(rel), n=int(len(idx)), latent_steps=T,
                          latent_norm=float(z.norm(dim=-1).mean()), action_block=block, context=ctx)))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/data/lx/tmp/results/v4")
    p.add_argument("--split", required=True)
    p.add_argument("--models", nargs="*", default=list(MODELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--envs", nargs="*", default=None, help="config env_ids (default: the split's E1 sources)")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    env_ids = a.envs or sorted({ENV_SOURCE_OF.get(e, e) for e in E1[a.split]})
    rows = []
    for model in a.models:
        ckpt = run_dir(a.root, a.split, model + a.tag, a.seed) / "final.pt"
        if not ckpt.exists():
            print(f"[skip] {ckpt} missing", flush=True)
            continue
        for env_id in env_ids:
            proc = subprocess.run([sys.executable, "-c", WORKER, str(ckpt), a.split, env_id, str(a.n), a.device],
                                  cwd=REPO, capture_output=True, text=True)
            line = next((ln for ln in proc.stdout.splitlines()[::-1] if ln.startswith("{")), None)
            if line is None:
                print(f"[fail] {model} {env_id}: {proc.stderr.strip().splitlines()[-1:]}", flush=True)
                continue
            row = dict(model=model + a.tag, split=a.split, seed=a.seed, env=env_id, **json.loads(line))
            rows.append(row)
            print(f"[qa] {model + a.tag:26s} {env_id:14s} R2_1step={row['r2_1step']:+.3f} "
                  f"rollout_rel_err={row['rollout_rel_err']:.3f} ({row['latent_steps']} latent steps)", flush=True)
    if a.out and rows:
        with open(a.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if not Path(a.out).exists() or Path(a.out).stat().st_size == 0:
                w.writeheader()
            w.writerows(rows)


# closed-loop env name -> config env_id whose training data is used
ENV_SOURCE_OF = {"cartpole": "cartpole_2d", "pendulum": "pendulum_2d", "humanoid_cmu": "humanoid_CMU",
                 "cheetah_qpos_masked": "cheetah", "delayed_t_maze": "delayed_t_maze"}


if __name__ == "__main__":
    main()
