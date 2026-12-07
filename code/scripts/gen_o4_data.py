"""Generate qpos+qvel training rollouts for the O4 (privileged full-state) arm.

Reproduces the original training-rollout protocol (full joint-range resets, first
row post-step, 200-step episodes / 50 for reacher) but records observations as
qpos+qvel concatenation and additionally stores qvel for simulator restore.

    python -m code.scripts.gen_o4_data --env reacher --steps 62500
    python -m code.scripts.gen_o4_data --env cheetah --steps 250000
    python -m code.scripts.gen_o4_data --env hopper  --steps 250000
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/lx/snn")
import mujoco
from code.core.envs.dmc_env import DMCStateEnv
from code.core.envs.reacher_env import ReacherEnv

DMC_IDS = {"cheetah": "cheetah", "hopper": "hopper"}


def reset_full_range(env: DMCStateEnv, seed: int) -> None:
    mujoco.mj_resetData(env._model, env._data)
    rng = np.random.default_rng(seed)
    for j in range(env._model.njnt):
        if env._model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        r = env._model.jnt_range[j]
        if r[0] < r[1]:
            env._data.qpos[env._model.jnt_qposadr[j]] = rng.uniform(r[0], r[1])
    env._data.qvel[:] = 0.0
    mujoco.mj_forward(env._model, env._data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out-dir", default="/home/lx/snn/data/dm_control/o4")
    p.add_argument("--seed", type=int, default=20261207)
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    is_reacher = a.env == "reacher"
    if is_reacher:
        env = ReacherEnv()
    else:
        env = DMCStateEnv(DMC_IDS[a.env])
    obs_dim = env.spec.obs_dim
    act_dim = env.spec.action_dim
    nv = env._data.qvel.shape[0]
    ep_len = 50 if is_reacher else 200
    n_eps = a.steps // ep_len
    O, A, Q, D = [], [], [], []
    zero = np.zeros(act_dim, np.float32)
    for ep in range(n_eps):
        seed = a.seed * 100003 + ep
        if is_reacher:
            env.reset(seed=seed)
        else:
            reset_full_range(env, seed)
        # first recorded row = post-step (matching the original files)
        env.step(zero)
        argen = np.random.default_rng(seed ^ (ep << 10))
        for t in range(ep_len):
            qs = np.asarray(env.get_state(), np.float32).reshape(-1)[:obs_dim]
            qv = env._data.qvel.astype(np.float32).copy()
            a_ = argen.uniform(-1, 1, act_dim).astype(np.float32)
            O.append(np.concatenate([qs, qv])); A.append(a_); Q.append(qv)
            env.step(a_)
            D.append(0)
    out_file = out / f"{a.env}_250k_qvel.npz"
    np.savez_compressed(out_file,
                        observations=np.asarray(O, np.float32)[:, None, :],
                        actions=np.asarray(A, np.float32)[:, None, :],
                        qvel=np.asarray(Q, np.float32)[:, None, :],
                        dones=np.asarray(D, np.int64)[:, None])
    meta = dict(env=a.env, steps=a.steps, obs_dim=int(obs_dim), qvel_dim=int(nv),
                o4_obs_dim=int(obs_dim + nv), episodes=n_eps, ep_len=ep_len, seed=a.seed)
    json.dump(meta, open(out.with_suffix(".meta.json"), "w"), indent=1)
    print(f"[o4] {a.env}: {out_file} obs_dim={obs_dim}+{nv}={obs_dim+nv}, episodes={n_eps}")


if __name__ == "__main__":
    main()
