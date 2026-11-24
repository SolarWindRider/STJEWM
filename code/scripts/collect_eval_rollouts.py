"""Collect evaluation rollouts that record the FULL simulator state.

Why: the benchmark's goals are states a real trajectory reached 25 steps after the init state.
Restoring the init state with zeroed velocities (the old qpos-only datasets) leaves most
locomotion goals unreachable -- replaying the recorded actions from a standstill lands within the
goal tolerance for only 17% (walker), 21% (hopper), 11% (quadruped) and 0.5% (humanoid) of windows.

What it writes, per environment, in the project's npz layout plus simulator-state keys:
    observations (N, 1, nq_obs), next_observations, actions (N, 1, A), dones (N, 1),
    qvel (N, 1, nv), qacc_warmstart (N, 1, nv)

The rollouts must be in-distribution for models trained on the 2026-06-25 random-rollout datasets,
so this script reproduces how THOSE were generated (established from the data themselves):
  * reset: limited joints ~ Uniform(FULL joint range) -- `DMCStateEnv.reset` has used half the
    range since 2026-06-28, i.e. after the training data were collected;
  * DMC: 200-step episodes (100 for finger / ball_in_cup), first recorded row = state after the
    first step (the old files' first row is post-step);
  * Reacher: 50-step episodes with a fresh target (target changes at rows 49, 99, ... in the file).
Observations stay qpos-only: velocities are used only to restore the initial state. The
``qacc_warmstart`` key makes the restore bit-exact for contact-rich models.

Usage:
    python -m code.scripts.collect_eval_rollouts --out-dir data/dm_control/eval_fullstate --steps 60000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/lx/snn")

import mujoco
import numpy as np

from code.core.envs.dmc_env import DMCStateEnv
from code.core.envs.reacher_env import ReacherEnv
from code.data.loaders import SIM_STATE_KEYS

# env_id used by the split configs -> env class kind
DMC_IDS = {
    "cartpole_2d": "cartpole", "pendulum_2d": "pendulum", "finger": "finger", "ball_in_cup": "ball_in_cup",
    "cheetah": "cheetah", "walker": "walker", "hopper": "hopper", "quadruped": "quadruped",
    "humanoid": "humanoid", "humanoid_CMU": "humanoid_cmu", "dog": "dog", "fish": "fish", "stacker": "stacker",
}


def reset_full_range(env: DMCStateEnv, seed: int) -> None:
    """Reset as the training rollouts were: limited joints over their FULL range, zero velocity."""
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


def _snapshot(env):
    return (env.get_state(), env._data.qvel.copy(), env._data.qacc_warmstart.copy(), env._data.act.copy())


def _pack(rows, episode_len, first_row_offset):
    n = len(rows)
    dones = np.zeros((n, 1), np.int32)
    per_episode = episode_len - first_row_offset
    dones[per_episode - 1::per_episode] = 1
    return dict(
        observations=np.stack([r[0] for r in rows])[:, None, :].astype(np.float32),
        next_observations=np.stack([r[1] for r in rows])[:, None, :].astype(np.float32),
        actions=np.stack([r[3] for r in rows])[:, None, :].astype(np.float32),
        qvel=np.stack([r[2] for r in rows])[:, None, :].astype(np.float32),
        qacc_warmstart=np.stack([r[4] for r in rows])[:, None, :].astype(np.float32),
        act=np.stack([r[5] for r in rows])[:, None, :].astype(np.float32),
        dones=dones, rewards=np.zeros((n, 1), np.float32),
    )


def collect_dmc(kind: str, steps: int, seed: int):
    env = DMCStateEnv(kind)
    na, length = env.spec.action_dim, env.spec.max_episode_steps
    rng, rows, episode = np.random.default_rng(seed), [], 0
    while len(rows) < steps:
        reset_full_range(env, seed + 17 * episode + 1)
        for t in range(length):
            if len(rows) >= steps:
                break
            if t == 0:                       # the old files' first row is the state AFTER the first step
                env.step(rng.uniform(-1.0, 1.0, size=na).astype(np.float32))
                continue
            snap = _snapshot(env)
            action = rng.uniform(-1.0, 1.0, size=na).astype(np.float32)
            env.step(action)
            rows.append((snap[0], env.get_state(), snap[1], action, snap[2], snap[3]))
        episode += 1
    return _pack(rows, length, first_row_offset=1), env


def collect_reacher(steps: int, seed: int):
    """50-step episodes with a fresh random target, exactly like the training rollouts."""
    env, rng, rows, episode = ReacherEnv(), np.random.default_rng(seed + 1), [], 0
    while len(rows) < steps:
        env.reset(seed=seed + 17 * episode + 1)
        for _ in range(env.spec.max_episode_steps):
            if len(rows) >= steps:
                break
            snap = _snapshot(env)
            action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            env.step(action)
            rows.append((snap[0], env.get_state(), snap[1], action, snap[2], snap[3]))
        episode += 1
    return _pack(rows, env.spec.max_episode_steps, first_row_offset=0), env


def check(env, data, old_npz: Path | None, episode_len: int, first_row_offset: int = 0,
          n_check: int = 256) -> dict:
    """(1) qpos distribution matches the training rollouts; (2) restoring the recorded simulator
    state makes the recorded action replay reproduce the recorded next state."""
    from code.eval.closed_loop import _set_env_state

    obs = data["observations"][:, 0, :]
    idx = np.random.default_rng(0).choice(len(obs) - 1, size=n_check, replace=False)
    env.reset(seed=0)
    replay = []
    for i in idx:
        _set_env_state(env, obs[i], sim_state={k: data[k][i, 0] for k in SIM_STATE_KEYS if k in data})
        env.step(data["actions"][i, 0])
        replay.append(float(np.abs(env.get_state() - data["next_observations"][i, 0]).max()))
    out = dict(replay_max_abs_err=float(np.max(replay)), n_checked=len(idx))
    if old_npz is not None and old_npz.exists():
        old = np.load(old_npz)["observations"][:, 0, :]
        old_starts, new_starts = old[::episode_len], obs[::episode_len - first_row_offset]
        moving = old_starts.std(0) > 0.02                      # near-constant dims make ratios meaningless
        rel = np.abs(old_starts.std(0) - new_starts.std(0)) / (old_starts.std(0) + 1e-12)
        out["episode_start_std_max_rel_diff_moving_dims"] = float(rel[moving].max()) if moving.any() else 0.0
        out["episode_start_mean_max_abs_diff_moving_dims"] = (
            float(np.abs(old_starts.mean(0) - new_starts.mean(0))[moving].max()) if moving.any() else 0.0)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/dm_control/eval_fullstate")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--seed", type=int, default=2_024_112_4)
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    jobs = [(env_id, kind) for env_id, kind in DMC_IDS.items()] + [("reacher", "reacher")]
    for env_id, kind in jobs:
        if kind == "reacher":
            data, env, old = collect_reacher(args.steps, args.seed), ReacherEnv(), "data/dm_control/reacher_mujoco_rollouts_5x.npz"
            env, episode_len = data[1], env.spec.max_episode_steps
            data = data[0]
        else:
            data, env = collect_dmc(kind, args.steps, args.seed + 1000 * list(DMC_IDS).index(env_id))
            old, episode_len = f"data/dm_control/3d_rollouts_250k/{kind}_250k.npz", env.spec.max_episode_steps
            if env_id in ("cartpole_2d", "pendulum_2d"):
                old = f"data/dm_control/{kind}_250k.npz"
        path = (out_dir / f"{env_id}_eval.npz").resolve()
        np.savez(path, **data)
        info = check(env, data, Path(old), episode_len, 0 if kind == "reacher" else 1)
        manifest[env_id] = dict(env_kind="reacher_4d" if kind == "reacher" else "dmc", path=str(path),
                                sim_kind=kind, steps=int(len(data["observations"])), obs_dim=int(data["observations"].shape[-1]),
                                qvel_dim=int(data["qvel"].shape[-1]), action_dim=int(data["actions"].shape[-1]),
                                episode_len=episode_len, seed=args.seed, **info)
        print(f"{env_id:14s} steps={len(data['observations']):6d} | "
              f"{json.dumps({k: float(f'{v:.3g}') for k, v in info.items() if k != 'n_checked'})}", flush=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out_dir/'manifest.json'}")


if __name__ == "__main__":
    main()
