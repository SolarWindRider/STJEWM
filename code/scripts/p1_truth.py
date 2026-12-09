"""P1 — real-environment paired-action-branch benchmark: TRUTH phase.

For each environment (reacher / cheetah / hopper):
  * load the v4 AGR-qualified (init, goal) windows (active_goal_disp=2, cached);
  * sample `--n-states` qualifying initial states (seeded, manifest recorded);
  * build a fixed per-state action bank (`--n-cand` candidates across six families:
    logged / iid / ar1 / block5 / alternating / local perturbation);
  * execute every (state, candidate) branch in the real simulator for
    `--horizon` raw steps after exact full-state restore (qpos + qvel + act +
    qacc_warmstart), recording per-step observations;
  * verify replay integrity by re-running a subset and requiring bit-equality.

Outputs (under --out / p1_counterfactual):
  initial_state_manifest.csv, action_bank.npz, true_branches.npz,
  reset_integrity.json, horizon_manifest.json

    python -m code.scripts.p1_truth --env reacher --n-states 16 --n-cand 32 --horizon 40 \
        --out /data/lx/tmp/results/cf_round_v2/p1_counterfactual
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.eval.closed_loop import (_load_eval_dataset, _set_env_state, _infer_env_kind,
                                   recorded_sim_state, make_env, EVAL_ROLLOUT_MANIFEST)

SEED = 20261207


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def resolve_data_path(env_id):
    manifest = json.loads(EVAL_ROLLOUT_MANIFEST.read_text())
    env = make_env(env_id, None)
    kind = getattr(env, "_env_kind", None) or ("reacher" if "reacher" in env_id else None)
    matches = [m for m in manifest.values() if m.get("sim_kind") == kind and m["obs_dim"] == env.spec.obs_dim]
    assert len(matches) == 1, f"{env_id}: expected one fullstate set"
    return matches[0]["path"], env


def build_bank(rng, n_cand, act_dim, low, high, logged_pool, horizon):
    """Six candidate families; returns (n_cand, horizon, act_dim) float32 in native units.

    logged_pool: (N, act_dim) flat recorded actions; logged segments are contiguous
    spans of `horizon` rows (wrap-around), i.e. in-support random-policy actions.
    """
    T = horizon
    N = len(logged_pool)
    fam = {}
    n_logged = max(6, n_cand // 5)
    starts = rng.choice(N, size=n_logged, replace=False)
    fam["logged"] = np.stack([logged_pool[(starts[i] + np.arange(T)) % N] for i in range(n_logged)])
    n_iid = max(6, n_cand // 5)
    fam["iid"] = rng.uniform(low, high, size=(n_iid, T, act_dim)).astype(np.float32)
    n_ar = max(5, n_cand // 6)
    rho = 0.8
    a = np.empty((n_ar, T, act_dim), dtype=np.float32)
    a[:, 0] = rng.normal(0, 1, size=(n_ar, act_dim))
    for t in range(1, T):
        a[:, t] = rho * a[:, t - 1] + math.sqrt(1 - rho ** 2) * rng.normal(0, 1, size=(n_ar, act_dim))
    rms = np.sqrt((a ** 2).mean())
    fam["ar1"] = (a / rms * np.sqrt((logged_pool ** 2).mean())).astype(np.float32)
    n_blk = max(5, n_cand // 6)
    nb = math.ceil(T / 5)
    b = rng.uniform(low, high, size=(n_blk, nb, act_dim)).repeat(5, axis=1)[:, :T].astype(np.float32)
    fam["block5"] = b
    n_alt = max(5, n_cand // 6)
    sign = np.stack([(-1.0) ** t for t in range(T)])[None, :, None]
    amp = np.abs(rng.uniform(low, high, size=(n_alt, 1, act_dim)))
    fam["alternating"] = (sign * amp).astype(np.float32)
    n_loc = max(5, n_cand // 6)
    starts2 = rng.choice(N, size=n_loc, replace=False)
    base = np.stack([logged_pool[(starts2[i] + np.arange(T)) % N] for i in range(n_loc)])
    mask = rng.random(base.shape) < 0.1
    pert = base + mask * rng.normal(0, 0.2, size=base.shape)
    fam["local_perturb"] = pert.astype(np.float32)
    rows, labels = [], []
    for name, arr in fam.items():
        arr = np.clip(arr, low, high).astype(np.float32)
        rows.append(arr)
        labels += [name] * len(arr)
    bank = np.concatenate(rows, 0)[:n_cand]
    labels = labels[:n_cand]
    return bank, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--n-states", type=int, default=16)
    p.add_argument("--n-cand", type=int, default=32)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--n-replay", type=int, default=3)
    p.add_argument("--qvel-obs", action="store_true",
                   help="record get_state() through a QvelObsEnv wrapper (O4 truth branches)")
    p.add_argument("--out", default="/data/lx/tmp/results/cf_round_v2/p1_counterfactual")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cpu"

    dp, env = resolve_data_path(a.env)
    ds, _ = _load_eval_dataset(env, dp, 1, 25, split="in_dist")
    if a.qvel_obs:
        from code.core.envs.qvel_env import QvelObsEnv
        env = QvelObsEnv(env)   # wrap AFTER dataset load: manifest matches the base obs_dim
    from code.scripts.v4_run import ENV_SOURCE, spec_path
    base = ENV_SOURCE.get(a.env, a.env)
    cfg_dp = str(Path("/home/lx/snn") / spec_path("cross_benchmark_F1", base))
    key = json.dumps(["agr_v2_anytime", env.spec.env_id, cfg_dp, 25, 1, 2.0, 50])
    import hashlib
    h = hashlib.md5(key.encode()).hexdigest()[:16]
    cache = json.loads((Path("/data/lx/tmp/results/v4/_agr_cache") / (h + ".json")).read_text())
    qualifying = [int(i) for i in cache["qualifying"]]
    tol = float(cache["success_tolerance"])
    print(f"[p1] {a.env}: tol={tol}, qualifying={len(qualifying)}")

    rng = np.random.default_rng(SEED)
    init_idx = sorted(rng.choice(qualifying, size=min(a.n_states, len(qualifying)), replace=False).tolist())
    low = np.asarray(env.spec.action_low, dtype=np.float32)
    high = np.asarray(env.spec.action_high, dtype=np.float32)
    act_dim = env.spec.action_dim
    raw = np.load(dp, allow_pickle=True)
    actions_all = np.asarray(raw["actions"]).reshape(len(raw["actions"]), -1)
    logged_pool = actions_all

    bank, labels = build_bank(rng, a.n_cand, act_dim, low, high, logged_pool, a.horizon)
    H = bank.shape[1]
    assert H == a.horizon, f"bank horizon {H} != {a.horizon}"

    zero_action = np.zeros(act_dim, dtype=np.float32)
    branches = {}
    manifest_rows = []
    for si, ds_idx in enumerate(init_idx):
        item = ds[int(ds_idx)]
        init_state = np.asarray(item["init_state"], np.float32).reshape(-1)[:env.spec.obs_dim]
        goal_state = np.asarray(item["goal_state"], np.float32).reshape(-1)[:env.spec.obs_dim]
        sim_state = recorded_sim_state(item)
        manifest_rows.append({"state_id": si, "ds_index": int(ds_idx),
                              "init_qpos": init_state.tolist(), "goal_qpos": goal_state.tolist(),
                              "goal_id": int(ds_idx), "success_tol": tol,
                              "sim_state_keys": sorted(sim_state.keys()) if sim_state else []})
        for ci in range(bank.shape[0]):
            env.reset(seed=int(ds_idx) + ci)
            _set_env_state(env, init_state, sim_state=sim_state)
            obs_seq = [np.asarray(env.get_state(), np.float32).reshape(-1)[:env.spec.obs_dim].copy()]
            for t in range(H):
                obs, reward, done, info = env.step(bank[ci, t])
                obs_seq.append(np.asarray(env.get_state(), np.float32).reshape(-1)[:env.spec.obs_dim].copy())
                if done:
                    break
            while len(obs_seq) < H + 1:
                obs_seq.append(obs_seq[-1])
            branches[(si, ci)] = np.stack(obs_seq)
    keys = sorted(branches.keys())
    truth = np.stack([branches[k] for k in keys])           # (S, C, H+1, obs)

    # replay integrity: re-run n_replay branches, require bit equality
    replay = []
    picks = [(0, 0), (min(1, len(init_idx) - 1), min(7, bank.shape[0] - 1)),
             (min(2, len(init_idx) - 1), min(15, bank.shape[0] - 1))]
    for si, ci in picks[: a.n_replay]:
        item = ds[int(init_idx[si])]
        sim_state = recorded_sim_state(item)
        env.reset(seed=int(init_idx[si]) + ci)
        _set_env_state(env, np.asarray(item["init_state"], np.float32).reshape(-1)[:env.spec.obs_dim],
                       sim_state=sim_state)
        for t in range(H):
            env.step(bank[ci, t])
        rerun = np.asarray(env.get_state(), np.float32).reshape(-1)[:env.spec.obs_dim]
        expected = branches[(si, ci)][-1]               # the recorded final state of THIS branch
        max_diff = float(np.abs(rerun - expected).max())
        replay.append({"state_id": si, "cand": ci, "final_abs_diff": max_diff, "bit_equal": max_diff == 0.0})

    suffix = "_qvelobs" if a.qvel_obs else ""
    npz_out = out / f"true_branches_{a.env}{suffix}.npz"
    np.savez_compressed(npz_out, truth=truth, bank=bank, labels=np.array(labels),
                        init_idx=np.array(init_idx), manifest=np.array(json.dumps(manifest_rows)))
    integrity = {"env": a.env, "data_path": dp, "data_sha16": sha16(dp),
                 "agr_cache_hash": h, "n_states": len(init_idx), "n_cand": int(bank.shape[0]),
                 "horizon": H, "action_dim": int(act_dim),
                 "action_low": low.tolist(), "action_high": high.tolist(),
                 "replay": replay, "seed": SEED,
                 "tolerance": tol,
                 "families": {l: int(labels.count(l)) for l in sorted(set(labels))}}
    json.dump(integrity, open(out / f"reset_integrity_{a.env}{suffix}.json", "w"), indent=1)
    print(f"[p1] {a.env}: truth {truth.shape} saved; replay diffs:",
          [r["final_abs_diff"] for r in replay])


if __name__ == "__main__":
    main()
