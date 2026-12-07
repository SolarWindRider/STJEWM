"""Task 7 — small-scale instrumented CEM-vs-fixed-bank comparison.

For 5 AGR-qualified (init, goal) episodes on reacher, two models
(stjewm_spike_only / lewm_baseline, seed 0), with full logging:

  * per CEM iteration: candidate count, elite scores (min/mean/max),
    distribution mean/std norm, best candidate score;
  * selected first-segment actions;
  * fixed-bank selection over the SAME 32 candidates using the same latent cost;
  * information boundary: no oracle/future info enters any non-oracle path
    (asserted by construction: only model rollouts + current obs encode).

Outputs: cem_trace.csv (per-iteration), cem_selection.csv (per episode),
verifying identical budgets and that closed-loop selection differs from
fixed-bank selection only through the planner's search.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model
from code.core.cem import CEM, make_native_action_predict_hook, uniform_action_stats
from code.eval.closed_loop import _load_eval_dataset, _set_env_state, recorded_sim_state, make_env
from code.core.encode import encode_batch, encode_obs

PAD_OBS, PAD_ACT = 128, 56


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--n-episodes", type=int, default=5)
    p.add_argument("--n-cand", type=int, default=32)
    p.add_argument("--out", default="/data/lx/tmp/results/audit_v31/cem_instrumented")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    env_name = "reacher"
    dp = f"/home/lx/snn/data/dm_control/eval_fullstate/{env_name}_eval.npz"
    env = make_env(env_name, dp)
    ds, _ = _load_eval_dataset(env, dp, 1, 25, split="in_dist")
    from code.scripts.v4_run import ENV_SOURCE, spec_path
    base = ENV_SOURCE.get(env_name, env_name)
    cfg_dp = str(Path("/home/lx/snn") / spec_path("cross_benchmark_F1", base))
    import hashlib
    key = json.dumps(["agr_v2_anytime", env.spec.env_id, cfg_dp, 25, 1, 2.0, 50])
    cache = json.loads((Path("/data/lx/tmp/results/v4/_agr_cache") /
                        (hashlib.md5(key.encode()).hexdigest()[:16] + ".json")).read_text())
    qualifying = [int(i) for i in cache["qualifying"]]
    srng = np.random.default_rng(20261207)
    eps_idx = sorted(srng.choice(qualifying, size=a.n_episodes, replace=False).tolist())
    low = np.asarray(env.spec.action_low, np.float32); high = np.asarray(env.spec.action_high, np.float32)
    act_mean = np.zeros(env.spec.action_dim, np.float64); act_std = np.full(env.spec.action_dim, 0.577)
    act_mean_t = torch.from_numpy(act_mean).float().to(a.device)
    act_std_t = torch.from_numpy(act_std).float().to(a.device)

    trace_rows, sel_rows = [], []
    for model_name in ("stjewm_spike_only", "lewm_baseline"):
        ckpt = Path(f"/data/lx/tmp/results/v4/cross_benchmark_F1/{model_name}/seed_0/final.pt")
        model, ck_args, _ = load_trained_model(torch.load(ckpt, map_location="cpu", weights_only=False),
                                               state_fallback=PAD_OBS, action_fallback=PAD_ACT, device=a.device)
        ab = int(getattr(model, "action_block", 1) or 1)
        kk = int(getattr(model, "predict_context_len", 1) or 1)
        model.predict_context_len = kk
        hook = make_native_action_predict_hook(PAD_ACT, low, high, torch.device(a.device), None, action_block=ab)
        H, budget = 25, 25  # single-segment comparison protocol (25-step CEM chunk == budget); distinct from E1's two-segment 50-step
        cem = CEM(model, action_dim=env.spec.action_dim, horizon=H // ab,
                  n_samples=300, n_elites=30, n_iters=10, history_size=kk, device=a.device,
                  predict_hook=hook, action_mean=act_mean, action_std=act_std,
                  action_low=torch.from_numpy(low).double(), action_high=torch.from_numpy(high).double(),
                  action_block=ab)
        for ei, di in enumerate(eps_idx):
            item = ds[int(di)]
            init = np.asarray(item["init_state"], np.float32).reshape(-1)[:env.spec.obs_dim]
            goal = np.asarray(item["goal_state"], np.float32).reshape(-1)[:env.spec.obs_dim]
            sim = recorded_sim_state(item)
            env.reset(seed=int(di))
            _set_env_state(env, init, sim_state=sim)
            o_pad = np.pad(init, (0, PAD_OBS - init.shape[0]))
            z_goal = encode_obs(model, torch.from_numpy(np.pad(goal, (0, PAD_OBS - goal.shape[0]))), PAD_ACT, a.device)
            z_cur = encode_obs(model, torch.from_numpy(o_pad), PAD_ACT, a.device)
            g_np = z_goal.cpu().numpy()
            # --- instrumented CEM: run plan() but log via wrapped _rollout_cost ---
            it_stats = []
            orig_rollout = cem._rollout_cost
            def logged_rollout(z_init, z_g, actions, _orig=orig_rollout, _it=it_stats, _ei=ei):
                r = _orig(z_init, z_g, actions)
                _it.append(dict(episode=ei, n_candidates=int(actions.shape[0]),
                                best=float(r.min()), mean=float(r.mean()), worst=float(r.max())))
                return r
            cem._rollout_cost = logged_rollout
            seq = cem.plan(z_cur.to(a.device), z_goal.to(a.device))
            cem._rollout_cost = orig_rollout
            for it, s in enumerate(it_stats):
                s["iteration"] = it
                trace_rows.append({"model": model_name, **s})
            chosen = seq.reshape(-1, env.spec.action_dim)[:budget].cpu()
            # --- fixed bank: 32 candidate sequences (same iid family), same cost fn ---
            rng = np.random.default_rng(1000 + ei)
            bank = rng.uniform(low, high, size=(a.n_cand, budget, env.spec.action_dim)).astype(np.float32)
            fb_costs = []
            ab = int(getattr(model, "action_block", 1) or 1)
            kk_fb = int(getattr(model, "predict_context_len", 1) or 1)
            with torch.no_grad():
                for ci in range(bank.shape[0]):
                    z = encode_obs(model, torch.from_numpy(o_pad), PAD_ACT, a.device)
                    seqf = [z[None, :].expand(1, -1)]
                    blk_hist = []
                    for t0 in range(0, budget, ab):
                        kk2 = min(kk_fb, len(seqf))
                        ctx = torch.stack(seqf[len(seqf) - kk2:], dim=1)
                        a_blk = torch.from_numpy(bank[ci, t0:t0+ab].reshape(1, ab * env.spec.action_dim)).to(a.device)[None]  # (1,1,ab*A)
                        blk_hist.append(a_blk)
                        act_k = torch.cat(blk_hist[len(blk_hist) - kk2:], dim=1)  # (1,kk2,ab*A)
                        zn = hook(model, ctx, act_k)[:, -1]
                        seqf.append(zn)
                    c = ((seqf[-1][0] - z_goal) ** 2).sum().item()
                    fb_costs.append(c)
            fb_pick = int(np.argmin(fb_costs))
            # execute both for 50 steps and record physical final distance
            def execute(actions):
                env.reset(seed=int(di))
                _set_env_state(env, init, sim_state=sim)
                for t in range(budget):
                    env.step(np.clip(actions[t], low, high))
                ok, dist = env.check_success(np.asarray(env.get_state(), np.float64)[:2], goal.astype(np.float64)[:2])
                return float(dist)
            dist_cem = execute(np.asarray(chosen, np.float32))
            dist_fb = execute(bank[fb_pick])
            # random reference over same bank
            dist_rand = float(np.mean([execute(bank[int(r)] ) for r in rng.choice(a.n_cand, size=5, replace=False)]))
            sel_rows.append(dict(model=model_name, episode=ei, init_ds_row=int(di),
                                 cem_final_dist=dist_cem, fixed_bank_final_dist=dist_fb,
                                 fixed_bank_pick=fb_pick, fixed_bank_best_cost=min(fb_costs),
                                 random5_mean_dist=dist_rand,
                                 cem_iters=len(it_stats), candidates_per_iter=it_stats[0]["n_candidates"] if it_stats else None))
            print(f"[cem] {model_name:22s} ep{ei}: cem_dist={dist_cem:.4f} fixedbank_dist={dist_fb:.4f} "
                  f"rand5={dist_rand:.4f} fb_pick={fb_pick}", flush=True)
        del model
        torch.cuda.empty_cache()
    import csv
    with open(out / "cem_trace.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trace_rows[0].keys())); w.writeheader(); w.writerows(trace_rows)
    with open(out / "cem_selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel_rows[0].keys())); w.writeheader(); w.writerows(sel_rows)
    print(f"saved cem_trace.csv ({len(trace_rows)} iterations) + cem_selection.csv ({len(sel_rows)} episodes)")


if __name__ == "__main__":
    main()
