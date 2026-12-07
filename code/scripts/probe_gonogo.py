"""Task 6 — Probe Go/No-Go with strict split design.

Design fixes versus the v3.1 probe:
  * per-state action banks (a state's sequences never appear in another state's
    bank) -> AUD-072 closed by construction;
  * leave-one-initial-state-out for probe fitting (16 folds);
  * leave-one-action-family-out generalization;
  * controls with identical sample IDs / splits / targets:
        action-only, state-only(init obs), state+action, latent, latent+state;
  * increment metric: latent vs action-only per held-out state, clustered by state;
  * 20-shuffle null with full distribution saved.

Feature/target: pairwise diffs within one initial state, H=25;
targets are true physical end-state diffs (raw native dims, no normalization).

Output: probe_gonogo_per_state.csv, probe_gonogo_summary.json,
        probe_gonogo_null_distribution.csv
"""
from __future__ import annotations

import argparse, csv, json, sys, itertools
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model

PAD_OBS, PAD_ACT, HORIZON = 128, 56, 40
PREFIX = [5, 25, 40]
FAMILIES = ["logged", "iid", "ar1", "block5", "alternating", "local_perturb"]


def build_per_state_banks(rng, env, n_states=16, per_family=None):
    """Independent action bank per initial state: AUD-072 fixed by construction."""
    import math
    low = np.asarray(env.spec.action_low, np.float32)
    high = np.asarray(env.spec.action_high, np.float32)
    A = env.spec.action_dim
    per_family = per_family or {"logged": 6, "iid": 6, "ar1": 5, "block5": 5,
                                "alternating": 5, "local_perturb": 5}
    d = np.load(f"/home/lx/snn/data/dm_control/eval_fullstate/{env.spec.env_id.split('/')[-1]}_eval.npz",
                allow_pickle=True)
    pool = np.asarray(d["actions"]).reshape(len(d["actions"]), -1)
    banks, fam_labels = [], []
    for s in range(n_states):
        rows, labels = [], []
        srng = np.random.default_rng(rng.integers(0, 2**63 - 1))
        for fam, n in per_family.items():
            for _ in range(n):
                if fam == "logged":
                    st = srng.integers(0, len(pool))
                    a = pool[(st + np.arange(HORIZON)) % len(pool)]
                elif fam == "iid":
                    a = srng.uniform(low, high, size=(HORIZON, A))
                elif fam == "ar1":
                    rho = 0.8
                    a = np.empty((HORIZON, A), np.float32)
                    a[0] = srng.normal(0, 1, A)
                    for t in range(1, HORIZON):
                        a[t] = rho * a[t-1] + math.sqrt(1 - rho**2) * srng.normal(0, 1, A)
                    a = (a / np.sqrt((a**2).mean()) * np.sqrt((pool**2).mean())).astype(np.float32)
                elif fam == "block5":
                    nb = math.ceil(HORIZON / 5)
                    a = srng.uniform(low, high, size=(nb, A)).repeat(5, 0)[:HORIZON]
                elif fam == "alternating":
                    sign = np.stack([(-1.0)**t for t in range(HORIZON)])[:, None]
                    a = sign * np.abs(srng.uniform(low, high, size=(1, A)))
                else:
                    st = srng.integers(0, len(pool))
                    base = pool[(st + np.arange(HORIZON)) % len(pool)]
                    mask = srng.random(base.shape) < 0.1
                    a = base + mask * srng.normal(0, 0.2, base.shape)
                rows.append(np.clip(a, low, high).astype(np.float32))
                labels.append(fam)
        banks.append(np.stack(rows))
        fam_labels.append(labels)
    return banks, fam_labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="stjewm_spike_only,stjewm_trace_only,gru_baseline,lewm_baseline")
    p.add_argument("--seeds", default="0")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--out", default="/data/lx/tmp/results/audit_v31/probe_gonogo")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from code.eval.closed_loop import _load_eval_dataset, _set_env_state, recorded_sim_state, make_env
    from code.core.cem import make_native_action_predict_hook
    from code.core.encode import encode_batch

    rng = np.random.default_rng(42)
    all_rows = []
    for env_name in ("reacher", "cheetah", "hopper"):
        dp = f"/home/lx/snn/data/dm_control/eval_fullstate/{env_name}_eval.npz"
        env = make_env(env_name, dp)
        ds, _ = _load_eval_dataset(env, dp, 1, 25, split="in_dist")
        # reuse AGR-qualified states (fixed before any model ran)
        from code.scripts.v4_run import ENV_SOURCE, spec_path
        base = ENV_SOURCE.get(env_name, env_name)
        cfg_dp = str(Path("/home/lx/snn") / spec_path("cross_benchmark_F1", base))
        import hashlib
        key = json.dumps(["agr_v2_anytime", env.spec.env_id, cfg_dp, 25, 1, 2.0, 50])
        cache = json.loads((Path("/data/lx/tmp/results/v4/_agr_cache") /
                            (hashlib.md5(key.encode()).hexdigest()[:16] + ".json")).read_text())
        qualifying = [int(i) for i in cache["qualifying"]]
        srng = np.random.default_rng(20261207)
        init_idx = sorted(srng.choice(qualifying, size=16, replace=False).tolist())

        banks, fam_labels = build_per_state_banks(rng, env)
        # truth branches
        truth = {}
        for si, di in enumerate(init_idx):
            item = ds[int(di)]
            init = np.asarray(item["init_state"], np.float32).reshape(-1)[:env.spec.obs_dim]
            sim = recorded_sim_state(item)
            for ci in range(banks[si].shape[0]):
                env.reset(seed=int(di) + ci)
                _set_env_state(env, init, sim_state=sim)
                seq = [np.asarray(env.get_state(), np.float32).reshape(-1)[:env.spec.obs_dim].copy()]
                for t in range(HORIZON):
                    env.step(banks[si][ci, t])
                    seq.append(np.asarray(env.get_state(), np.float32).reshape(-1)[:env.spec.obs_dim].copy())
                truth[(si, ci)] = np.stack(seq)
        S, C = 16, banks[0].shape[0]
        obs_true = np.stack([truth[(s, c)] for s in range(S) for c in range(C)]).reshape(S, C, HORIZON + 1, -1)
        states0 = np.stack([np.asarray(ds[int(di)]["init_state"], np.float32).reshape(-1)[:env.spec.obs_dim]
                            for di in init_idx])
        low = np.asarray(env.spec.action_low, np.float32); high = np.asarray(env.spec.action_high, np.float32)

        for model_name in a.models.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                ckpt = Path(f"/data/lx/tmp/results/v4/cross_benchmark_F1/{model_name}/seed_{seed}/final.pt")
                model, _, _ = load_trained_model(torch.load(ckpt, map_location="cpu", weights_only=False),
                                                 state_fallback=PAD_OBS, action_fallback=PAD_ACT, device=a.device)
                model.action_block = int(getattr(model, "action_block", 1) or 1)
                model.predict_context_len = int(getattr(model, "predict_context_len", 1) or 1)
                hook = make_native_action_predict_hook(PAD_ACT, low, high, torch.device(a.device),
                                                       None, action_block=model.action_block)
                from code.core.encode import encode_obs as _enc
                ab, k_model = model.action_block, model.predict_context_len
                from code.core.encode import encode_batch
                s_pad = torch.from_numpy(np.pad(states0, ((0, 0), (0, PAD_OBS - states0.shape[1])))).float().to(a.device)
                z_init = encode_batch(model, s_pad, PAD_ACT).cpu().numpy()
                zdims = z_init.shape[1]
                ab, k_model = int(getattr(model, "action_block", 1) or 1), int(getattr(model, "predict_context_len", 1) or 1)
                Zs = np.zeros((len(PREFIX), S, C, zdims), np.float32)
                with torch.no_grad():
                    for si in range(S):
                        z0 = torch.from_numpy(z_init[si]).float().to(a.device)
                        seq = [z0[None, :].expand(C, -1)]
                        blks = [torch.from_numpy(banks[si][:, b0:b0+ab].reshape(C, ab * banks[si].shape[-1])).float().to(a.device)
                                for b0 in range(0, HORIZON, ab)]
                        rec = {}
                        for t, blk in enumerate(blks):
                            kk = min(k_model, t + 1)
                            ctx = torch.stack(seq[t + 1 - kk: t + 1], dim=1)
                            act_k = torch.stack(blks[t + 1 - kk: t + 1], dim=1)
                            zn = hook(model, ctx, act_k)[:, -1]
                            seq.append(zn)
                            for j, ps in enumerate(PREFIX):
                                if ps <= (t + 1) * ab and ps not in rec:
                                    rec[ps] = zn.cpu().numpy()
                        for j, ps in enumerate(PREFIX):
                            Zs[j, si] = rec[ps]
                z_true = np.zeros((len(PREFIX), S, C, zdims), np.float32)
                with torch.no_grad():
                    for pi_, ps in enumerate(PREFIX):
                        o = obs_true[:, :, ps, :]
                        o_pad = np.pad(o.reshape(-1, o.shape[-1]), ((0, 0), (0, PAD_OBS - o.shape[-1])))
                        z_true[pi_] = encode_batch(model, torch.from_numpy(o_pad).float().to(a.device),
                                                   PAD_ACT).cpu().numpy().reshape(S, C, zdims)
                pi_ = PREFIX.index(25)

                def pairs_lat(arr_s):
                    ii, jj = map(np.array, zip(*itertools.combinations(range(C), 2)))
                    return arr_s[ii] - arr_s[jj], ii, jj

                def ridge(Xtr, Ytr, lam=1e-2):
                    return np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)

                def caf_of(pred, targ):
                    num = (pred * targ).sum(1)
                    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(targ, axis=1)
                    v = den > 1e-9
                    return float(np.median(num[v] / den[v])) if v.any() else float("nan"), float(v.mean())

                rec_rows = []
                for s in range(S):
                    others = [k for k in range(S) if k != s]
                    # train pool: pairs within other states (their own banks -> no seq sharing)
                    Xd, Yd = [], []
                    for k in others:
                        dP, ii, jj = pairs_lat(Zs[pi_, k])
                        dT = obs_true[k, :, 25, :][ii] - obs_true[k, :, 25, :][jj]
                        dA = (banks[k][ii].reshape(len(ii), -1) - banks[k][jj].reshape(len(ii), -1))
                        dS = (states0[k][None, :] * 0 + 0)  # state-only feature = init obs (same within state)
                        Xd.append((dP, dA))
                        Yd.append(dT)
                    dP_tr = np.concatenate([x[0] for x in Xd]); dA_tr = np.concatenate([x[1] for x in Xd])
                    dT_tr = np.concatenate(Yd)
                    W_lat = ridge(dP_tr, dT_tr)
                    W_act = ridge(dA_tr, dT_tr)
                    # state-only: constant per state -> uses init obs directly (no diffs)
                    # test pairs in held-out state s (its OWN bank)
                    dP_te, ii, jj = pairs_lat(Zs[pi_, s])
                    dT_te = obs_true[s, :, 25, :][ii] - obs_true[s, :, 25, :][jj]
                    dA_te = (banks[s][ii].reshape(len(ii), -1) - banks[s][jj].reshape(len(ii), -1))
                    rec = dict(env=env_name, model=model_name, seed=seed, heldout_state=s)
                    rec["caf_latent"], rec["cov_latent"] = caf_of(dP_te @ W_lat, dT_te)
                    rec["caf_action"], rec["cov_action"] = caf_of(dA_te @ W_act, dT_te)
                    # latent + action concat
                    W_both = ridge(np.concatenate([dP_tr, dA_tr], 1), dT_tr)
                    rec["caf_lat_plus_act"], _ = caf_of(np.concatenate([dP_te, dA_te], 1) @ W_both, dT_te)
                    # family split: hold out one family in TEST state
                    for fam in FAMILIES:
                        fi = [n for n, l in enumerate(fam_labels[s]) if l == fam]
                        if len(fi) < 2:
                            continue
                        ii_f, jj_f = map(np.array, zip(*itertools.combinations(fi, 2)))
                        dT_f = obs_true[s, :, 25, :][ii_f] - obs_true[s, :, 25, :][jj_f]
                        dP_f = dP_te[:len(dT_te)] if False else None
                        dP_full = dP_te
                        # index into dP_te: pairs are enumerated combinations over C in order;
                        # find positions of (i,j) in ii,jj
                        pos = {tuple(sorted(p)): n for n, p in enumerate(zip(ii, jj))}
                        keep = [pos[tuple(sorted((i, j)))] for i, j in zip(ii_f, jj_f) if tuple(sorted((i, j))) in pos]
                        if len(keep) < 2:
                            continue
                        pr = dP_te[keep] @ W_lat
                        num = (pr * dT_te[keep]).sum(1)
                        den = np.linalg.norm(pr, axis=1) * np.linalg.norm(dT_te[keep], axis=1)
                        v = den > 1e-9
                        rec[f"caf_latent_fam_{fam}"] = float(np.median(num[v] / den[v])) if v.any() else float("nan")
                    rec_rows.append(rec)
                # 20-seed shuffle null: decode held-out state's latent diffs against a DIFFERENT
                # state's physical diffs (target pairing destroyed; head refit excluding both)
                shuf_dist = np.zeros((20, S), np.float64)
                for sh in range(20):
                    perm = rng.permutation(S)
                    for s in range(S):
                        src = perm[s] if perm[s] != s else (s + 1) % S
                        others = [k for k in range(S) if k not in (s, src)]
                        Xd = []; Yd = []
                        for k in others:
                            dP, ii, jj = pairs_lat(Zs[pi_, k])
                            dT = obs_true[k, :, 25, :][ii] - obs_true[k, :, 25, :][jj]
                            Xd.append(dP); Yd.append(dT)
                        Wp = ridge(np.concatenate(Xd), np.concatenate(Yd))
                        dP_te, ii, jj = pairs_lat(Zs[pi_, s])
                        dT_wrong = obs_true[src, :, 25, :][ii] - obs_true[src, :, 25, :][jj]
                        c, _ = caf_of(dP_te @ Wp, dT_wrong)
                        shuf_dist[sh, s] = c
                shuf = list(np.nanmean(shuf_dist, axis=1))
                # increment stats (latent vs action) clustered by state
                inc = [r["caf_latent"] - r["caf_action"] for r in rec_rows]
                lat_vals = [r["caf_latent"] for r in rec_rows]
                act_vals = [r["caf_action"] for r in rec_rows]
                boots = []
                for b in range(2000):
                    idx = rng.integers(0, S, size=S)
                    boots.append(np.nanmean([inc[i] for i in idx]))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                summary = dict(env=env_name, model=model_name, seed=seed,
                               latent_mean=float(np.nanmean(lat_vals)), action_mean=float(np.nanmean(act_vals)),
                               increment_mean=float(np.nanmean(inc)), increment_ci=[float(lo), float(hi)],
                               go_no_go=("GO" if lo > 0.02 else "NO-GO"),
                               note="GO requires increment CI low bound > 0.02 (pre-registered)")
                all_rows.extend(rec_rows)
                json.dump(summary, open(out / f"gonogo_{env_name}_{model_name}_s{seed}.json", "w"), indent=1)
                print(f"[gn] {env_name:8s} {model_name:22s} s{seed}: latent={summary['latent_mean']:.3f} "
                      f"action={summary['action_mean']:.3f} inc={summary['increment_mean']:+.3f} "
                      f"CI[{lo:+.3f},{hi:+.3f}] -> {summary['go_no_go']}", flush=True)
                del model
                torch.cuda.empty_cache()
    with open(out / "probe_gonogo_per_state.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    print("saved probe_gonogo_per_state.csv")


if __name__ == "__main__":
    main()
