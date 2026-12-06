"""P1 metrics + P3 planning decomposition on the paired-action-branch benchmark.

Per (env, model, seed) and per prefix horizon H in {5, 25, 40}:

  M1  CAF_H              median pairwise cosine between predicted and true
                         latent action-effect differences (per-state median,
                         then median/mean over states);
  M2  magnitude ratio    median ||dz_pred|| / ||dz_true|| over pairs;
  M4  ranking            Kendall tau-b between predicted latent goal cost and
                         true PHYSICAL goal cost over the fixed candidate bank,
                         top-1 / top-5 agreement;
  M5  oracle decomposition
        Oracle-Physical  argmin physical cost (upper bound);
        Oracle-Latent    argmin true-encoded latent goal cost;
        Model-Latent     argmin predicted latent goal cost;
        Random-Bank      expected random choice;
        each with regret = c_phys(selected) - min_i c_phys(i).

Physical costs use the environment's native check_success metric on the recorded
true branch endpoints.

    python -m code.scripts.p1_metrics \
        --out /data/lx/tmp/results/cf_round_v2/p1_counterfactual
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/lx/snn")
from code.eval.closed_loop import make_env

PREFIX = [5, 25, 40]


def kendall_tau_b(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    c = d = 0
    for i, j in itertools.combinations(range(n), 2):
        a = int(x[i] > x[j]) - int(x[i] < x[j])
        b = int(y[i] > y[j]) - int(y[i] < y[j])
        s = a * b
        c += s > 0
        d += s < 0
    # ignore ties in both
    n1 = np.sum(np.bincount(np.argsort(np.argsort(x))) ** 2) - n if False else 0
    # simple tau-b with tie correction
    def tie_term(v):
        counts = np.unique(v, return_counts=True)[1]
        return float(np.sum(counts * (counts - 1)) / 2)
    tx, ty = tie_term(np.asarray(x)), tie_term(np.asarray(y))
    denom = np.sqrt(c + d + tx) * np.sqrt(c + d + ty)
    return float((c - d) / denom) if denom > 0 else np.nan


def phys_cost(env, final_state, goal):
    _, dist = env.check_success(np.asarray(final_state, np.float64), np.asarray(goal, np.float64))
    return float(dist)


def caf_for(zp, zt, rng, max_pairs=400):
    """zp (C,D), zt (C,D) -> (median cosine, median magnitude ratio, n_pairs)."""
    dP = zp[:, None] - zp[None, :]
    dT = zt[:, None] - zt[None, :]
    idx = np.array(list(itertools.combinations(range(zp.shape[0]), 2)))
    if len(idx) > max_pairs:
        idx = idx[rng.choice(len(idx), size=max_pairs, replace=False)]
    dp = dP[idx[:, 0], idx[:, 1]]
    dt = dT[idx[:, 0], idx[:, 1]]
    num = (dp * dt).sum(1)
    den = np.linalg.norm(dp, axis=1) * np.linalg.norm(dt, axis=1)
    valid = den > 1e-9
    cos = np.where(valid, num / np.maximum(den, 1e-12), np.nan)
    mag = np.where(valid, np.linalg.norm(dp, axis=1) / np.maximum(np.linalg.norm(dt, axis=1), 1e-12), np.nan)
    return float(np.nanmedian(cos)), float(np.nanmedian(mag)), float(np.mean(valid))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/data/lx/tmp/results/cf_round_v2/p1_counterfactual")
    p.add_argument("--models", default="stjewm_spike_only,stjewm_trace_only,gru_baseline,lewm_baseline")
    p.add_argument("--seeds", default="0,1,2")
    a = p.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    rows = []
    envs = [f.stem.split("true_branches_")[1] for f in out.glob("true_branches_*.npz")]
    for env_name in sorted(envs):
        truth = np.load(out / f"true_branches_{env_name}.npz", allow_pickle=True)
        manifest = json.loads(str(truth["manifest"]))
        goals = np.stack([np.asarray(m["goal_qpos"], np.float64) for m in manifest])
        S = len(manifest)
        obs_all = truth["truth"].reshape(S, -1, truth["truth"].shape[-2], truth["truth"].shape[-1])
        integ = json.load(open(out / f"reset_integrity_{env_name}.json"))
        env = make_env(env_name, integ["data_path"])
        # physical terminal cost per (state, candidate) at each prefix horizon
        c_phys = {}
        for ps in PREFIX:
            pc = np.zeros((S, obs_all.shape[1]))
            for s in range(S):
                for c in range(obs_all.shape[1]):
                    pc[s, c] = phys_cost(env, obs_all[s, c, ps], goals[s])
            c_phys[ps] = pc
        np.save(out / f"phys_costs_{env_name}.npy", np.stack([c_phys[ps] for ps in PREFIX]))
        for model_name in a.models.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                f = out / f"predictions_{env_name}_{model_name}_seed{seed}.npz"
                if not f.exists():
                    continue
                d = np.load(f, allow_pickle=True)
                z_pred, z_true, z_goal = d["z_pred"], d["z_true"], d["z_goal"]  # (P,S,C,D),(P,S,C,D),(S,D)
                z_goal2 = z_goal[:, None, :]
                for pi, ps in enumerate(PREFIX):
                    cafs, mags, covers = [], [], []
                    taus, top1, top5 = [], [], []
                    reg_m, reg_ol, reg_rand = [], [], []
                    for s in range(S):
                        zp, zt = z_pred[pi, s], z_true[pi, s]
                        caf, mag, cov = caf_for(zp, zt, rng)
                        cafs.append(caf); mags.append(mag); covers.append(cov)
                        # ranking vs physical cost
                        c_pred = ((zp - z_goal2[s]) ** 2).sum(-1)
                        c_lat = ((zt - z_goal2[s]) ** 2).sum(-1)
                        cp = c_phys[ps][s]
                        taus.append(kendall_tau_b(c_pred, cp))
                        order_pred = np.argsort(c_pred); order_phys = np.argsort(cp)
                        top1.append(order_pred[0] == order_phys[0])
                        top5.append(len(set(order_pred[:5]) & set(order_phys[:5])) / 5)
                        best = cp.min()
                        reg_m.append(cp[order_pred[0]] - best)
                        reg_ol.append(cp[np.argmin(c_lat)] - best)
                        reg_rand.append(float(cp.mean() - best))
                    rows.append(dict(env=env_name, model=model_name, seed=seed, horizon=ps,
                                     caf_median=float(np.median(cafs)), caf_mean=float(np.mean(cafs)),
                                     caf_per_state=[round(v, 4) for v in cafs],
                                     mag_ratio_median=float(np.median(mags)),
                                     pair_coverage=float(np.mean(covers)),
                                     kendall_tau_median=float(np.nanmedian(taus)),
                                     top1=float(np.mean(top1)), top5=float(np.mean(top5)),
                                     regret_model_median=float(np.median(reg_m)),
                                     regret_oracle_latent_median=float(np.median(reg_ol)),
                                     regret_random_median=float(np.median(reg_rand))))
                    r = rows[-1]
                    print(f"[m] {env_name:8s} {model_name:22s} s{seed} H={ps:2d} "
                          f"CAF={r['caf_median']:+.3f} mag={r['mag_ratio_median']:.3f} "
                          f"tau={r['kendall_tau_median']:+.3f} top1={r['top1']:.2f} "
                          f"regM={r['regret_model_median']:.4f} regOL={r['regret_oracle_latent_median']:.4f}",
                          flush=True)
    import csv
    with open(out / "p1_metrics_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> p1_metrics_summary.csv")


if __name__ == "__main__":
    main()
