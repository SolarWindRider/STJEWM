"""Aggregate v4 closed-loop results: per-cell table, per-model summaries, paired differences against
the ST-JEWM trace model with a cell bootstrap, and the random / zero floors.

    python -m code.scripts.v4_aggregate --root /data/lx/tmp/results/v4 [--out results/journal_prep/v4]

Inputs (written by code.scripts.v4_run):
    <root>/<split>/<model>/seed_<s>/eval_<env>[_active].json       closed-loop result of one model
    <root>/_floors/<split>/<model>/seed_0/eval_<env>__<tag>.json   floors (a list for random repeats)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TRACE = "stjewm_trace_only"
ORDER = [TRACE, "stjewm_spike_only", "stjewm_rate_only", "stjewm_membrane_readout", "stjewm_no_trace",
         "stjewm_hidden_leak", "alif_timecell_baseline", "lif_transformer_baseline", "stacked_lif_trace",
         "stacked_lif_free", "gru_baseline", "mlp_baseline", "lewm_baseline"]
GRID_OF = {"e1": None, "e4": None}


def _metrics(d):
    """Success metrics of one result dict (mean over repeats when the file holds a list)."""
    reps = d if isinstance(d, list) else [d]
    ep = [e for r in reps for e in r["per_episode"]]
    if not ep:
        return None
    return dict(
        sr_any=float(np.mean([bool(e["env_success"]) for e in ep])),
        sr_final=float(np.mean([bool(e.get("env_success_final", e["env_success"])) for e in ep])),
        n_episodes=len(ep),
        mean_cos=float(np.mean([e["cos_dist"] for e in ep])),
        min_phys=float(np.mean([e.get("min_phys_dist", e["phys_dist"]) for e in ep])),
        cem_iters=reps[0]["cem_iters"], n_plans=float(np.mean([e["planning_calls"] for e in ep])),
    )


def load(root: Path):
    from code.scripts.v4_run import E1, E4

    cells = {}
    for f in sorted(root.glob("*/ */seed_*/eval_*.json".replace(" ", ""))):
        split, model, seed = f.parts[-4], f.parts[-3], int(f.parts[-2].split("_")[1])
        env = f.stem[len("eval_"):]
        active = env.endswith("_active")
        if active:
            env = env[: -len("_active")]
        grid = "e1" if env in E1.get(split, []) else "e4" if env in E4.get(split, []) else "other"
        m = _metrics(json.loads(f.read_text()))
        if m is not None:
            cells[(split, model, seed, env, active)] = dict(grid=grid, **m)
    floors = {}
    for f in sorted((root / "_floors").glob("*/*/seed_0/eval_*.json")):
        split, stem = f.parts[-4], f.stem[len("eval_"):]
        env, _, tag = stem.partition("__")
        kind = "zero" if tag.startswith("zero") else "random"
        active = tag.endswith("_active")
        if active:
            tag = tag[: -len("_active")]
        m = _metrics(json.loads(f.read_text()))
        if m is not None:
            floors[(split, env, kind, active)] = dict(tag=tag, **m)
    return cells, floors


def pooled(cells, model, grid, seeds, active=False):
    keys = [k for k in cells if k[1] == model and k[3] in {None} | set() and cells[k]["grid"] in ([grid] if grid else ["e1", "e4"])
            and k[2] in seeds and k[4] == active]
    return keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/data/lx/tmp/results/v4")
    p.add_argument("--out", default="results/journal_prep/v4")
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    cells, floors = load(Path(a.root))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted({k[2] for k in cells})
    models = [m for m in ORDER if any(k[1] == m for k in cells)]

    with open(out / "v4_cells.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "model", "seed", "env", "grid", "active", "n_episodes", "sr_any_step", "sr_final_state",
                    "mean_cos_dist", "mean_min_phys_dist", "cem_iters", "planning_calls"])
        for k in sorted(cells):
            c = cells[k]
            w.writerow([*k[:4], c["grid"], int(k[4]), c["n_episodes"], f"{c['sr_any']:.4f}", f"{c['sr_final']:.4f}",
                        f"{c['mean_cos']:.5f}", f"{c['mean_min_phys']:.5f}", c["cem_iters"], f"{c['n_plans']:.2f}"])

    # per-model summary over whole grids
    rows = []
    for active in (False, True):
        for grid in ("e1", "e4", "e1+e4"):
            for m in models:
                keys = [k for k in cells if k[1] == m and k[2] in seeds and k[4] == active
                        and (grid == "e1+e4" or cells[k]["grid"] == grid)]
                if not keys:
                    continue
                sr = np.array([cells[k]["sr_any"] for k in keys])
                rows.append(dict(grid=grid, active=int(active), model=m, n_cells=len(keys),
                                 n_seeds=len({k[2] for k in keys}),
                                 sr_any=float(sr.mean()), sr_any_se_cell=float(sr.std(ddof=1) / np.sqrt(len(sr))) if len(sr) > 1 else 0.0,
                                 sr_final=float(np.mean([cells[k]["sr_final"] for k in keys])),
                                 mean_cos=float(np.mean([cells[k]["mean_cos"] for k in keys])),
                                 frac_cells_above_50pct=float(np.mean(sr > 0.5))))
    with open(out / "v4_model_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # paired differences against the trace model on shared (split, seed, env) cells
    rng = np.random.default_rng(0)
    paired = []
    for active in (False, True):
        for m in models:
            if m == TRACE:
                continue
            shared = sorted(k for k in cells if k[1] == m and k[4] == active and (k[0], TRACE, k[2], k[3], k[4]) in cells)
            if not shared:
                continue
            diff = np.array([cells[(k[0], TRACE, k[2], k[3], k[4])]["sr_any"] - cells[k]["sr_any"] for k in shared])
            boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(a.boot)]) if len(diff) > 1 else diff
            paired.append(dict(active=int(active), model=m, n_cells=len(shared), trace_minus_model_pp=100 * diff.mean(),
                               ci_low_pp=100 * np.percentile(boots, 2.5), ci_high_pp=100 * np.percentile(boots, 97.5),
                               wins=int((diff > 0).sum()), ties=int((diff == 0).sum()), losses=int((diff < 0).sum())))
    if paired:
        with open(out / "v4_paired_vs_trace.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(paired[0]))
            w.writeheader()
            w.writerows(paired)

    with open(out / "v4_floors.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "env", "kind", "active", "tag", "n_episodes", "sr_any_step", "sr_final_state"])
        for k in sorted(floors):
            f = floors[k]
            w.writerow([k[0], k[1], k[2], int(k[3]), f["tag"], f["n_episodes"], f"{f['sr_any']:.4f}", f"{f['sr_final']:.4f}"])

    print(f"cells: {len(cells)} | floors: {len(floors)} | models: {len(models)} | seeds: {seeds} -> {out}")
    for r in rows:
        if r["grid"] == "e1+e4":
            print(f"  {'AGR ' if r['active'] else '    '}{r['model']:26s} cells={r['n_cells']:4d} "
                  f"any-step SR={r['sr_any']:.3f} (final {r['sr_final']:.3f})")
    for r in paired:
        if not r["active"]:
            print(f"  trace - {r['model']:24s} {r['trace_minus_model_pp']:+6.1f} pp "
                  f"[{r['ci_low_pp']:+.1f}, {r['ci_high_pp']:+.1f}]  W/T/L {r['wins']}/{r['ties']}/{r['losses']}")


if __name__ == "__main__":
    main()
