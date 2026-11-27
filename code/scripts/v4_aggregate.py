"""Aggregate v4 closed-loop results.

    python -m code.scripts.v4_aggregate --root /data/lx/tmp/results/v4 [--out results/journal_prep/v4]

Inputs (written by code.scripts.v4_run):
    <root>/<split>/<model>/seed_<s>/eval_<env>.json                official-style protocol (all dataset goals)
    <root>/<split>/<model>/seed_<s>/eval_<env>_active.json         active-goal protocol (AGR-qualified goals)
    <root>/<split>/<model>/seed_<s>/eval_<env>_active.agr_na.json  AGR cell with too few qualifying goals
    <root>/_floors/<split>/<model>/seed_0/eval_<env>__<tag>.json   zero-action / random floors, both protocols

Protocol sets that are summarised:
    official            every cell of the official-style protocol. A cell is informative when its
                        zero-action floor is below --trivial: success without doing anything is not
                        evidence of control.
    official_informative  the informative official cells.
    agr                 active-goal cells (goal >= 2 tolerances away, zero action does not reach it)
                        with at least --min-goals qualifying goals.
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
         "stacked_lif_free", "gru_baseline", "mlp_baseline", "lewm_baseline",
         "stjewm_spike_film", "stjewm_fusion_film", "stjewm_fusion_film_con", "stjewm_fusion_film_full"]
OFFICIAL, AGR = "official", "agr"
CLOSED_OF = {"cartpole_2d": "cartpole", "pendulum_2d": "pendulum", "humanoid_CMU": "humanoid_cmu",
             "cheetah_velhidden": "cheetah_qpos_masked"}   # floor files are named by dataset id
NAN = float("nan")


def _metrics(d):
    """Success metrics of one result file (pooled over repeats when it holds a list)."""
    reps = d if isinstance(d, list) else [d]
    ep = [e for r in reps for e in r["per_episode"]]
    if not ep:
        return None
    return dict(
        sr=float(np.mean([bool(e["env_success"]) for e in ep])),
        sr_final=float(np.mean([bool(e.get("env_success_final", e["env_success"])) for e in ep])),
        n=len(ep),
        mean_cos=float(np.mean([e["cos_dist"] for e in ep])),
        min_phys=float(np.mean([e.get("min_phys_dist", e["phys_dist"]) for e in ep])),
    )


def load(root: Path):
    """cells[(split, env, model, seed, protocol)], floors[(split, env, kind, protocol)], n_goals[env]."""
    from code.scripts.v4_run import E1, E4

    cells, floors, n_goals = {}, {}, {}
    for f in sorted(root.glob("*/ */seed_*/eval_*.json".replace(" ", ""))):
        name = f.stem[len("eval_"):]
        if name.endswith(".agr_na"):
            n_goals.setdefault(name[: -len("_active.agr_na")], int(json.loads(f.read_text())["n_qualifying"]))
            continue
        if "__" in name:
            continue                                   # intermediate checkpoints (learning curves)
        protocol = AGR if name.endswith("_active") else OFFICIAL
        env = name[: -len("_active")] if protocol == AGR else name
        d = json.loads(f.read_text())
        m = _metrics(d)
        if m is None:
            continue
        if protocol == AGR:
            info = d.get("protocol", {}).get("active_goal_filter", {})
            if info.get("n_qualifying") is not None:
                n_goals.setdefault(env, int(info["n_qualifying"]))
        split, model, seed = f.parts[-4], f.parts[-3], int(f.parts[-2].split("_")[1])
        grid = "e1" if env in E1.get(split, []) else "e4" if env in E4.get(split, []) else "other"
        cells[(split, env, model, seed, protocol)] = dict(grid=grid, **m)
    for f in sorted((root / "_floors").glob("*/*/seed_0/eval_*.json")):
        label, _, tag = f.stem[len("eval_"):].partition("__")
        env, protocol = CLOSED_OF.get(label, label), AGR if tag.endswith("_active") else OFFICIAL
        d = json.loads(f.read_text())
        info = (d[0] if isinstance(d, list) else d).get("protocol", {}).get("active_goal_filter", {})   # random floors repeat
        if protocol == AGR and info.get("n_qualifying") is not None:
            n_goals.setdefault(env, int(info["n_qualifying"]))
        m = _metrics(d)
        if m is not None:
            floors[(f.parts[-4], env, "zero" if tag.startswith("zero") else "random", protocol)] = m
    return cells, floors, n_goals


def boot_ci(x, rng, n_boot):
    """Percentile bootstrap CI of the mean over cells (degenerate when there are fewer than two)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float(x[0]), float(x[0])) if len(x) else (NAN, NAN)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/data/lx/tmp/results/v4")
    p.add_argument("--out", default="results/journal_prep/v4")
    p.add_argument("--min-goals", type=int, default=50, help="qualifying goals an AGR cell needs to be evaluated")
    p.add_argument("--trivial", type=float, default=0.5,
                   help="official cells whose zero-action floor reaches this level carry no control content")
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    cells, floors, n_goals = load(Path(a.root))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in ORDER if any(k[2] == m for k in cells)]

    def floor(split, env, kind, protocol):
        f = floors.get((split, env, kind, protocol))
        return f["sr"] if f else NAN

    informative = {k[:2] for k, f in floors.items() if k[2] == "zero" and k[3] == OFFICIAL and f["sr"] < a.trivial}
    agr_ok = {k[:2] for k in cells if k[4] == AGR and n_goals.get(k[1], 0) >= a.min_goals}

    # ---- per-cell table with its floors
    with open(out / "v4_cells.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "model", "seed", "env", "grid", "protocol", "n_episodes", "sr_any_step", "sr_final_state",
                    "mean_cos_dist", "mean_min_phys_dist", "zero_floor", "random_floor", "in_set"])
        for k in sorted(cells, key=lambda k: (k[0], k[1], k[2], k[3], k[4])):
            c = cells[k]
            in_set = (k[:2] in informative) if k[4] == OFFICIAL else (k[:2] in agr_ok)
            w.writerow([*k[:4], c["grid"], k[4], c["n"], f"{c['sr']:.4f}", f"{c['sr_final']:.4f}",
                        f"{c['mean_cos']:.5f}", f"{c['min_phys']:.5f}",
                        f"{floor(k[0], k[1], 'zero', k[4]):.4f}", f"{floor(k[0], k[1], 'random', k[4]):.4f}", int(in_set)])

    # ---- environment coverage: what each cell can show
    coverage = []
    for split in sorted({k[0] for k in cells} | {k[0] for k in floors}):
        for env in sorted({k[1] for k in cells if k[0] == split} | {k[1] for k in floors if k[0] == split}):
            zero, rnd = floor(split, env, "zero", OFFICIAL), floor(split, env, "random", OFFICIAL)
            coverage.append(dict(split=split, env=env, zero_floor=zero, random_floor=rnd, trivial=int(zero >= a.trivial),
                                 n_active_goals=n_goals.get(env, NAN), agr_evaluable=int((split, env) in agr_ok),
                                 agr_random_floor=floor(split, env, "random", AGR)))
    with open(out / "v4_env_coverage.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(coverage[0]))
        w.writeheader()
        w.writerows(coverage)

    # ---- per-model summaries: success over cells, and excess over the random floor on the same cells
    sets = [("official_all", OFFICIAL, lambda c: True), ("official_informative", OFFICIAL, lambda c: c in informative),
            ("agr", AGR, lambda c: c in agr_ok)]
    rng = np.random.default_rng(0)
    summary = []
    for name, protocol, keep in sets:
        for m in models:
            per_cell = defaultdict(list)
            for k, c in cells.items():
                if k[2] == m and k[4] == protocol:
                    per_cell[k[:2]].append(c["sr"])
            keys = sorted(c for c in per_cell if keep(c))
            if not keys:
                continue
            sr = np.array([np.mean(per_cell[c]) for c in keys])
            rnd = np.array([floor(c[0], c[1], "random", protocol) for c in keys])
            ok = np.isfinite(rnd)
            excess = (sr - rnd)[ok] if ok.any() else np.array([])
            lo, hi = boot_ci(excess, rng, a.boot)
            summary.append(dict(set=name, model=m, n_cells=len(keys), n_seeds=int(np.median([len(per_cell[c]) for c in keys])),
                                sr_any_step=float(sr.mean()), sr_final=float(np.mean([
                                    np.mean([cells[k]["sr_final"] for k in cells if k[:2] == c and k[2] == m and k[4] == protocol])
                                    for c in keys])),
                                excess_over_random_pp=100 * float(excess.mean()) if len(excess) else NAN,
                                excess_ci_low_pp=100 * lo, excess_ci_high_pp=100 * hi, n_cells_with_random_floor=int(ok.sum())))
    with open(out / "v4_model_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # ---- paired differences against the trace model on shared (split, env) cells, seeds averaged
    paired = []
    for name, protocol, keep in sets[1:]:
        for m in models:
            if m == TRACE:
                continue
            diffs = defaultdict(list)
            for k, c in cells.items():
                t = (k[0], k[1], TRACE, k[3], protocol)
                if k[2] == m and k[4] == protocol and t in cells:
                    diffs[k[:2]].append(cells[t]["sr"] - c["sr"])
            keys = sorted(c for c in diffs if keep(c))
            if not keys:
                continue
            d = np.array([np.mean(diffs[c]) for c in keys])
            lo, hi = boot_ci(d, rng, a.boot)
            paired.append(dict(set=name, model=m, n_cells=len(keys), trace_minus_model_pp=100 * float(d.mean()),
                               ci_low_pp=100 * lo, ci_high_pp=100 * hi, wins=int((d > 0).sum()),
                               ties=int((d == 0).sum()), losses=int((d < 0).sum())))
    with open(out / "v4_paired_vs_trace.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired[0]))
        w.writeheader()
        w.writerows(paired)

    # ---- readable summary
    lines = [f"# v4 closed-loop summary ({a.root})", "",
             f"cells: {len(cells)} | informative official cells: {len(informative)} | AGR-evaluable cells: "
             f"{len(agr_ok)} | models: {len(models)} | seeds: {sorted({k[3] for k in cells})}", ""]
    seen = set()
    lines += ["## Environment coverage (floors = success of a policy that does not plan)", "",
              "| env | zero-action floor | random floor | trivial | active goals | AGR random floor |", "|---|---|---|---|---|---|"]
    for c in coverage:
        if c["env"] in seen:
            continue
        seen.add(c["env"])
        lines.append(f"| {c['env']} | {c['zero_floor']:.2f} | {c['random_floor']:.2f} | {'yes' if c['trivial'] else 'no'} | "
                     f"{'' if c['n_active_goals'] != c['n_active_goals'] else int(c['n_active_goals'])} | {c['agr_random_floor']:.2f} |")
    for name, _, _ in sets:
        rows = [r for r in summary if r["set"] == name]
        if not rows:
            continue
        lines += ["", f"## {name} ({rows[0]['n_cells']} cells per model)", "",
                  "| model | cells | any-step SR | final-state SR | excess over random [95% CI] (pp) |", "|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['model']} | {r['n_cells']} | {r['sr_any_step']:.3f} | {r['sr_final']:.3f} | "
                         f"{r['excess_over_random_pp']:+.1f} [{r['excess_ci_low_pp']:+.1f}, {r['excess_ci_high_pp']:+.1f}] |")
    for name, _, _ in sets[1:]:
        rows = [r for r in paired if r["set"] == name]
        if not rows:
            continue
        lines += ["", f"## Paired vs {TRACE}: {name}", "",
                  "| model | cells | trace - model (pp) [95% CI] | W/T/L |", "|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['model']} | {r['n_cells']} | {r['trace_minus_model_pp']:+.1f} "
                         f"[{r['ci_low_pp']:+.1f}, {r['ci_high_pp']:+.1f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
