"""v4 redo (2026-11-25): one entry point for training and closed-loop evaluation of the 13 models.

What changed since the audited generation (audit v9) and why:
  * budget   -- optimizer steps at batch 128 over configs/v4 (100k windows per environment), for
                every model the same; the old runs took 5,000 steps at batch 32 over 2k-10k windows.
  * LeWM     -- the published architecture (code/lewm_baseline.py); lr 5e-5 as in the paper.
  * protocol -- code/eval/closed_loop.py: standardised CEM proposals, any-time success, init states
                restored with their velocities, action blocks for models that need them.

Training recipes are the per-model architecture flags of the previous generation (layers etc.).

    python -m code.scripts.v4_run train --model stjewm_trace_only --split oodc_F1 --seed 0 --steps 40000
    python -m code.scripts.v4_run eval  --model stjewm_trace_only --split oodc_F1 --seed 0 --grid e1
    python -m code.scripts.v4_run eval  --split oodc_F1 --grid e1 --floors          # random / zero floors
    python -m code.scripts.v4_run plan  --steps 40000                                   # list every job
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/lx/snn")
PY = sys.executable
DEFAULT_ROOT = "/data/lx/tmp/results/v4"
SPLITS = ["oodc_F1", "oodc_F2", "oodc_F3", "oodc_F1F2", "oodc_F1F3", "oodc_F2F3",
          "cross_benchmark_F1", "cross_benchmark_F2", "cross_benchmark_F3", "generalist_16env"]

SPEC_DIR = {1: "v4", 3: "v4_h3"}       # training specs by supervised context length (frames per window)

# functional name -> (trainer --model, STJEWM readout, --n-layers)
MODELS = {
    "stjewm_trace_only": ("stjewm", "trace_only", 4),
    "stjewm_spike_only": ("stjewm", "spike_only", 4),
    "stjewm_rate_only": ("stjewm", "rate_only", 4),
    "stjewm_membrane_readout": ("stjewm", "membrane_readout", 4),
    "stjewm_no_trace": ("stjewm", "no_trace", 4),
    "stjewm_hidden_leak": ("stjewm", "hidden_leak", 4),
    "alif_timecell_baseline": ("alif_timecell_baseline", "hidden_leak", 2),
    "lif_transformer_baseline": ("lif_transformer_baseline", "hidden_leak", 3),
    "stacked_lif_trace": ("stacked_lif_trace", "hidden_leak", 8),
    "stacked_lif_free": ("stacked_lif_free", "hidden_leak", 8),
    "gru_baseline": ("gru_baseline", "hidden_leak", 2),
    "mlp_baseline": ("mlp_baseline", "hidden_leak", 12),
    "lewm_baseline": ("lewm_baseline", None, None),
    # v4 improvement arms (2026-11-27): fix the measured action-insensitivity
    # bottleneck (probe: SNN rollouts rank the recorded action sequence at
    # chance among candidates; LeWM ranks it ~0.92-0.99).
    "stjewm_spike_film": ("stjewm", "spike_only", 4),
    "stjewm_fusion_film": ("stjewm", "fusion", 4),
    "stjewm_fusion_film_con": ("stjewm", "fusion", 4),
    "stjewm_fusion_film_full": ("stjewm", "fusion", 4),
    # v4-P3 arms (2026-11-27): action block x neural timescale factorial
    "stjewm_k1_short": ("stjewm", "spike_only", 4),
    "stjewm_k1_nominal": ("stjewm", "spike_only", 4),
    "stjewm_k1_long": ("stjewm", "spike_only", 4),
    "stjewm_k5ord_short": ("stjewm", "spike_only", 4),
    "stjewm_k5ord_nominal": ("stjewm", "spike_only", 4),
    "stjewm_k5ord_long": ("stjewm", "spike_only", 4),
    "stjewm_k5mean": ("stjewm", "spike_only", 4),
    "stjewm_k5shuf": ("stjewm", "spike_only", 4),
}

# per-arm trainer flags appended verbatim by train_cmd
EXTRA_TRAIN_FLAGS = {
    "stjewm_spike_film": ["--action-film"],
    "stjewm_fusion_film": ["--action-film"],
    "stjewm_fusion_film_con": ["--action-film", "--lambda-act-contrast", "0.5"],
    "stjewm_fusion_film_full": ["--action-film", "--lambda-act-contrast", "0.5",
                                "--lambda-rollout", "0.3", "--rollout-k", "5"],
    "stjewm_k1_short": ["--timescale-scale", "0.5"],
    "stjewm_k1_nominal": [],
    "stjewm_k1_long": ["--timescale-scale", "2.0"],
    "stjewm_k5ord_short": ["--block-mode", "ordered", "--block-k", "5", "--timescale-scale", "0.5"],
    "stjewm_k5ord_nominal": ["--block-mode", "ordered", "--block-k", "5"],
    "stjewm_k5ord_long": ["--block-mode", "ordered", "--block-k", "5", "--timescale-scale", "2.0"],
    "stjewm_k5mean": ["--block-mode", "mean_pool", "--block-k", "5"],
    "stjewm_k5shuf": ["--block-mode", "shuffled", "--block-k", "5"],
}

# Evaluation cells of the previous generation, verbatim: (closed-loop env, CEM iterations).
_CHEETAH, _MAZE = "cheetah", "delayed_t_maze"
_COMMON_STATE = ["cartpole", "pendulum", "finger", "ball_in_cup", _CHEETAH, "walker", "humanoid",
                 "humanoid_cmu", "hopper", "quadruped", "dog"]
E1 = {
    "oodc_F1": ["cartpole", "pendulum", "finger", "ball_in_cup", _CHEETAH],
    "oodc_F2": ["walker", "humanoid", "humanoid_cmu", "hopper", "quadruped", "dog"],
    "oodc_F3": [_MAZE, "cheetah_qpos_masked"],
    "oodc_F1F2": _COMMON_STATE,
    "oodc_F1F3": ["cartpole", "pendulum", "finger", "ball_in_cup", _CHEETAH, _MAZE, "cheetah_qpos_masked"],
    "oodc_F2F3": ["walker", "humanoid", "humanoid_cmu", "hopper", "quadruped", "dog", _MAZE,
                  "cheetah_qpos_masked"],
    "cross_benchmark_F1": _COMMON_STATE + ["fish", "stacker", "reacher", "tworoom"],
    "cross_benchmark_F2": _COMMON_STATE + ["fish", "stacker", "reacher", "pusht"],
    "cross_benchmark_F3": _COMMON_STATE + ["fish", "stacker", "pusht", "tworoom"],
    "generalist_16env": _COMMON_STATE + ["fish", "stacker", "reacher", "pusht", "tworoom"],
}
E4 = {  # held-out cells; oodc_F3 / oodc_F2F3 models were also trained on cheetah (spec leak), so it is excluded
    "oodc_F1": ["walker", "humanoid", "humanoid_cmu", "hopper", "quadruped", "dog", _MAZE, "cheetah_qpos_masked"],
    "oodc_F2": ["cartpole", "pendulum", "finger", "ball_in_cup", _CHEETAH, _MAZE, "cheetah_qpos_masked"],
    "oodc_F3": ["cartpole", "pendulum", "finger", "ball_in_cup", "walker", "humanoid", "humanoid_cmu",
                "hopper", "quadruped", "dog"],
    "oodc_F1F2": [_MAZE, "cheetah_qpos_masked"],
    "oodc_F1F3": ["walker", "humanoid", "humanoid_cmu", "hopper", "quadruped", "dog"],
    "oodc_F2F3": ["cartpole", "pendulum", "finger", "ball_in_cup"],
    "cross_benchmark_F1": ["pusht"],
    "cross_benchmark_F2": ["tworoom"],
    "cross_benchmark_F3": ["reacher"],
    "generalist_16env": [],
}
GRIDS = {"e1": E1, "e4": E4}
# closed-loop env -> (config env_id whose data file is used, extra CLI flags)
ENV_SOURCE = {"cartpole": "cartpole_2d", "pendulum": "pendulum_2d", "humanoid_cmu": "humanoid_CMU",
              "cheetah_qpos_masked": "cheetah"}
EVAL_FLAGS = ["--split", "in_dist", "--n-episodes", "50", "--n-seeds", "1", "--horizon", "25",
              "--eval-budget", "50", "--history-size", "1", "--cem-samples", "300", "--cem-elites", "30",
              "--goal-offset", "25", "--pad-obs-eval", "128", "--action-dim-eval", "56"]
FLOOR_MODEL = "gru_baseline"       # floors replace CEM.plan: they depend on no model


def run_dir(root, split, model, seed):
    return Path(root) / split / model / f"seed_{seed}"


def spec_path(split: str, env_id: str) -> str:
    """Data path of one env_id: the split's config if it trains the env, else any v4 config
    (held-out E4 cells evaluate the env with the data of the splits that train it)."""
    for cfg in sorted((REPO / "configs" / "v4").glob("*.json")):
        raw = json.loads(cfg.read_text())
        for entry in (raw["specs"] if isinstance(raw, dict) else raw):
            if entry["env_id"] == env_id:
                return entry["path"]
    raise KeyError(f"{env_id} is not in any configs/v4/*.json")


def train_cmd(model, split, seed, steps, root=DEFAULT_ROOT, batch=128, history=1, extra=(), tag="",
              save_every=0):
    kind, readout, n_layers = MODELS[model]
    out = run_dir(root, split, model + tag, seed)
    cmd = [PY, "-u", "-m", "code.train.train", "--model", kind,
           "--multi-env-spec", f"configs/{SPEC_DIR[history]}/{split}.json", "--pad-obs-to", "128", "--action-dim", "56",
           "--steps", str(steps), "--batch", str(batch), "--no-amp",
           "--history-size", str(history), "--goal-offset", "25", "--seed", str(seed),
           "--save-every", str(save_every), "--log-every", "500", "--out", str(out),
           *EXTRA_TRAIN_FLAGS.get(model, ()), *extra]
    if kind != "lewm_baseline":
        cmd += ["--embed-dim", "192", "--image-size", "0", "--n-layers", str(n_layers), "--readout-mode", readout]
    return cmd, out


def eval_cmd(ckpt, split, env, out, device="cuda:0", episodes=50, active=False, root=DEFAULT_ROOT):
    base = ENV_SOURCE.get(env, env)
    # masked cheetah shares cheetah's data; the closed-loop env name carries the condition
    cmd = [PY, "-u", "-m", "code.eval.closed_loop", "--env", env, "--ckpt", str(ckpt),
           "--data", str(REPO / spec_path(split, base)), "--out", str(out), "--device", device,
           *EVAL_FLAGS, "--n-episodes", str(episodes),
           "--cem-iters", "30" if env == "pusht" else "10"]
    if active:
        cmd += ["--active-goal-disp", "2", "--active-goal-cache", str(Path(root) / "_agr_cache")]
    return cmd


def cells(grid, split):
    return GRIDS[grid][split]



def wait_for(cond, seconds):
    """Block until cond() holds; False if it still does not after `seconds` (0: do not wait)."""
    deadline = time.time() + seconds
    while not cond():
        if time.time() >= deadline:
            return False
        time.sleep(30)
    return True

def cmd_train(a):
    extra = []
    if getattr(a, "block_mode", None):
        extra += ["--block-mode", a.block_mode]
    if getattr(a, "block_k", None) is not None:
        extra += ["--block-k", str(a.block_k)]
    if getattr(a, "timescale_scale", None) is not None:
        extra += ["--timescale-scale", str(a.timescale_scale)]
    cmd, out = train_cmd(a.model, a.split, a.seed, a.steps, a.root, a.batch, a.history, tag=a.tag,
                         save_every=a.save_every, extra=tuple(extra))
    if (out / "final.pt").exists() and not a.force:
        print(f"[skip] {out}/final.pt exists")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f"train_seed{a.seed}.log", "w") as fh:
        rc = subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[train] {a.model} {a.split} seed{a.seed} steps={a.steps} rc={rc} -> {out}", flush=True)
    return rc


def cmd_eval(a):
    ckpt = run_dir(a.root, a.split, a.model + a.tag, a.seed) / a.ckpt
    if not wait_for(ckpt.exists, a.wait):          # in a queue the training job may still be running
        print(f"[fail] missing {ckpt}")
        return 1
    tag = ("_active" if a.active else "") + ("" if a.ckpt == "final.pt" else f"__{Path(a.ckpt).stem}")
    envs = a.envs.split(",") if a.envs else cells(a.grid, a.split)
    rc_all, done = 0, 0
    for env in envs:
        out = ckpt.parent / f"eval_{env}{tag}.json"
        if out.exists() and not a.force:
            done += 1
            continue
        na = out.with_name(out.name[:-len(".json")] + ".agr_na.json")
        if a.active and na.exists() and not a.force:
            print(f"[agr-na] {a.split} {env}: cached ({na.read_text().strip()})", flush=True)
            continue
        log = out.with_suffix(".log")
        too_few = r"only (\d+) active-motion goals available"

        def run_eval(episodes):
            with open(log, "w") as fh:
                return subprocess.call(eval_cmd(ckpt, a.split, env, out, a.device, episodes, a.active, a.root),
                                       cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)

        rc = run_eval(a.episodes)
        text = log.read_text(errors="ignore")
        n_goals = re.search(too_few, text) if a.active else None
        if n_goals and int(n_goals.group(1)) >= a.min_active:  # fewer goals than episodes: evaluate all of them
            rc = run_eval(int(n_goals.group(1)))
            text = log.read_text(errors="ignore")
            n_goals = re.search(too_few, text) if rc else None
        if n_goals or (a.active and rc != 0 and "no scalar success tolerance" in text):
            # too few active goals, or the environment has no scalar tolerance: not evaluable under AGR
            n = int(n_goals.group(1)) if n_goals else 0
            reason = f"{n} active goals < {a.min_active}" if n_goals else "no scalar success tolerance"
            out.with_name(out.name[:-len(".json")] + ".agr_na.json").write_text(
                json.dumps({"n_qualifying": n, "reason": reason}))
            print(f"[agr-na] {a.split} {env}: {reason}", flush=True)
            continue
        if rc != 0:
            rc_all = rc
            tail = text.strip().splitlines()[-1:]
            print(f"[eval-fail] {a.model} {a.split} {env} rc={rc}: {tail}", flush=True)
        else:
            done += 1
            d = json.loads(out.read_text())
            print(f"[eval] {a.split} {a.model} seed{a.seed} {env}{tag}: any-step SR {d['success_rate_env']:.3f} "
                  f"(final {d['success_rate_env_final']:.3f}, n={d['n_episodes']})", flush=True)
    return rc_all


def cmd_floors(a):
    """Random and zero-action references on the same cells (they do not depend on the model)."""
    ref = run_dir(a.root, a.split, FLOOR_MODEL, 0) / "final.pt"
    if not ref.exists():                       # any checkpoint of the split gives the CEM its shapes
        if not wait_for(lambda: sorted((Path(a.root) / a.split).glob("*/seed_0/final.pt")), a.wait):
            print(f"[fail] floors need one trained checkpoint under {a.root}/{a.split}")
            return 1
        ref = sorted((Path(a.root) / a.split).glob("*/seed_0/final.pt"))[0]
    envs = a.envs.split(",") if a.envs else sorted(set(cells("e1", a.split)) | set(cells("e4", a.split)))
    out_root = Path(a.root) / "_floors"
    out_root.mkdir(parents=True, exist_ok=True)
    rc_all = 0
    for mode in ("random", "zero"):
        extra = ["--repeats", str(a.repeats)] if mode == "random" else []
        active = ["--active-goal-disp", "2", "--active-goal-cache", str(Path(a.root) / "_agr_cache")] if a.active else []
        with open(out_root / f"{mode}_{a.split}{'_active' if a.active else ''}.log", "a") as fh:
            rc = subprocess.call([PY, "-u", "-m", "code.scripts.extra_closed_loop_evals", "--mode", mode,
                                  "--spec", f"configs/v4/{a.split}.json", "--ckpt", str(ref),
                                  "--out-root", str(out_root), "--device", a.device,
                                  "--n-episodes", str(a.episodes), "--envs", ",".join(envs), *extra, *active],
                                 cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        rc_all = rc_all or rc
        print(f"[floors] {a.split} {mode}{' active' if a.active else ''} rc={rc} -> {out_root}", flush=True)
    return rc_all


def cmd_plan(a):
    """Training jobs, then the floors, then the evaluations (official-style and active-goal), one line each."""
    def run(*job):
        print(" ".join([PY, "-m", "code.scripts.v4_run", *job, "--root", a.root]))

    for seed in a.seeds:
        for split in a.splits:
            for model in MODELS:
                run("train", "--model", model, "--split", split, "--seed", str(seed), "--steps", str(a.steps))
    for split in a.splits:  # floors first: the active-goal pass also records which cells are evaluable
        for active in ([], ["--active"]):
            run("eval", "--split", split, "--grid", "e1", "--floors", *active)
    for seed in a.seeds:
        for split in a.splits:
            for model in MODELS:
                for grid in ("e1", "e4"):
                    for active in ([], ["--active"]):
                        run("eval", "--model", model, "--split", split, "--seed", str(seed), "--grid", grid, *active)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "eval", "plan"])
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--splits", nargs="*", default=SPLITS, help="plan: splits to schedule")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", nargs="*", type=int, default=[0], help="plan: training seeds to schedule")
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--history", type=int, default=1,
                   help="training only: context frames supervised per window (non-LeWM); the planner always "
                        "starts from one observed frame (official history_len)")
    p.add_argument("--save-every", type=int, default=0, help="trainer --save-every (intermediate checkpoints)")
    p.add_argument("--ckpt", default="final.pt", help="checkpoint file to evaluate (e.g. step20000.pt)")
    p.add_argument("--grid", choices=list(GRIDS), default="e1")
    p.add_argument("--envs", default=None, help="comma-separated closed-loop envs (default: the whole grid)")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--repeats", type=int, default=10, help="random floor: independent repeats per cell")
    p.add_argument("--floors", action="store_true", help="eval: run the random / zero references instead")
    p.add_argument("--active", action="store_true", help="restrict to active-motion goals (AGR)")
    p.add_argument("--min-active", type=int, default=20,
                   help="AGR cells with at least this many qualifying goals are evaluated on all of them")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--force", action="store_true")
    p.add_argument("--wait", type=int, default=0,
                   help="seconds to wait for a checkpoint that another queue job is still training")
    p.add_argument("--tag", default="", help="suffix of the run directory for protocol variants (e.g. _h3)")
    p.add_argument("--block-mode", default=None,
                   choices=["per_step", "ordered", "mean_pool", "shuffled", "pulse", "hold"],
                   help="train: STJEWM action temporal encoding (v4-P3)")
    p.add_argument("--block-k", type=int, default=None, help="train: STJEWM action block length")
    p.add_argument("--timescale-scale", type=float, default=None,
                   help="train: STJEWM neural timescale scale (0.5/1.0/2.0)")
    a = p.parse_args(argv)
    if a.command != "plan":
        if a.split is None:
            p.error("--split is required")
        if a.command != "eval" and a.model is None:
            p.error("--model is required")
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.command == "train":
        return cmd_train(a)
    if a.command == "eval":
        return cmd_floors(a) if a.floors else cmd_eval(a)
    cmd_plan(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
