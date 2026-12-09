"""v5 observability/matching training-matrix launcher (Task 2 + Task 3 arms).

Arms (split = cross_benchmark_F1; 40k steps, batch 128, seeds 0/1/2):

  o2_{spike|lewm|gru}      qpos-only, history_size=4
  o3_{...}                 qpos-only, history_size=8
  o4_{...}                 qpos+qvel privileged obs, history=1 (o4 datasets)
  lewm_k1                  LeWM stride=1 (per-step actions)
  snn_k5ord                STJEWM spike_only + ordered block K=5
  gru192                   GRU hidden 192 (latent-dim matched)

Usage:
  python -m code.scripts.v5_matrix specs            # write per-(arm,env) spec JSONs
  python -m code.scripts.v5_matrix list
  python -m code.scripts.v5_matrix launch --gpus 0,1,2,3 [--skip-o4]
  python -m code.scripts.v5_matrix run-one --arm o2_spike --seed 0 --env cheetah
  python -m code.scripts.v5_matrix status
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, "/home/lx/snn")
REPO = Path("/home/lx/snn")
PY = sys.executable
ROOT = Path("/data/lx/tmp/results/v5_matrix")
F1 = "cross_benchmark_F1"
SPEC_DIR = REPO / "configs" / "v5"

BASE = {s["env_id"]: s for s in
        json.load(open(REPO / "configs/v4/cross_benchmark_F1.json"))["specs"]
        if s["env_id"] in ("reacher", "cheetah", "hopper")}

MODELS = {"spike": ("stjewm", "spike_only", 4),
          "lewm": ("lewm_baseline", None, None),
          "gru": ("gru_baseline", "hidden_leak", 2)}

ARMS = {}
for m in MODELS:
    ARMS[f"o2_{m}"] = dict(model=m, hist=4, o4=False, extra=[])
    ARMS[f"o3_{m}"] = dict(model=m, hist=8, o4=False, extra=[])
    ARMS[f"o4_{m}"] = dict(model=m, hist=1, o4=True, extra=[])
ARMS["lewm_k1"] = dict(model="lewm", hist=1, o4=False, extra=["--lewm-stride", "1"])
ARMS["snn_k5ord"] = dict(model="spike", hist=1, o4=False,
                         extra=["--block-mode", "ordered", "--block-k", "5"])
ARMS["gru192"] = dict(model="gru", hist=1, o4=False, extra=["--hidden-dim", "192"])
ARMS["snn_acthead"] = dict(model="spike", hist=1, o4=False, extra=["--act-at-head"])
# single-env O1 matched-training baselines (fair comparison vs o2/o3/o4 single-env arms)
for m in MODELS:
    ARMS[f"o1s_{m}"] = dict(model=m, hist=1, o4=False, extra=[])

ENVS = ("reacher", "cheetah", "hopper")


def spec_for(arm, env_id) -> Path:
    cfg = ARMS[arm]
    entry = dict(BASE[env_id])
    entry["history_size"] = cfg["hist"]
    if cfg["o4"]:
        entry["path"] = f"data/dm_control/o4/{env_id}_250k_qvel.npz"
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    f = SPEC_DIR / f"{arm}_{env_id}.json"
    json.dump([entry], open(f, "w"), indent=1)
    return f


def jobs(seeds):
    out = []
    for arm in ARMS:
        for seed in seeds:
            for env in ENVS:
                out.append((arm, seed, env))
    return out


def run_one(arm, seed, env):
    cfg = ARMS[arm]
    model, readout, n_layers = MODELS[cfg["model"]]
    spec = spec_for(arm, env)
    out = ROOT / F1 / f"{arm}_{env}_s{seed}" / f"seed_{seed}"
    if (out / "final.pt").exists():
        print(f"[skip] {out}/final.pt exists")
        return 0
    cmd = [PY, "-u", "-m", "code.train.train",
           "--multi-env-spec", str(spec),
           "--pad-obs-to", "128", "--action-dim", "56",
           "--seed", str(seed), "--steps", "40000", "--batch", "128",
           "--out", str(out)]
    if model == "stjewm":
        cmd += ["--model", "stjewm", "--readout-mode", readout, "--n-layers", str(n_layers)]
    else:
        cmd += ["--model", model]
    cmd += ["--embed-dim", "192", "--image-size", "0"]
    cmd += cfg["extra"]
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[train] {arm} {env} s{seed} -> {out}", flush=True)
    rc = subprocess.call(cmd, cwd=REPO)
    print(f"[done] rc={rc} {arm} {env} s{seed}", flush=True)
    return rc


def launch(gpus, seeds, skip_o4):
    ROOT.mkdir(parents=True, exist_ok=True)
    jobs_list = [f"{arm}|{seed}|{env}" for arm, seed, env in jobs(seeds)
                 if not (skip_o4 and ARMS[arm]["o4"])]
    queue = ROOT / ".queue.txt"
    queue.write_text("\n".join(jobs_list))
    for g in gpus.split(","):
        worker = ROOT / f".worker_gpu{g}.sh"
        worker.write_text(f"""#!/bin/bash
cd {REPO}
while true; do
  JOB=$(flock {queue} bash -c "head -1 {queue} && sed -i '1d' {queue}")
  [ -z "$JOB" ] && break
  IFS='|' read -r ARM SEED ENV <<< "$JOB"
  echo "[gpu{g}] START $ARM $ENV s$SEED $(date +%T)" >> {ROOT}/.worker_gpu{g}.log
  CUDA_VISIBLE_DEVICES={g} {PY} -u -m code.scripts.v5_matrix run-one --arm "$ARM" --seed "$SEED" --env "$ENV" >> {ROOT}/.worker_gpu{g}.log 2>&1
done
echo "[gpu{g}] WORKER EXIT $(date +%T)" >> {ROOT}/.worker_gpu{g}.log
""")
        worker.chmod(0o755)
        subprocess.Popen(["setsid", "bash", str(worker)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                         start_new_session=True)
    print(f"queued {len(jobs_list)} trainings; workers on GPUs {gpus}")


def status(seeds):
    total = done = 0
    for arm, seed, env in jobs(seeds):
        total += 1
        if (ROOT / F1 / f"{arm}_{env}_s{seed}" / f"seed_{seed}" / "final.pt").exists():
            done += 1
    print(f"final.pt: {done}/{total}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["specs", "list", "launch", "run-one", "status"])
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--skip-o4", action="store_true")
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    p.add_argument("--env")
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.cmd == "specs":
        for arm in ARMS:
            for env in ("reacher", "cheetah", "hopper"):
                spec_for(arm, env)
        print(f"specs written to {SPEC_DIR}")
    elif a.cmd == "list":
        for arm, seed, env in jobs(seeds):
            print(arm, seed, env)
        print(f"total: {len(jobs(seeds))}")
    elif a.cmd == "launch":
        launch(a.gpus, seeds, a.skip_o4)
    elif a.cmd == "run-one":
        rc = run_one(a.arm, a.seed, a.env)
        sys.exit(rc)
    elif a.cmd == "status":
        status(seeds)


if __name__ == "__main__":
    main()
