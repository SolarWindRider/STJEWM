#!/usr/bin/env bash
# v4-P3 factorial: action encoding (K=1 per-step vs K=5 ordered block) x neural
# timescale (short 0.5x / nominal / long 2x), 3 training seeds; plus nominal-
# timescale encoding ablations (mean_pool, shuffled; seed 0).
# Per-GPU sequential workers (1 job per GPU: SNN trainings are GPU-bound).
#   v4_p3_matrix.sh launch            # 20 trainings, 4 GPUs x 5 sequential jobs
#   v4_p3_matrix.sh eval              # per-arm AGR + plain evals (idempotent)
#   v4_p3_matrix.sh status
set -u
PY=/home/lx/miniconda3/envs/snn/bin/python
ROOT=/data/lx/tmp/results/p3_matrix
cd /home/lx/snn
mkdir -p "$ROOT/.logs"

case "${1:-launch}" in
  launch)
    python3 - "$ROOT" <<'EOF'
import os, subprocess, sys
root = sys.argv[1]
arms = []
for seed in (0, 1, 2):
    for arm in ("k1_nominal", "k1_short", "k1_long",
                "k5ord_nominal", "k5ord_short", "k5ord_long"):
        arms.append((arm, seed))
for arm in ("k5mean", "k5shuf"):
    arms.append((arm, 0))
FLAG = {
    "k1_nominal": [],
    "k1_short": ["--timescale-scale", "0.5"],
    "k1_long": ["--timescale-scale", "2.0"],
    "k5ord_nominal": ["--block-mode", "ordered", "--block-k", "5"],
    "k5ord_short": ["--block-mode", "ordered", "--block-k", "5", "--timescale-scale", "0.5"],
    "k5ord_long": ["--block-mode", "ordered", "--block-k", "5", "--timescale-scale", "2.0"],
    "k5mean": ["--block-mode", "mean_pool", "--block-k", "5"],
    "k5shuf": ["--block-mode", "shuffled", "--block-k", "5"],
}
PY = "/home/lx/miniconda3/envs/snn/bin/python"
jobs = [(i % 4, arm, seed) for i, (arm, seed) in enumerate(arms)]
per_gpu = {0: [], 1: [], 2: [], 3: []}
for gpu, arm, seed in jobs:
    per_gpu[gpu].append((arm, seed))
os.makedirs(f"{root}/.logs", exist_ok=True)
for gpu, lst in per_gpu.items():
    script = f"{root}/.worker_gpu{gpu}.sh"
    with open(script, "w") as fh:
        fh.write("#!/usr/bin/env bash\nset -u\ncd /home/lx/snn\n")
        for arm, seed in lst:
            flags = " ".join(FLAG[arm])
            tag = f"{arm}_s{seed}"
            fh.write(f"""echo "[gpu{gpu}] START {tag} $(date +%T)"
rm -rf {root}/generalist_16env/stjewm_k5ord_nominal{tag}
CUDA_VISIBLE_DEVICES={gpu} {PY} -m code.scripts.v4_run train --model stjewm_k5ord_nominal \\
    --split generalist_16env --seed {seed} --steps 40000 --tag {tag} --root {root} {flags} \\
    > {root}/.logs/{tag}.out 2>&1
rc=$?
echo "[gpu{gpu}] END rc=$rc {tag} $(date +%T)"
""")
        fh.write('echo "[gpu%d] GPU QUEUE DONE $(date +%T)"\n')
    os.chmod(script, 0o755)
    subprocess.Popen(f"setsid nohup bash {script} > {root}/.worker_gpu{gpu}.log 2>&1 &", shell=True)
print("launched", sum(len(v) for v in per_gpu.values()), "trainings on 4 GPUs")
EOF
    ;;
  eval)
    for arm in k1_nominal k1_short k1_long k5ord_nominal k5ord_short k5ord_long; do
      for seed in 0 1 2; do
        tag="${arm}_s${seed}"
        CUDA_VISIBLE_DEVICES=0 $PY -m code.scripts.v4_run eval \
          --model stjewm_k5ord_nominal --tag "$tag" --split generalist_16env --seed "$seed" \
          --grid e1 --envs pusht,tworoom,reacher,walker --episodes 50 --root "$ROOT" \
          > "$ROOT/.eval_${tag}_plain.out" 2>&1
        CUDA_VISIBLE_DEVICES=0 $PY -m code.scripts.v4_run eval \
          --model stjewm_k5ord_nominal --tag "$tag" --split generalist_16env --seed "$seed" \
          --grid e1 --envs cheetah,dog,hopper,humanoid,reacher,walker,tworoom --episodes 50 \
          --active --root "$ROOT" > "$ROOT/.eval_${tag}_agr.out" 2>&1
        echo "eval done: $tag"
      done
    done
    echo "P3 EVAL DONE $(date +%T)"
    ;;
  status)
    echo "final.pt: $(find "$ROOT" -name final.pt 2>/dev/null | wc -l)/20"
    echo "trainers alive: $(pgrep -fc 'code.train.train')"
    ;;
  *) echo "usage: $0 launch|eval|status" ;;
esac
