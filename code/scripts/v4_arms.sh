#!/usr/bin/env bash
# v4 improvement arms (2026-11-27): fix the measured action-insensitivity
# bottleneck (probe: SNN rollouts rank the recorded action sequence at chance
# among 64 candidates; LeWM ranks it ~0.92-0.99). Six arms on generalist_16env,
# 40k steps, then AGR/plain evals + the action-discrimination probe.
#
#   v4_arms.sh            # trains + evals everything, then probes and summarizes
#   v4_arms.sh train      # only the training wave
#   v4_arms.sh eval       # only evals (idempotent; skips finished cells)
#   v4_arms.sh probe      # only the action-discrimination probe
set -u
PY=/home/lx/miniconda3/envs/snn/bin/python
ROOT=/data/lx/tmp/results/v4_arms
STEPS=40000
AGR_ENVS="cheetah,dog,hopper,humanoid,reacher,walker,tworoom,finger"
PLAIN_ENVS="pusht,tworoom,reacher,walker"
# arm name -> (history, trainer flags); the tag _h<history> is appended to the
# run dir. Trainer flags are injected by v4_run.EXTRA_TRAIN_FLAGS[arm].
ARMS=(
  "stjewm_spike_film 3"
  "stjewm_fusion_film 3"
  "stjewm_fusion_film_con 3"
  "stjewm_fusion_film_full 3"
  "stjewm_fusion_film_full 1"
  "stjewm_spike_only 3"
)
cd /home/lx/snn
mkdir -p "$ROOT"

train_arms () {
  local batch=0
  for spec in "${ARMS[@]}"; do
    set -- $spec; m=$1; h=$2
    local gpu=$((batch % 4))
    local dir="$ROOT/generalist_16env/${m}_h${h}/seed_0"
    rm -rf "$ROOT/generalist_16env/${m}_h${h}"
    setsid nohup env CUDA_VISIBLE_DEVICES=$gpu $PY -m code.scripts.v4_run train --model $m \
        --split generalist_16env --seed 0 --steps $STEPS --history $h --tag _h$h --root $ROOT \
        > "$ROOT/.train_${m}_h${h}.out" 2>&1 &
    batch=$((batch + 1))
  done
  echo "launched $batch detached trainings; progress: ls $ROOT/*/train_seed0.log"
}

eval_arms () {
  for spec in "${ARMS[@]}"; do
    set -- $spec; m=$1; h=$2
    CUDA_VISIBLE_DEVICES=0 $PY -m code.scripts.v4_run eval --model $m --tag _h$h --split generalist_16env \
        --seed 0 --grid e1 --envs $PLAIN_ENVS --episodes 50 --root $ROOT \
        > "$ROOT/.eval_${m}_h${h}_plain.out" 2>&1 &
    CUDA_VISIBLE_DEVICES=1 $PY -m code.scripts.v4_run eval --model $m --tag _h$h --split generalist_16env \
        --seed 0 --grid e1 --envs $AGR_ENVS --episodes 50 --active --root $ROOT \
        > "$ROOT/.eval_${m}_h${h}_agr.out" 2>&1 &
    wait
  done
  echo "ARMS EVAL DONE $(date +%T)"
}

probe_arms () {
  CUDA_VISIBLE_DEVICES=3 timeout 3000 $PY /tmp/lewm_check/qa_probe.py "$ROOT" \
      stjewm_spike_film_h3,stjewm_fusion_film_h3,stjewm_fusion_film_con_h3,stjewm_fusion_film_full_h3,stjewm_fusion_film_full_h1,stjewm_spike_only_h3 \
      pusht,tworoom,reacher 2>&1 | grep -av "Warning\|warn(" | tail -20
}

case "${1:-all}" in
  train) train_arms ;;
  eval)  eval_arms ;;
  probe) probe_arms ;;
  all)   train_arms; eval_arms; probe_arms; echo "ARMS ALL DONE $(date +%T)" ;;
esac
