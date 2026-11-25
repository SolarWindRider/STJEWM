#!/usr/bin/env bash
# v4 campaign queue (2026-11-25): N workers per GPU pull jobs from one file.
#
#   v4_queue.sh start <steps> [workers_per_gpu] [extra v4_run-plan args...]
#   v4_queue.sh add  <plan args, incl. --steps>             # append jobs (e.g. more seeds)
#   v4_queue.sh status | stop
#
# Jobs are `v4_run` calls produced by `python -m code.scripts.v4_run plan`; every job is idempotent
# (existing final.pt / eval JSONs are skipped), so a stopped queue can simply be started again.
set -u
Q=/tmp/v4q/queue.txt; L=/tmp/v4q/.lock; D=/tmp/v4q/done.log; LOGS=/tmp/v4q/logs
PY=/home/lx/miniconda3/envs/snn/bin/python
cd /home/lx/snn

worker () {  # gpu id
  local gpu=$1 id=$2
  while true; do
    local job
    job=$(flock "$L" -c "head -n 1 '$Q' 2>/dev/null; sed -i '1d' '$Q' 2>/dev/null")
    [ -z "$job" ] && { echo "[worker$id] queue empty $(date +%T)"; break; }
    local name
    name=$(printf '%s' "$job" | md5sum | cut -c1-10)
    echo "[worker$id] START $job $(date +%T)" >> "$D"
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} \
      CUDA_VISIBLE_DEVICES=$gpu bash -c "$job" > "$LOGS/$name.log" 2>&1
    echo "[worker$id] END rc=$? log=$LOGS/$name.log $job $(date +%T)" >> "$D"
  done
}

case "${1:-}" in
  start)
    STEPS=$2; W=${3:-8}; shift 3 2>/dev/null || shift $#
    mkdir -p "$Q" "$LOGS" 2>/dev/null; [ -d "$Q" ] && rmdir "$Q" 2>/dev/null
    touch "$Q" "$D"
    $PY -m code.scripts.v4_run plan --steps "$STEPS" --root "${ROOT:-/data/lx/tmp/results/v4}" "$@" \
      | sed 's/$/ --wait 172800/' >> "$Q"
    echo "queued $(wc -l < "$Q") jobs; $W workers per GPU"
    for g in 0 1 2 3; do
      for w in $(seq 1 "$W"); do
        setsid nohup bash "$0" _worker "$g" "$g.$w" >/dev/null 2>&1 &
      done
    done
    ;;
  add)
    shift; mkdir -p "$LOGS"; touch "$Q"
    $PY -m code.scripts.v4_run plan --root "${ROOT:-/data/lx/tmp/results/v4}" "$@" \
      | sed 's/$/ --wait 172800/' >> "$Q"
    echo "queue length $(wc -l < "$Q")"
    ;;
  _worker) worker "$2" "$3" ;;
  status)
    echo "pending: $(wc -l < "$Q" 2>/dev/null || echo 0) | started: $(grep -c START "$D" 2>/dev/null || echo 0) | ended: $(grep -c END "$D" 2>/dev/null || echo 0) | workers: $(pgrep -fc "v4_queue.sh _worker")"
    grep -c "rc=[1-9]" "$D" 2>/dev/null | sed 's/^/non-zero rc: /'
    ;;
  stop) pkill -f "v4_queue.sh _worker"; sleep 1; pkill -f "code.scripts.v4_run"; pkill -f "code.train.train --multi-env-spec configs/v4"; pkill -f "code.eval.closed_loop"; echo stopped ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
