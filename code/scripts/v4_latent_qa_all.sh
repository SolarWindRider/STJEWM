#!/usr/bin/env bash
# Latent-dynamics QA for every (model, split) of a v4 root, in parallel, one CSV part per job.
#
#   v4_latent_qa_all.sh <root> <out_csv> [workers] [splits...]
#
# Splits default to the ten v4 splits; (model, split) pairs without a final.pt are skipped, so the
# script can be re-run while the campaign is still training and then again after it finishes.
set -u
PY=/home/lx/miniconda3/envs/snn/bin/python
ROOT=${1:?root}; OUT=${2:?out csv}; P=${3:-12}; shift 3 2>/dev/null || shift $#
SEEDS=${SEEDS:-"0 1 2"}
SPLITS=${*:-"oodc_F1 oodc_F2 oodc_F3 oodc_F1F2 oodc_F1F3 oodc_F2F3 cross_benchmark_F1 cross_benchmark_F2 cross_benchmark_F3 generalist_16env"}
MODELS=$($PY -c "from code.scripts.v4_run import MODELS; print(' '.join(MODELS))")
PARTS=/tmp/v4_qa_parts
mkdir -p "$PARTS"; rm -f "$PARTS"/*.csv
cd /home/lx/snn
export QA_PY=$PY QA_ROOT=$ROOT QA_PARTS=$PARTS
n=$({ for split in $SPLITS; do
        for model in $MODELS; do
          for seed in $SEEDS; do
            [ -f "$ROOT/$split/$model/seed_$seed/final.pt" ] && echo "$split $model $seed"
          done
        done
      done; } | tee >(wc -l >&2) | xargs -P "$P" -L1 bash -c '
        split=$0; model=$1; seed=$2
        CUDA_VISIBLE_DEVICES=${GPU:-0} "$QA_PY" -m code.scripts.v4_latent_qa --root "$QA_ROOT" \
            --split "$split" --models "$model" --seed "$seed" --out "$QA_PARTS/${split}__${model}__s${seed}.csv" \
            > /dev/null 2>&1 || echo "[fail] $model $split seed$seed" >&2
      ' | grep -c .)
echo "QA failures: $n (workers $P)"
cat "$PARTS"/*.csv > "$OUT" 2>/dev/null || echo "no QA rows written"
echo "wrote $OUT ($(wc -l < "$OUT" 2>/dev/null) lines)"
