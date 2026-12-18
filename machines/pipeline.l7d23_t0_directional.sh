#!/bin/bash
# Phase 2 of docs/l7d23_next_experiments.md, after 2f: T0 with directional edge features.
#
#   T0-G0d  T0-G0 (hi_lam on G0, synthetic shift 3-9 km, 1 epoch with 1 step) with
#           --directional: every edge gets its projection on the known displacement
#           (along and across, in edge lengths, and |d| / edge length), embedded and
#           added to the edge representations of all edge sets.
#
# Then the 3-step test rollout on the synthetic test set and the T0 scores of
# analysis/score_phase2.py, next to T0-G0 from the first wave.
#
# SMOKE=1: test the chain in minutes (5 batches, every 300th test start; run names and
# logs prefixed with smoke-).
set -uo pipefail
cd "$(dirname "$0")/.."
SMOKE=${SMOKE:-0}
X=$([ "$SMOKE" = 1 ] && echo smoke- || true)
L=logs/l7d23_phase2
[ "$SMOKE" = 1 ] && L=$L/smoke
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
G0=icon_tree123ext_${D}_hierarchical
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

r=${X}t0-g0d
[ -e saved_models/$r ] && fail "saved_models/$r exists"

# as pipeline.l7d23_phase2_transport.sh
COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport"
# --mesh_aggr is not used by hi_lam (sum aggregation), kept as in T0-G0
A="--model hi_lam --processor_layers 2 --mesh_aggr mean --graph_names $G0 --directional"
T0="--synthetic_shift 3 9 --epochs 1 --ar_steps_train 1 --lr 0.001 --min_lr 0.00001
  --val_interval 1 --ar_steps_eval 3 --val_steps_to_log 1 2 3"
EVAL3="--eval test --n_example_pred 0 --ar_steps_eval 3 --val_steps_to_log 1 2 3"
SMOKE_ARGS=""
[ "$SMOKE" = 1 ] && SMOKE_ARGS="--limit_train_batches 5 --limit_val_batches 2 --eval_start_stride 300"

run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON $SMOKE_ARGS --logger_run_name $name "$@" \
    > $log 2>&1
  ! failed $? $log
}

step "train $r (synthetic shift, directional, 1 epoch)"
run $r $L/train_$r.log $A $T0 || fail "training $r (see $L/train_$r.log)"
[ -f saved_models/$r/last.ckpt ] || fail "$r wrote no last.ckpt"
step "test evaluation on the synthetic test set, 3-step rollout: $r"
run $r-test3 $L/eval_$r.log $A --synthetic_shift 3 9 $EVAL3 \
  --load saved_models/$r/last.ckpt --save_eval_to_zarr_path $L/pred_$r.test3.zarr \
  || fail "evaluation of $r (see $L/eval_$r.log)"
if [ "$SMOKE" = 0 ]; then
  step "T0 scores: t0-g0d next to t0-g0"
  uv run python analysis/score_phase2.py synthetic $L/pred_t0-g0.test3.zarr $L/pred_$r.test3.zarr \
    --out $L/scores_synthetic_directional.csv > $L/score_synthetic_directional.log 2>&1 \
    || fail "scores (see $L/score_synthetic_directional.log)"
fi
step "DONE"
