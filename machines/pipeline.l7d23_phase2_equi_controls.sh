#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2k): controls for P-ETF, to separate
# the equivariant processor from the transport on the mesh. Both use equi_hi_lam on G0
# and the P-G4 / P-ETF recipe (6 epochs with 1 step, 1 epoch with 4 steps):
#
#   P-EW   raster warp as P-G4 (--advect online), no transport blocks
#   P-E    no displacement, no warp, no transport blocks
#
# Both run in parallel, then 6-step test rollouts and analysis/score_phase2.py real next to
# p2-g0, p2-g4-ar4 and P-ETF.
#
# Code: neural-lam branch feat/equivariant-mp, loaded through PYTHONPATH (NEURAL_LAM_SRC).
# SMOKE=1: test the chain in minutes (5 batches, every 300th test start; smoke- prefix).
set -uo pipefail
cd "$(dirname "$0")/.."
SMOKE=${SMOKE:-0}
X=$([ "$SMOKE" = 1 ] && echo smoke- || true)
L=logs/l7d23_phase2
[ "$SMOKE" = 1 ] && L=$L/smoke
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
export PYTHONPATH=${NEURAL_LAM_SRC:-/home/has/repos/neural-lam-equivariant}
D=l7_domain23
G0=icon_tree123ext_${D}_hierarchical
declare -A ARCH=([p2-ew]="--advect online" [p2-e]="")
RUNS="p2-ew p2-e"
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

uv run python -c "import neural_lam, sys; sys.exit(0 if neural_lam.__file__.startswith('$PYTHONPATH') else 1)" \
  || fail "neural_lam is not loaded from $PYTHONPATH"
for r in $RUNS; do for m in $X$r $X$r-ar4; do
  [ -e saved_models/$m ] && fail "saved_models/$m exists"
done; done

COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport
  --model equi_hi_lam --processor_layers 2 --graph_names $G0 --equi_vector_dim 64"
TRAIN="--epochs 6 --ar_steps_train 1 --lr 0.001 --min_lr 0.00001 --val_interval 6
  --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
FINETUNE="--epochs 1 --ar_steps_train 4 --grad_checkpointing --lr 0.0001 --min_lr 0.0001
  --limit_val_batches 0 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
EVAL6="--eval test --n_example_pred 0 --ar_steps_eval 6 --val_steps_to_log 1 2 3 4 5 6"
SMOKE_ARGS=""
[ "$SMOKE" = 1 ] && SMOKE_ARGS="--limit_train_batches 5 --limit_val_batches 2 --eval_start_stride 300"
[ "$SMOKE" = 1 ] && TRAIN=${TRAIN/--epochs 6/--epochs 1}

run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON $SMOKE_ARGS --logger_run_name $name "$@" \
    > $log 2>&1
  ! failed $? $log
}

branch() {
  local r=$X$1 a=${ARCH[$1]} m
  step "train $r (6 epochs, 1 step)"
  run $r $L/train_$r.log $a $TRAIN || { step "FAILED: training $r (see $L/train_$r.log)"; return 1; }
  [ -f saved_models/$r/last.ckpt ] || { step "FAILED: $r wrote no last.ckpt"; return 1; }
  step "fine-tune $r-ar4 (1 epoch, 4 steps)"
  run $r-ar4 $L/train_$r-ar4.log $a $FINETUNE --load saved_models/$r/last.ckpt \
    || { step "FAILED: fine-tuning $r-ar4 (see $L/train_$r-ar4.log)"; return 1; }
  [ -f saved_models/$r-ar4/last.ckpt ] || { step "FAILED: $r-ar4 wrote no last.ckpt"; return 1; }
  for m in $r $r-ar4; do
    step "test evaluation, 6-step rollout: $m"
    run $m-test6 $L/eval_$m.log $a $EVAL6 --load saved_models/$m/last.ckpt \
      --save_eval_to_zarr_path $L/pred_$m.test6.zarr \
      || { step "FAILED: evaluation of $m (see $L/eval_$m.log)"; return 1; }
  done
  step "done $r"
}

pids=()
for r in $RUNS; do branch $r & pids+=($!); sleep 60; done
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail "a branch failed"

if [ "$SMOKE" = 0 ]; then
  step "scores"
  preds=""
  for r in p2-g0 p2-g4-ar4 p2-etf p2-etf-ar4 p2-ew p2-ew-ar4 p2-e p2-e-ar4; do
    preds="$preds $L/pred_$r.test6.zarr"
  done
  uv run python analysis/score_phase2.py real $preds --out $L/scores_real_equi_controls.csv \
    > $L/score_real_equi_controls.log 2>&1 || fail "scoring (see $L/score_real_equi_controls.log)"
fi
step "DONE"
