#!/bin/bash
# Fine-tune the extended-graph hi_lam model of l7_domain23 (l7d23-icon-ext, trained with
# 1-step unrolling) with longer unrolling: 2 -> 4 -> 6 -> 8 steps, one epoch each, each
# stage loading the weights of the previous one, no validation in between. Then a test
# evaluation with a 10-step rollout of the final and of the original model.
# Each step logs a "STEP ..." line; the pipeline stops at the first failure.
#
# Measured on domain23 (batch size 1, H100 96 GB): without gradient checkpointing about
# 10 GB + 9 GB per unrolled step and 0.27 s per step and batch; 8 steps need about 85 GB.
# If a stage runs out of memory it is retried with --grad_checkpointing (19 GB, ~1.7x slower).
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/l7d23_unroll  # logs and test predictions (gitignored)
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
BASE=l7d23-icon-ext
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
# neural-lam's @logger.catch exits 0 on errors: check the log as well
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

# --eval_init_times without values: the default (0, 12) subsetting needs hourly data
COMMON="--config_paths data/experiment/config/config.$D.yaml
  --graph_names icon_tree123ext_${D}_hierarchical --graph_dir data/graph
  --model hi_lam --hidden_dim 200 --hidden_dim_grid 200 --processor_layers 2 --mesh_aggr mean
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-graph-boundary-test"
# one epoch per stage: the scheduler steps every 700 batches with T_max=epochs, so
# lr == min_lr keeps the cosine part flat (the built-in linear warm-up still applies)
FINETUNE="--epochs 1 --lr 0.0001 --min_lr 0.0001 --limit_val_batches 0
  --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
EVAL="--eval test --n_example_pred 0 --ar_steps_eval 10 --val_steps_to_log 1 2 3 4 5 6 7 8 9 10"

prev=saved_models/$BASE/last.ckpt
[ -f $prev ] || fail "missing $prev"
for k in 2 4 6 8; do
  run=l7d23-icon-ext-unroll$k
  step "fine-tune with $k unrolled steps -> saved_models/$run"
  uv run python -m neural_lam.train_model $COMMON $FINETUNE --ar_steps_train $k \
    --load $prev --logger_run_name $run > $L/train_ar$k.log 2>&1
  if failed $? $L/train_ar$k.log; then
    grep -q "OutOfMemory" $L/train_ar$k.log || fail "stage $k (see $L/train_ar$k.log)"
    step "out of memory, retrying stage $k with gradient checkpointing"
    mv $L/train_ar$k.log $L/train_ar$k.oom.log
    uv run python -m neural_lam.train_model $COMMON $FINETUNE --ar_steps_train $k --grad_checkpointing \
      --load $prev --logger_run_name $run > $L/train_ar$k.log 2>&1
    failed $? $L/train_ar$k.log && fail "stage $k with gradient checkpointing (see $L/train_ar$k.log)"
  fi
  prev=saved_models/$run/last.ckpt
  [ -f $prev ] || fail "stage $k wrote no $prev"
done

for m in l7d23-icon-ext-unroll8 $BASE; do
  step "test evaluation, 10-step rollout: $m"
  uv run python -m neural_lam.train_model $COMMON $EVAL --load saved_models/$m/last.ckpt \
    --logger_run_name $m-test10 --save_eval_to_zarr_path $L/pred_$m.test10.zarr > $L/eval_$m.log 2>&1
  failed $? $L/eval_$m.log && fail "evaluation of $m (see $L/eval_$m.log)"
done
step "DONE"
