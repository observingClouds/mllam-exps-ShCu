#!/bin/bash
# Continue the multi-scale fair-CRPS ensemble of l7_domain23 (l7d23-icon-ext-fcrps-ens4-tiles2-8,
# pipeline.l7d23_fair_crps_tiles.sh), which still has too much grid-cell variance and noise
# that grows over the rollout:
#  1. loss with tiles of 1, 2, 4 and 8 km and half weight on the grid-cell term, 1 step,
#     4 members, 2 epochs                                    -> l7d23-fcrps-ms
#  2. the same loss on 2-step rollouts, 2 members, 1 epoch  -> l7d23-fcrps-ms-ar2
#  3. the same loss on 4-step rollouts, 2 members, 1 epoch  -> l7d23-fcrps-ms-ar4
# each stage loading the weights of the previous one. Then a 10-step test rollout of 4
# members (one --seed each, every 18th forecast start) of stage 1 and of stage 3.
# If a stage runs out of memory it is retried with --grad_checkpointing.
# Each step logs a "STEP ..." line; the pipeline stops at the first failure.
#
# Memory (H100 96 GB, batch size 1): about 10 GB + 9-10 GB per member and unrolled step,
# so 4 members x 1 step ~48 GB, 2 x 2 ~48 GB, 2 x 4 ~85 GB.
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/l7d23_fair_crps_ms_unroll  # logs and test predictions (gitignored)
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
START=saved_models/l7d23-icon-ext-fcrps-ens4-tiles2-8/last.ckpt
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
# check the log as well: older neural-lam versions exit 0 on errors
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

# settings of l7d23-icon-ext; --eval_init_times without values: the default (0, 12)
# subsetting needs hourly data
COMMON="--config_paths data/experiment/config/config.$D.yaml
  --graph_names icon_tree123ext_${D}_hierarchical --graph_dir data/graph
  --model hi_lam --hidden_dim 200 --hidden_dim_grid 200 --processor_layers 2 --mesh_aggr mean
  --precision bf16-mixed --batch_size 1 --num_workers 4
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --noise_dim 16 --noise_levels 1 2
  --logger mlflow --logger-project l7-graph-boundary-test"
# lr == min_lr: the scheduler steps every 700 batches with T_max=epochs, so a short
# run would otherwise oscillate between lr and min_lr
LOSS="--loss fair_crps --crps_tile_km 1 2 4 8 --crps_cell_weight 0.5"
TRAIN="$LOSS --lr 0.0001 --min_lr 0.0001 --seed 11 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
EVAL="--eval test --n_example_pred 0 --ar_steps_eval 10 --val_steps_to_log 1 2 3 4 5 6 7 8 9 10
  --eval_start_stride 18"

# stage <run> <options>: train from $prev, retry with gradient checkpointing on OOM
stage() {
  local run=$1; shift
  [ -e saved_models/$run ] && fail "saved_models/$run exists"
  step "fine-tune -> saved_models/$run ($*)"
  uv run python -m neural_lam.train_model $COMMON $TRAIN "$@" --load $prev \
    --logger_run_name $run > $L/train_$run.log 2>&1
  if failed $? $L/train_$run.log; then
    grep -q "OutOfMemory" $L/train_$run.log || fail "$run (see $L/train_$run.log)"
    step "out of memory, retrying $run with gradient checkpointing"
    mv $L/train_$run.log $L/train_$run.oom.log
    rm -rf saved_models/$run
    uv run python -m neural_lam.train_model $COMMON $TRAIN "$@" --grad_checkpointing --load $prev \
      --logger_run_name $run > $L/train_$run.log 2>&1
    failed $? $L/train_$run.log && fail "$run with gradient checkpointing (see $L/train_$run.log)"
  fi
  prev=saved_models/$run/last.ckpt
  [ -f $prev ] || fail "$run wrote no $prev"
}

evaluate() {
  local run=$1
  for seed in 1 2 3 4; do
    step "test evaluation, 10-step rollout, $run member seed $seed"
    uv run python -m neural_lam.train_model $COMMON $EVAL --seed $seed --load saved_models/$run/last.ckpt \
      --logger_run_name $run-test10-m$seed --save_eval_to_zarr_path $L/pred_$run.m$seed.test10.zarr \
      > $L/eval_$run.m$seed.log 2>&1
    failed $? $L/eval_$run.m$seed.log && fail "evaluation $run seed $seed (see $L/eval_$run.m$seed.log)"
  done
}

prev=$START
[ -f $prev ] || fail "missing $prev"
stage l7d23-fcrps-ms --ensemble_size 4 --ar_steps_train 1 --epochs 2 --val_interval 2
stage l7d23-fcrps-ms-ar2 --ensemble_size 2 --ar_steps_train 2 --epochs 1 --val_interval 1
stage l7d23-fcrps-ms-ar4 --ensemble_size 2 --ar_steps_train 4 --epochs 1 --val_interval 1
evaluate l7d23-fcrps-ms-ar4
evaluate l7d23-fcrps-ms
step "DONE"
