#!/bin/bash
# As pipeline.l7d23_fair_crps.sh, with the multi-scale fair CRPS: the fair CRPS per grid
# cell plus the fair CRPS of 2 km and 8 km tile means (weight 1 each, --crps_tile_km), so
# that spatially uncorrelated spread is not rewarded. TRAIN_EXTRA adds training options
# (e.g. for a smoke test), RUN and L can be overridden.
#
# Fine-tune the deterministic hi_lam model of l7_domain23 (l7d23-icon-ext, wMSE) as a
# stochastic ensemble with the fair CRPS (neural-lam feat/fair-crps-ensemble): Gaussian
# noise on mesh levels 1 and 2, 4 members per sample, 1-step training, 4 epochs,
# validation at the end only. Then a 10-step test rollout of 4 members (one --seed each)
# for every 18th forecast start (3 h apart).
# Each step logs a "STEP ..." line; the pipeline stops at the first failure.
#
# Measured (H100, batch size 1, 1 step): 4 members 48 GB and ~2.5 batches/s,
# 2 members 26 GB and ~2.8 batches/s.
set -uo pipefail
cd "$(dirname "$0")/.."
L=${L:-logs/l7d23_fair_crps_tiles}  # logs and test predictions (gitignored)
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
RUN=${RUN:-l7d23-icon-ext-fcrps-ens4-tiles2-8}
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
TRAIN="${TRAIN_EXTRA:-} --loss fair_crps --crps_tile_km 2 8 --ensemble_size 4 --ar_steps_train 1 --epochs 4 --val_interval 4
  --lr 0.0001 --min_lr 0.0001 --seed 11 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
EVAL="--eval test --n_example_pred 0 --ar_steps_eval 10 --val_steps_to_log 1 2 3 4 5 6 7 8 9 10
  --eval_start_stride 18"

[ -e saved_models/$RUN ] && fail "saved_models/$RUN exists"
step "fair-CRPS fine-tune -> saved_models/$RUN"
uv run python -m neural_lam.train_model $COMMON $TRAIN --load saved_models/l7d23-icon-ext/last.ckpt \
  --logger_run_name $RUN > $L/train.log 2>&1
failed $? $L/train.log && fail "training (see $L/train.log)"
[ -f saved_models/$RUN/last.ckpt ] || fail "no saved_models/$RUN/last.ckpt"

for seed in 1 2 3 4; do
  step "test evaluation, 10-step rollout, member seed $seed"
  uv run python -m neural_lam.train_model $COMMON $EVAL --seed $seed --load saved_models/$RUN/last.ckpt \
    --logger_run_name $RUN-test10-m$seed --save_eval_to_zarr_path $L/pred_m$seed.test10.zarr \
    > $L/eval_m$seed.log 2>&1
  failed $? $L/eval_m$seed.log && fail "evaluation seed $seed (see $L/eval_m$seed.log)"
done
step "DONE"
