#!/bin/bash
# l7_domain23 phase 1, B1 (docs/l7d23_next_experiments.md): one future boundary step.
# P-G4 (hi_lam on G0, --advect online) trained as in machines/pipeline.l7d23_phase2_transport.sh
# (6 epochs with 1 step, then 1 epoch with 4 steps), but with --num_future_boundary_steps 1.
# Note: neural-lam's boundary window counts from the target time t+1, so the
# reference (future 0) already sees the band at t+1; B1 adds the band at t+2.
# Then the 6-step test evaluation of both checkpoints and the scores against p2-g4 and
# p2-g4-ar4 (analysis/score_phase2.py; its "known cells" mask is the inflow-aware one).
#
# usage: nohup machines/pipeline.l7d23_phase1_b1.sh > logs/l7d23_phase2/pipeline_b1.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
L=logs/l7d23_phase2
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
G0=icon_tree123ext_${D}_hierarchical
R=p1-b1-g4
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
# neural-lam's @logger.catch exits 0 on errors: check the log as well
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

for r in $R $R-ar4; do [ -e saved_models/$r ] && fail "saved_models/$r exists"; done

COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 1
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport
  --model hi_lam --processor_layers 2 --mesh_aggr mean --graph_names $G0 --advect online"
TRAIN="--epochs 6 --ar_steps_train 1 --lr 0.001 --min_lr 0.00001 --val_interval 6
  --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
FINETUNE="--epochs 1 --ar_steps_train 4 --grad_checkpointing --lr 0.0001 --min_lr 0.0001
  --limit_val_batches 0 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
EVAL6="--eval test --n_example_pred 0 --ar_steps_eval 6 --val_steps_to_log 1 2 3 4 5 6"

run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON --logger_run_name $name "$@" > $log 2>&1
  ! failed $? $log
}

step "train $R (6 epochs, 1 step, 1 future boundary step)"
run $R $L/train_$R.log $TRAIN || fail "training $R (see $L/train_$R.log)"
[ -f saved_models/$R/last.ckpt ] || fail "$R wrote no last.ckpt"
step "fine-tune $R-ar4 (1 epoch, 4 steps)"
run $R-ar4 $L/train_$R-ar4.log $FINETUNE --load saved_models/$R/last.ckpt \
  || fail "fine-tuning $R-ar4 (see $L/train_$R-ar4.log)"
[ -f saved_models/$R-ar4/last.ckpt ] || fail "$R-ar4 wrote no last.ckpt"
for m in $R $R-ar4; do
  step "test evaluation, 6-step rollout: $m"
  run $m-test6 $L/eval_$m.log $EVAL6 --load saved_models/$m/last.ckpt \
    --save_eval_to_zarr_path $L/pred_$m.test6.zarr || fail "evaluation of $m (see $L/eval_$m.log)"
done
step "scores against p2-g4 and p2-g4-ar4"
uv run python analysis/score_phase2.py real $L/pred_p2-g4.test6.zarr $L/pred_$R.test6.zarr \
  $L/pred_p2-g4-ar4.test6.zarr $L/pred_$R-ar4.test6.zarr --out $L/scores_real_b1.csv \
  > $L/score_real_b1.log 2>&1 || fail "scoring (see $L/score_real_b1.log)"
step "DONE"
