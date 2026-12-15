#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2e/2f): longer 4-step fine-tuning
# of P-G4. p2-g4-ar4 (1 epoch, flat lr 1e-4) mostly fixed the growing t_2m small scales;
# this run trains 3 epochs from the same 6-epoch checkpoint, lr cosine 1e-4 -> 1e-5,
# with otherwise the settings of machines/pipeline.l7d23_phase2_transport.sh. Then the
# 6-step test evaluation and the scores against p2-g4-ar4 (analysis/score_phase2.py).
#
# usage: nohup machines/pipeline.l7d23_phase2_g4_finetune.sh > logs/l7d23_phase2/pipeline_g4ft.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
L=logs/l7d23_phase2
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
G0=icon_tree123ext_${D}_hierarchical
R=p2-g4-ar4x3
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

[ -f saved_models/p2-g4/last.ckpt ] || fail "missing saved_models/p2-g4/last.ckpt"
[ -e saved_models/$R ] && fail "saved_models/$R exists"

COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport
  --model hi_lam --processor_layers 2 --mesh_aggr mean --graph_names $G0 --advect online"
FINETUNE="--epochs 3 --ar_steps_train 4 --grad_checkpointing --lr 0.0001 --min_lr 0.00001
  --limit_val_batches 0 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
EVAL6="--eval test --n_example_pred 0 --ar_steps_eval 6 --val_steps_to_log 1 2 3 4 5 6"

run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON --logger_run_name $name "$@" > $log 2>&1
  ! failed $? $log
}

step "fine-tune $R (3 epochs, 4 steps, from p2-g4)"
run $R $L/train_$R.log $FINETUNE --load saved_models/p2-g4/last.ckpt \
  || fail "training $R (see $L/train_$R.log)"
[ -f saved_models/$R/last.ckpt ] || fail "$R wrote no last.ckpt"
step "test evaluation, 6-step rollout: $R"
run $R-test6 $L/eval_$R.log $EVAL6 --load saved_models/$R/last.ckpt \
  --save_eval_to_zarr_path $L/pred_$R.test6.zarr || fail "evaluation of $R (see $L/eval_$R.log)"
step "scores against p2-g0 and p2-g4-ar4"
uv run python analysis/score_phase2.py real $L/pred_p2-g0.test6.zarr \
  $L/pred_p2-g4-ar4.test6.zarr $L/pred_$R.test6.zarr --out $L/scores_real_g4ft.csv \
  > $L/score_real_g4ft.log 2>&1 || fail "scoring (see $L/score_real_g4ft.log)"
step "DONE"
