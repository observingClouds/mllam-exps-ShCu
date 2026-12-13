#!/bin/bash
# Does more reach per step reduce the blurring at +10 min? Two hi_lam variants of
# l7d23-icon-ext, trained from scratch on l7_domain23 in parallel:
#   pl6   : --processor_layers 6 (instead of 2), same 3-level graph
#   tree5 : 2 processor layers, graph with 5 mesh levels (icon_tree12345ext)
# Both use the 10-epoch schedule of l7d23-icon-ext and are stopped after 4 epochs
# (checkpoint epoch=003, before the first validation), to compare with the epoch=003
# checkpoint of l7d23-icon-ext. Then a 5-step test evaluation of all three.
# Each step logs a "STEP ..." line; the pipeline stops at the first failure.
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/l7d23_reach  # logs and test predictions (gitignored)
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
STOP=epoch=003-step=0011188.ckpt  # 4 epochs of 2797 batches
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
# neural-lam's @logger.catch exits 0 on errors: check the log as well
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

# settings of l7d23-icon-ext (machines/pipeline.l7d50_from_l7d23.sh); --eval_init_times
# without values: the default (0, 12) subsetting needs hourly data
COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --model hi_lam --hidden_dim 200 --hidden_dim_grid 200 --mesh_aggr mean
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --ar_steps_train 1 --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --lr 0.001 --min_lr 0.00001 --val_interval 5 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-graph-boundary-test"
G3=icon_tree123ext_${D}_hierarchical
G5=icon_tree12345ext_${D}_hierarchical
[ -d data/graph/$G5 ] || fail "missing graph $G5"
[ -f saved_models/l7d23-icon-ext/$STOP ] || fail "missing base checkpoint $STOP"

train() {  # $1 run name, rest: extra arguments
  local run=$1; shift
  [ -e saved_models/$run ] && { echo "saved_models/$run exists" > $L/train_$run.log; return 1; }
  uv run python -m neural_lam.train_model $COMMON --epochs 10 --logger_run_name $run "$@" \
    > $L/train_$run.log 2>&1 &
  local pid=$!
  # stop after the 4th epoch: wait for its checkpoint (and last.ckpt) to be written
  until [ -f saved_models/$run/$STOP ] || ! kill -0 $pid 2>/dev/null; do sleep 30; done
  local n
  if kill -0 $pid 2>/dev/null; then
    sleep 120
    n=$(wc -l < $L/train_$run.log)  # errors after this line come from stopping the run
    pkill -TERM -P $pid; kill -TERM $pid 2>/dev/null; wait $pid 2>/dev/null
    echo "stopped after $STOP" >> $L/train_$run.log
  else
    n=$(wc -l < $L/train_$run.log)
  fi
  [ -f saved_models/$run/$STOP ] && ! head -n $n $L/train_$run.log | grep -qE "Traceback|Error"
}

step "train l7d23-icon-ext-pl6 and l7d23-icon-tree5ext in parallel (4 of 10 epochs)"
train l7d23-icon-ext-pl6 --graph_names $G3 --processor_layers 6 & p1=$!
sleep 60  # stagger the start (data loading)
train l7d23-icon-tree5ext --graph_names $G5 --processor_layers 2 & p2=$!
wait $p1 || fail "training l7d23-icon-ext-pl6 (see $L/train_l7d23-icon-ext-pl6.log)"
wait $p2 || fail "training l7d23-icon-tree5ext (see $L/train_l7d23-icon-tree5ext.log)"

for spec in "l7d23-icon-ext:$G3:2" "l7d23-icon-ext-pl6:$G3:6" "l7d23-icon-tree5ext:$G5:2"; do
  IFS=: read run graph pl <<< "$spec"
  step "test evaluation, 5-step rollout: $run/$STOP"
  uv run python -m neural_lam.train_model $COMMON --epochs 10 --graph_names $graph --processor_layers $pl \
    --eval test --n_example_pred 0 --load saved_models/$run/$STOP --logger_run_name $run-ep4-test \
    --save_eval_to_zarr_path $L/pred_$run.ep4.test5.zarr > $L/eval_$run.log 2>&1
  failed $? $L/eval_$run.log && fail "evaluation of $run (see $L/eval_$run.log)"
done
step "DONE"
