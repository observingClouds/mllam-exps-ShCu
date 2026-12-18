#!/bin/bash
# Phase 2 of docs/l7d23_next_experiments.md, after 2i: T0 with equivariant
# vector-channel message passing (equi_hi_lam). Code in the neural-lam worktree
# /home/has/repos/neural-lam-equivariant (branch feat/equivariant-mp), loaded through
# PYTHONPATH (NEURAL_LAM_SRC).
#
#   T0-E   equi_hi_lam on G0: scalar + vector channels (wind and displacement as
#          vectors, edges as lengths and directions, no absolute positions),
#          2 processor layers, 1 epoch with 1 step, T0 settings as T0-G0.
#   T0-ET  T0-E plus semi-Lagrangian transport blocks on mesh levels 1 and 2 after
#          every processor layer: 4 learned departure points per node (from the
#          vector channels), Gaussian weights over neighbours within 12 km.
#   T0-ETF T0-ET with the departure displacement fixed to the given shift d (all
#          heads), transport only after the last processor layer: can the block
#          execute a known shift inside the model? (RUNS=t0-etf)
#
# Both train in parallel, then the 3-step test rollouts and the T0 scores of
# analysis/score_phase2.py next to T0-G0.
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
export PYTHONPATH=${NEURAL_LAM_SRC:-/home/has/repos/neural-lam-equivariant}
D=l7_domain23
G0=icon_tree123ext_${D}_hierarchical
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

uv run python -c "import neural_lam, sys; sys.exit(0 if neural_lam.__file__.startswith('$PYTHONPATH') else 1)" \
  || fail "neural_lam is not loaded from $PYTHONPATH"

COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport"
E="--model equi_hi_lam --processor_layers 2 --graph_names $G0 --equi_vector_dim 64"
declare -A ARCH=(
  [t0-e]="$E"
  [t0-et]="$E --equi_transport_levels 1 2 --equi_transport_sigma_km 1.0 1.9
    --equi_transport_radius_km 12 --equi_transport_heads 4"
  [t0-etf]="$E --equi_transport_levels 1 2 --equi_transport_sigma_km 1.0 1.9
    --equi_transport_radius_km 12 --equi_transport_heads 4 --equi_transport_fixed_disp"
)
RUNS=${RUNS:-"t0-e t0-et"}
T0="--synthetic_shift 3 9 --epochs 1 --ar_steps_train 1 --lr 0.001 --min_lr 0.00001
  --val_interval 1 --ar_steps_eval 3 --val_steps_to_log 1 2 3"
EVAL3="--eval test --n_example_pred 0 --ar_steps_eval 3 --val_steps_to_log 1 2 3"
SMOKE_ARGS=""
[ "$SMOKE" = 1 ] && SMOKE_ARGS="--limit_train_batches 5 --limit_val_batches 2 --eval_start_stride 300"

for r in $RUNS; do
  [ -e saved_models/$X$r ] && fail "saved_models/$X$r exists"
done

run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON $SMOKE_ARGS --logger_run_name $name "$@" \
    > $log 2>&1
  ! failed $? $log
}

branch() {
  local r=$X$1 a=${ARCH[$1]}
  step "train $r (synthetic shift, 1 epoch)"
  run $r $L/train_$r.log $a $T0 || { step "FAILED: training $r (see $L/train_$r.log)"; return 1; }
  [ -f saved_models/$r/last.ckpt ] || { step "FAILED: $r wrote no last.ckpt"; return 1; }
  step "test evaluation on the synthetic test set, 3-step rollout: $r"
  run $r-test3 $L/eval_$r.log $a --synthetic_shift 3 9 $EVAL3 \
    --load saved_models/$r/last.ckpt --save_eval_to_zarr_path $L/pred_$r.test3.zarr \
    || { step "FAILED: evaluation of $r (see $L/eval_$r.log)"; return 1; }
  step "done $r"
}

pids=()
for r in $RUNS; do
  branch $r &
  pids+=($!)
  sleep 60
done
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail "a branch failed"

if [ "$SMOKE" = 0 ]; then
  preds=""
  for r in t0-g0 t0-e t0-et t0-etf; do
    [ -e $L/pred_$r.test3.zarr ] && preds="$preds $L/pred_$r.test3.zarr"
  done
  step "T0 scores:$preds"
  uv run python analysis/score_phase2.py synthetic $preds \
    --out $L/scores_synthetic_equivariant.csv > $L/score_synthetic_equivariant.log 2>&1 \
    || fail "scores (see $L/score_synthetic_equivariant.log)"
fi
step "DONE"
