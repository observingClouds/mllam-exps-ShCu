#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2j/2k): P-ETF, transport on the
# triangular mesh with the estimated displacement, against P-G4 (raster warp).
#
#   P-ETF  equi_hi_lam (equivariant scalar + vector channels, G0, 2 processor layers),
#          displacement estimated online from X_{t-1}, X_t as in P-G4 (--advect online),
#          but X_t is NOT warped (--equi_no_warp): the displacement is a vector input
#          and the departure displacement of transport blocks on mesh levels 1 and 2
#          after the last processor layer (--equi_transport_fixed_disp; per mesh node,
#          averaged over its g2m and up edges). The tendency is relative to X_t.
#
# The P-G4 recipe of machines/pipeline.l7d23_phase2_transport.sh: 6 epochs with 1 step,
# then 1 epoch with 4 steps (p2-etf-ar4), both evaluated on 6-step test rollouts and
# scored with analysis/score_phase2.py real next to p2-g0, p2-g4 and p2-g4-ar4.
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
R=${X}p2-etf
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

uv run python -c "import neural_lam, sys; sys.exit(0 if neural_lam.__file__.startswith('$PYTHONPATH') else 1)" \
  || fail "neural_lam is not loaded from $PYTHONPATH"
for r in $R $R-ar4; do [ -e saved_models/$r ] && fail "saved_models/$r exists"; done

COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport
  --model equi_hi_lam --processor_layers 2 --graph_names $G0 --equi_vector_dim 64
  --advect online --equi_no_warp
  --equi_transport_levels 1 2 --equi_transport_sigma_km 1.0 1.9
  --equi_transport_radius_km 12 --equi_transport_heads 4 --equi_transport_fixed_disp"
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

step "train $R (6 epochs, 1 step)"
run $R $L/train_$R.log $TRAIN || fail "training $R (see $L/train_$R.log)"
[ -f saved_models/$R/last.ckpt ] || fail "$R wrote no last.ckpt"
step "fine-tune $R-ar4 (1 epoch, 4 steps)"
run $R-ar4 $L/train_$R-ar4.log $FINETUNE --load saved_models/$R/last.ckpt \
  || fail "fine-tuning $R-ar4 (see $L/train_$R-ar4.log)"
for m in $R $R-ar4; do
  step "test evaluation, 6-step rollout: $m"
  run $m-test6 $L/eval_$m.log $EVAL6 --load saved_models/$m/last.ckpt \
    --save_eval_to_zarr_path $L/pred_$m.test6.zarr || fail "evaluation of $m (see $L/eval_$m.log)"
done
if [ "$SMOKE" = 0 ]; then
  step "scores against p2-g0, p2-g4 and p2-g4-ar4"
  uv run python analysis/score_phase2.py real $L/pred_p2-g0.test6.zarr \
    $L/pred_p2-g4.test6.zarr $L/pred_p2-g4-ar4.test6.zarr \
    $L/pred_$R.test6.zarr $L/pred_$R-ar4.test6.zarr --out $L/scores_real_etf.csv \
    > $L/score_real_etf.log 2>&1 || fail "scoring (see $L/score_real_etf.log)"
fi
step "DONE"
