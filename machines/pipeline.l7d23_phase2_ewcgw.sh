#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2o): P-EWcg-w, P-EWcg with the gate
# loss on the scale of one variable's MSE (BCE weight 0.05, log error 0.005; P-EWcg had 1 and
# 0.1, and its gate terms were about 80 % of the training loss). All-or-nothing cloud
# and rain. P-EWg (fixed Gaussian wind decoder, 12 decoder neighbours; override with
# DECODER=...) plus, for tqc_dia and rain_gsp_rate:
#   --advect_nn_vars          nearest-neighbour warp (keeps 0 or a value, step 0 of 2o)
#   --equi_cloud_inputs       mask (x > threshold) and log amount of both input states
#   --equi_gate_vars          a gate on the state: new = p * A, p trained with binary
#                             cross-entropy on x > threshold (1e-3 kg m-2, 0.1 mm/h), A >= 0;
#                             evaluation outputs the thresholded mask times A (exact zeros)
# Same recipe (6 epochs with 1 step, 1 epoch with 4 steps), then 6-step test rollouts, scored
# next to P-G4-ar4, P-EWg-ar4 and P-EWcg-ar4 with analysis/score_phase2.py real,
# analysis/coldpool_metrics.py, analysis/fine_spectra.py and analysis/cloud_metrics.py.
#
# The graph: uv run python src/build_icon_graph.py --config_path data/experiment/config/config.l7_domain23.yaml \
#   --domains-file data/domains.level7.py --domain domain23 --tree-levels 1 2 3 --g2m_radius 0.8 \
#   --g2m_radius_boundary 0.8 --two_dim_features --extend-mesh-over-boundary --m2g_knn 12 \
#   --graph_name icon_tree123ext_m2gk12_l7_domain23_hierarchical --save_dir data/graph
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
G0=icon_tree123ext_m2gk12_${D}_hierarchical
[ -d data/graph/$G0 ] || { echo "graph data/graph/$G0 missing"; exit 1; }
DECODER=${DECODER:-"--equi_m2g_vectors gauss --equi_m2g_sigma_km 0.45"}
CLOUD="--advect_nn_vars tqc_dia rain_gsp_rate --equi_cloud_inputs
  --equi_gate_vars tqc_dia rain_gsp_rate --equi_gate_thresholds 1e-3 2.8e-5
  --equi_gate_bce_weight 0.05 --equi_gate_log_weight 0.005"
declare -A ARCH=([p2-ewcgw]="--advect online $DECODER $CLOUD")
RUNS="p2-ewcgw"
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
  preds=""
  for r in p2-g4-ar4 p2-ewg-ar4 p2-ewcg-ar4 p2-ewcgw p2-ewcgw-ar4; do
    [ -e $L/pred_$r.test6.zarr ] && preds="$preds $L/pred_$r.test6.zarr"; done
  step "scores"
  uv run python analysis/score_phase2.py real $preds --out $L/scores_real_ewcgw.csv \
    > $L/score_real_ewcgw.log 2>&1 || fail "scoring (see $L/score_real_ewcgw.log)"
  step "fine spectra"
  uv run python analysis/fine_spectra.py $preds --out $L/fine_spectra_ewcgw.csv \
    > $L/fine_spectra_ewcgw.log 2>&1 || fail "fine spectra (see $L/fine_spectra_ewcgw.log)"
  step "cloud metrics"
  uv run python analysis/cloud_metrics.py $preds --out $L/cloud_metrics_ewcgw.csv \
    > $L/cloud_metrics_ewcgw.log 2>&1 || fail "cloud metrics (see $L/cloud_metrics_ewcgw.log)"
  step "cold-pool metrics"
  uv run python analysis/coldpool_metrics.py $preds --out $L/coldpool_metrics_ewcgw.csv \
    > $L/coldpool_metrics_ewcgw.log 2>&1 || fail "cold-pool metrics (see $L/coldpool_metrics_ewcgw.log)"
fi
step "DONE"
