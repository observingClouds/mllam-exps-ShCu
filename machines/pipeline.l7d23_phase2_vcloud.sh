#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2p): which cloud variable carries the
# gain? V0 (u_10m v_10m qv_2m t_2m lhfl_s pres_sfc) plus
#   p2-v0t   tqc_dia
#   p2-v0r   rain_gsp_rate
#   p2-v0tr  tqc_dia and rain_gsp_rate (V2 without the radiation variables sob_t, thb_t)
# each added variable with the P-EWcg-w treatment: nearest-neighbour warp, its mask and log
# amount as inputs, and the gate on the state (BCE weight 0.05, log error 0.005). Fixed loss
# weight 0.1 per variable, the same recipe and seed as V0 and V2 (6 epochs with 1 step, 1 epoch
# with 4 steps). Then 6-step test rollouts of the 4-step models (hard gate), scored against
# V0 next to V1 and V2, and 30-step rollouts (300 min) with the cover gate from every 18th
# test start, plotted next to V0 and V2 with analysis/long_rollout_plots.py.
#
# The graph: uv run python src/build_icon_graph.py --config_path data/experiment/config/config.l7_domain23.yaml \
#   --domains-file data/domains.level7.py --domain domain23 --tree-levels 1 2 3 --g2m_radius 0.8 \
#   --g2m_radius_boundary 0.8 --two_dim_features --extend-mesh-over-boundary --m2g_knn 12 \
#   --graph_name icon_tree123ext_m2gk12_l7_domain23_hierarchical --save_dir data/graph
#
# Code: neural-lam branch feat/equivariant-mp, loaded through PYTHONPATH (NEURAL_LAM_SRC).
# SMOKE=1: test the chain in minutes (5 batches, every 300th test start; smoke- prefix).
# RESUME=1: continue a training run from its saved_models/<run>/last.ckpt (weights, optimizer,
# epoch) instead of refusing to overwrite it.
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
# p2-v0 ran out of GPU memory in epoch 4 with 23 GB reserved but unallocated (fragmentation)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
RESUME=${RESUME:-0}
D=l7_domain23
G0=icon_tree123ext_m2gk12_${D}_hierarchical
[ -d data/graph/$G0 ] || { echo "graph data/graph/$G0 missing"; exit 1; }
# the base config with a fixed loss weight of 0.1 per variable (for all 10; weights of
# variables not in the set are ignored)
CFG=data/experiment/config/config.$D.fixedw.yaml
sed '/state_feature_weighting:/,$d' data/experiment/config/config.$D.yaml > $CFG
cat >> $CFG <<EOW
  state_feature_weighting:
    __config_class__: ManualStateFeatureWeighting
    weights:
EOW
for v in u_10m v_10m qv_2m tqc_dia t_2m lhfl_s rain_gsp_rate pres_sfc sob_t thb_t; do
  echo "      $v: 0.1" >> $CFG
done
DECODER=${DECODER:-"--equi_m2g_vectors gauss --equi_m2g_sigma_km 0.45"}
V0="u_10m v_10m qv_2m t_2m lhfl_s pres_sfc"
GW="--equi_cloud_inputs --equi_gate_bce_weight 0.05 --equi_gate_log_weight 0.005"
declare -A ARCH=(
  [p2-v0t]="--advect online $DECODER --state_vars $V0 tqc_dia $GW
    --advect_nn_vars tqc_dia --equi_gate_vars tqc_dia --equi_gate_thresholds 1e-3"
  [p2-v0r]="--advect online $DECODER --state_vars $V0 rain_gsp_rate $GW
    --advect_nn_vars rain_gsp_rate --equi_gate_vars rain_gsp_rate --equi_gate_thresholds 2.8e-5"
  [p2-v0tr]="--advect online $DECODER --state_vars $V0 tqc_dia rain_gsp_rate $GW
    --advect_nn_vars tqc_dia rain_gsp_rate --equi_gate_vars tqc_dia rain_gsp_rate
    --equi_gate_thresholds 1e-3 2.8e-5"
)
RUNS=${RUNS:-"p2-v0t p2-v0r p2-v0tr"}
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

uv run python -c "import neural_lam, sys; sys.exit(0 if neural_lam.__file__.startswith('$PYTHONPATH') else 1)" \
  || fail "neural_lam is not loaded from $PYTHONPATH"
for r in $RUNS; do for m in $X$r $X$r-ar4; do
  [ "$RESUME" = 1 ] && [ $m = $X$r ] && continue
  [ -e saved_models/$m ] && fail "saved_models/$m exists"
done; done

COMMON="--config_paths $CFG --graph_dir data/graph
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
EVAL30="--eval test --n_example_pred 0 --ar_steps_eval 30 --val_steps_to_log 1 6 12 18 24 30
  --eval_start_stride 18 --equi_gate_eval cover"
SMOKE_ARGS=""
[ "$SMOKE" = 1 ] && SMOKE_ARGS="--limit_train_batches 5 --limit_val_batches 2 --eval_start_stride 300"
[ "$SMOKE" = 1 ] && EVAL30=${EVAL30/--eval_start_stride 18/}
[ "$SMOKE" = 1 ] && TRAIN=${TRAIN/--epochs 6/--epochs 1}

run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON $SMOKE_ARGS --logger_run_name $name "$@" \
    > $log 2>&1
  ! failed $? $log
}

branch() {
  local r=$X$1 a=${ARCH[$1]} m res=""
  if [ "$RESUME" = 1 ] && [ -f saved_models/$r/last.ckpt ]; then
    res="--load saved_models/$r/last.ckpt --restore_opt"
    cp saved_models/$r/last.ckpt saved_models/$r/resumed_from.ckpt
    [ -f $L/train_$r.log ] && mv $L/train_$r.log $L/train_$r.log.$(date -u +%Y%m%dT%H%M)
    step "resume $r from saved_models/$r/last.ckpt"
  fi
  step "train $r (6 epochs, 1 step)"
  run $r $L/train_$r.log $a $TRAIN $res || { step "FAILED: training $r (see $L/train_$r.log)"; return 1; }
  [ -f saved_models/$r/last.ckpt ] || { step "FAILED: $r wrote no last.ckpt"; return 1; }
  step "fine-tune $r-ar4 (1 epoch, 4 steps)"
  run $r-ar4 $L/train_$r-ar4.log $a $FINETUNE --load saved_models/$r/last.ckpt \
    || { step "FAILED: fine-tuning $r-ar4 (see $L/train_$r-ar4.log)"; return 1; }
  [ -f saved_models/$r-ar4/last.ckpt ] || { step "FAILED: $r-ar4 wrote no last.ckpt"; return 1; }
  m=$r-ar4
  step "test evaluation, 6-step rollout: $m"
  run $m-test6 $L/eval_$m.log $a $EVAL6 --load saved_models/$m/last.ckpt \
    --save_eval_to_zarr_path $L/pred_$m.test6.zarr \
    || { step "FAILED: evaluation of $m (see $L/eval_$m.log)"; return 1; }
  step "test evaluation, 30-step rollout, cover gate: $m"
  run $m-cov-test30 $L/eval_$m-cov.test30.log $a $EVAL30 --load saved_models/$m/last.ckpt \
    --save_eval_to_zarr_path $L/pred_$m-cov.test30.zarr \
    || { step "FAILED: 30-step evaluation of $m (see $L/eval_$m-cov.test30.log)"; return 1; }
  step "done $r"
}

for r in $RUNS; do branch $r || fail "branch $r failed"; done

if [ "$SMOKE" = 0 ]; then
  T=vcloud
  preds=""
  for r in p2-v0-ar4 p2-v1-ar4 p2-v0t-ar4 p2-v0r-ar4 p2-v0tr-ar4 p2-ewcgw-ar4; do
    [ -e $L/pred_$r.test6.zarr ] && preds="$preds $L/pred_$r.test6.zarr"; done
  # cloud_metrics scores tqc_dia and rain_gsp_rate together, so only the runs that have both
  cpreds=$(echo $preds | tr ' ' '\n' | grep -e p2-v0tr-ar4 -e p2-ewcgw-ar4 | tr '\n' ' ')
  step "convective scores"
  uv run python analysis/convective_scores.py $preds --ref p2-v0-ar4 --out $L/convective_scores_$T.csv \
    > $L/convective_scores_$T.log 2>&1 || fail "convective scores (see $L/convective_scores_$T.log)"
  step "cold-pool metrics"
  uv run python analysis/coldpool_metrics.py $preds --out $L/coldpool_metrics_$T.csv \
    > $L/coldpool_metrics_$T.log 2>&1 || fail "cold-pool metrics (see $L/coldpool_metrics_$T.log)"
  step "cloud metrics"
  uv run python analysis/cloud_metrics.py $cpreds --out $L/cloud_metrics_$T.csv \
    > $L/cloud_metrics_$T.log 2>&1 || fail "cloud metrics (see $L/cloud_metrics_$T.log)"
  step "300-min plots"
  uv run python analysis/long_rollout_plots.py $L/pred_p2-v0-ar4.test30.zarr \
    $L/pred_p2-v0t-ar4-cov.test30.zarr $L/pred_p2-v0r-ar4-cov.test30.zarr \
    $L/pred_p2-v0tr-ar4-cov.test30.zarr $L/pred_p2-ewcgw-ar4-cov.test30.zarr \
    --labels "V0" "V0+tqc" "V0+rain" "V0+tqc+rain" "V2" --win_km 40 --out_dir $L/long_rollout_$T \
    > $L/long_rollout_$T.log 2>&1 || fail "300-min plots (see $L/long_rollout_$T.log)"
fi
step "DONE"
