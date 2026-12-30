#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2p): variable sets. Does predicting
# cloud and rain improve the other variables and the cold pools? Trained on the P-EWcg-w
# architecture (Gaussian wind decoder, 12 decoder neighbours) with fixed loss weights per
# variable (0.1 each, the weight each of the 10 variables has in P-EWcg-w), so that every
# set trains the shared variables alike. --state_vars drops the other variables from the
# state and from the boundary forcing.
#   V0 (p2-v0)  u_10m v_10m qv_2m t_2m lhfl_s pres_sfc: dynamics and surface, no direct cloud signal
#   V1 (p2-v1)  V0 + sob_t thb_t: cloud seen only through radiation
#   V2          V1 + tqc_dia rain_gsp_rate with the gate: P-EWcg-w (already trained, and
#               with uniform weights its loss is the same), and its cover-gate rollout
# Same recipe (6 epochs with 1 step, 1 epoch with 4 steps), the sets one after the other,
# then 6-step test rollouts. Scored on the 6 variables of V0 next to P-G4-ar4, P-EWg-ar4 and
# V2 with analysis/convective_scores.py (all cells, near rain, dry; paired bootstrap against
# V0), analysis/score_phase2.py real, analysis/coldpool_metrics.py and analysis/fine_spectra.py.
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
declare -A ARCH=(
  [p2-v0]="--advect online $DECODER --state_vars $V0"
  [p2-v1]="--advect online $DECODER --state_vars $V0 sob_t thb_t"
)
RUNS=${RUNS:-"p2-v0 p2-v1"}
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
  for m in $r $r-ar4; do
    step "test evaluation, 6-step rollout: $m"
    run $m-test6 $L/eval_$m.log $a $EVAL6 --load saved_models/$m/last.ckpt \
      --save_eval_to_zarr_path $L/pred_$m.test6.zarr \
      || { step "FAILED: evaluation of $m (see $L/eval_$m.log)"; return 1; }
  done
  step "done $r"
}

for r in $RUNS; do branch $r || fail "branch $r failed"; done

if [ "$SMOKE" = 0 ]; then
  preds=""
  for r in p2-v0-ar4 p2-v0 p2-v1 p2-v1-ar4 p2-ewcgw-ar4 p2-ewcgw-ar4-cov p2-ewg-ar4 p2-g4-ar4; do
    [ -e $L/pred_$r.test6.zarr ] && preds="$preds $L/pred_$r.test6.zarr"; done
  step "convective scores"
  uv run python analysis/convective_scores.py $preds --ref p2-v0-ar4 --out $L/convective_scores_vsets.csv \
    > $L/convective_scores_vsets.log 2>&1 || fail "convective scores (see $L/convective_scores_vsets.log)"
  step "scores"
  uv run python analysis/score_phase2.py real $preds --out $L/scores_real_vsets.csv \
    > $L/score_real_vsets.log 2>&1 || fail "scoring (see $L/score_real_vsets.log)"
  step "fine spectra"
  uv run python analysis/fine_spectra.py $preds --out $L/fine_spectra_vsets.csv \
    > $L/fine_spectra_vsets.log 2>&1 || fail "fine spectra (see $L/fine_spectra_vsets.log)"
  step "cold-pool metrics"
  uv run python analysis/coldpool_metrics.py $preds --out $L/coldpool_metrics_vsets.csv \
    > $L/coldpool_metrics_vsets.log 2>&1 || fail "cold-pool metrics (see $L/coldpool_metrics_vsets.log)"
fi
step "DONE"
