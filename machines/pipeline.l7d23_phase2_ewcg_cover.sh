#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2o): the gated models evaluated with
# --equi_gate_eval cover. Each step keeps the cloud and rain cover of its input state (the
# cells with the largest gate probability, as many as are above the threshold in the input)
# instead of cutting the probability at 0.5. No training: 6-step test rollouts of existing
# checkpoints (MODELS, default the 4-step P-EWcg and P-EWcg-w), saved as pred_<model>-cov,
# then scored next to their hard-gate rollouts with analysis/score_phase2.py real,
# analysis/cloud_metrics.py and analysis/coldpool_metrics.py.
# Code: neural-lam branch feat/equivariant-mp, loaded through PYTHONPATH (NEURAL_LAM_SRC).
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/l7d23_phase2
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
export PYTHONPATH=${NEURAL_LAM_SRC:-/home/has/repos/neural-lam-equivariant}
D=l7_domain23
G0=icon_tree123ext_m2gk12_${D}_hierarchical
MODELS=${MODELS:-"p2-ewcg-ar4 p2-ewcgw-ar4"}
[ -d data/graph/$G0 ] || { echo "graph data/graph/$G0 missing"; exit 1; }
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

uv run python -c "import neural_lam, sys; sys.exit(0 if neural_lam.__file__.startswith('$PYTHONPATH') else 1)" \
  || fail "neural_lam is not loaded from $PYTHONPATH"

COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport
  --model equi_hi_lam --processor_layers 2 --graph_names $G0 --equi_vector_dim 64"
ARCH="--advect online --equi_m2g_vectors gauss --equi_m2g_sigma_km 0.45
  --advect_nn_vars tqc_dia rain_gsp_rate --equi_cloud_inputs
  --equi_gate_vars tqc_dia rain_gsp_rate --equi_gate_thresholds 1e-3 2.8e-5"
EVAL6="--eval test --n_example_pred 0 --ar_steps_eval 6 --val_steps_to_log 1 2 3 4 5 6"

preds=""
for m in $MODELS; do
  [ -f saved_models/$m/last.ckpt ] || fail "saved_models/$m/last.ckpt missing"
  step "test evaluation, 6-step rollout, cover gate: $m"
  uv run python -m neural_lam.train_model $COMMON --logger_run_name $m-cov-test6 $ARCH $EVAL6 \
    --equi_gate_eval cover --load saved_models/$m/last.ckpt \
    --save_eval_to_zarr_path $L/pred_$m-cov.test6.zarr > $L/eval_$m-cov.log 2>&1
  failed $? $L/eval_$m-cov.log && fail "evaluation of $m (see $L/eval_$m-cov.log)"
  preds="$preds $L/pred_$m.test6.zarr $L/pred_$m-cov.test6.zarr"
done
step "scores"
uv run python analysis/score_phase2.py real $preds --out $L/scores_real_cover.csv \
  > $L/score_real_cover.log 2>&1 || fail "scoring (see $L/score_real_cover.log)"
step "cloud metrics"
uv run python analysis/cloud_metrics.py $preds --out $L/cloud_metrics_cover.csv \
  > $L/cloud_metrics_cover.log 2>&1 || fail "cloud metrics (see $L/cloud_metrics_cover.log)"
step "cold-pool metrics"
uv run python analysis/coldpool_metrics.py $preds --out $L/coldpool_metrics_cover.csv \
  > $L/coldpool_metrics_cover.log 2>&1 || fail "cold-pool metrics (see $L/coldpool_metrics_cover.log)"
step "DONE"
