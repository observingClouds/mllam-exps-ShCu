#!/bin/bash
# l7_domain23 phase 2 (docs/l7d23_next_experiments.md, 2p): 300-min rollouts (30 steps) of the
# model without cloud (V0, p2-v0-ar4) and with cloud and rain (V2, p2-ewcgw-ar4 with the
# cover gate), from every STRIDE-th test start (default 18: 3 h apart), saved as
# pred_<model>.test30.zarr and plotted with analysis/long_rollout_plots.py (maps of one
# forecast, t_2m quantile-quantile plots and spectra over the lead time).
# Code: neural-lam branch feat/equivariant-mp, loaded through PYTHONPATH (NEURAL_LAM_SRC).
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/l7d23_phase2
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
export PYTHONPATH=${NEURAL_LAM_SRC:-/home/has/repos/neural-lam-equivariant}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
D=l7_domain23
G0=icon_tree123ext_m2gk12_${D}_hierarchical
STRIDE=${STRIDE:-18}
STEPS=${STEPS:-30}
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

COMMON="--graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport
  --model equi_hi_lam --processor_layers 2 --graph_names $G0 --equi_vector_dim 64
  --eval test --n_example_pred 0 --ar_steps_eval $STEPS --val_steps_to_log 1 6 12 18 24 30
  --eval_start_stride $STRIDE"
DECODER="--equi_m2g_vectors gauss --equi_m2g_sigma_km 0.45"
V0="u_10m v_10m qv_2m t_2m lhfl_s pres_sfc"
declare -A CFG=(
  [p2-v0-ar4]=data/experiment/config/config.$D.fixedw.yaml
  [p2-ewcgw-ar4]=data/experiment/config/config.$D.yaml
)
declare -A ARCH=(
  [p2-v0-ar4]="--advect online $DECODER --state_vars $V0"
  [p2-ewcgw-ar4]="--advect online $DECODER --advect_nn_vars tqc_dia rain_gsp_rate
    --equi_cloud_inputs --equi_gate_vars tqc_dia rain_gsp_rate --equi_gate_thresholds 1e-3 2.8e-5
    --equi_gate_bce_weight 0.05 --equi_gate_log_weight 0.005 --equi_gate_eval cover"
)
declare -A NAME=([p2-v0-ar4]=p2-v0-ar4 [p2-ewcgw-ar4]=p2-ewcgw-ar4-cov)
for m in p2-v0-ar4 p2-ewcgw-ar4; do
  [ -f saved_models/$m/last.ckpt ] || fail "saved_models/$m/last.ckpt missing"
  [ -f ${CFG[$m]} ] || fail "${CFG[$m]} missing"
  n=${NAME[$m]}
  step "test evaluation, $STEPS-step rollout: $n"
  uv run python -m neural_lam.train_model --config_paths ${CFG[$m]} $COMMON ${ARCH[$m]} \
    --logger_run_name $n-test$STEPS --load saved_models/$m/last.ckpt \
    --save_eval_to_zarr_path $L/pred_$n.test$STEPS.zarr > $L/eval_$n.test$STEPS.log 2>&1
  failed $? $L/eval_$n.test$STEPS.log && fail "evaluation of $n (see $L/eval_$n.test$STEPS.log)"
done
step "DONE"
