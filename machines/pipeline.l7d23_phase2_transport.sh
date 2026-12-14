#!/bin/bash
# Phase 2 of docs/l7d23_next_experiments.md: can the model move structures >= 3 km?
# First wave, on l7_domain23, all deterministic (wMSE), seed 11, 2 past boundary steps:
#
#   P-G0   hi_lam on G0 (icon_tree123ext), as l7d23-icon-ext   } 6 epochs with 1 step,
#   P-G4   P-G0 + --advect online (advect-then-correct)         } then 1 epoch with 4 steps
#   T0-*   synthetic transport task (--synthetic_shift 3 9), 1 epoch with 1 step each:
#          G0, G0 with 6 processor layers, G0 with sum aggregation, G1 (dilated levels),
#          G2 (flat multimesh, graph_lam)
#
# P-G0, P-G4 and the T0 sequence run in parallel (3 processes on the GPU; 1-step training
# needs ~10-20 GB each). The 4-step fine-tuning of P-G0 and P-G4 runs in parallel with
# gradient checkpointing (~20 GB each). Then test evaluations:
#   P-*: 6-step rollouts (+60 min) of the 1-step and the 4-step checkpoints, to zarr
#   T0-*: 3-step rollouts on the synthetic test set (displacements fixed per sample,
#         SyntheticShiftDataset.displacement(idx) with seed 0), to zarr. Leads >= 2 can
#         have departure points beyond the band: score those only on cells whose
#         departure point lies inside interior + band.
# P-G1, P-G2 and P-G5 follow only if T0 shows an effect of the graph.
#
# SMOKE=1: test the whole chain in minutes (5 batches per epoch, every 300th test
# start; run names and logs prefixed with smoke-).
#
# Each step logs a "STEP ..." line; the pipeline stops at the first failure (the T0
# sequence continues after a failed T0 run and reports it at the end).
set -uo pipefail
cd "$(dirname "$0")/.."
SMOKE=${SMOKE:-0}
X=$([ "$SMOKE" = 1 ] && echo smoke- || true)  # prefix of run names
L=logs/l7d23_phase2  # logs and test predictions (gitignored)
[ "$SMOKE" = 1 ] && L=$L/smoke
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain23
G0=icon_tree123ext_${D}_hierarchical
G1=icon_tree123ext_dil1-235_2-23_${D}_hierarchical
G2=icon_tree1234ext_multimesh_${D}
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }
# neural-lam's @logger.catch exits 0 on errors: check the log as well
failed() { [ $1 -ne 0 ] || grep -qE "Traceback|Error" $2; }

for g in $G0 $G1 $G2; do [ -d data/graph/$g ] || fail "missing graph data/graph/$g"; done
for r in p2-g0 p2-g4 p2-g0-ar4 p2-g4-ar4 t0-g0 t0-g0-pl6 t0-g0s t0-g1 t0-g2; do
  [ -e saved_models/$X$r ] && fail "saved_models/$X$r exists"
done

# settings of l7d23-icon-ext; --eval_init_times without values: the default (0, 12)
# subsetting needs hourly data
COMMON="--config_paths data/experiment/config/config.$D.yaml --graph_dir data/graph
  --hidden_dim 200 --hidden_dim_grid 200
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --num_sanity_steps 0 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-phase2-transport"
HILAM="--model hi_lam --processor_layers 2 --mesh_aggr mean"
# 1-step training from scratch: cosine schedule over 6 epochs, one validation at the end
TRAIN="--epochs 6 --ar_steps_train 1 --lr 0.001 --min_lr 0.00001 --val_interval 6
  --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
# 4-step fine-tuning, as pipeline.l7d23_unroll_finetune.sh (flat lr, no validation)
FINETUNE="--epochs 1 --ar_steps_train 4 --grad_checkpointing --lr 0.0001 --min_lr 0.0001
  --limit_val_batches 0 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5"
# T0: one epoch; validation on the synthetic val set at its end
T0="--synthetic_shift 3 9 --epochs 1 --ar_steps_train 1 --lr 0.001 --min_lr 0.00001
  --val_interval 1 --ar_steps_eval 3 --val_steps_to_log 1 2 3"
EVAL6="--eval test --n_example_pred 0 --ar_steps_eval 6 --val_steps_to_log 1 2 3 4 5 6"
EVAL3="--eval test --n_example_pred 0 --ar_steps_eval 3 --val_steps_to_log 1 2 3"

SMOKE_ARGS=""
[ "$SMOKE" = 1 ] && SMOKE_ARGS="--limit_train_batches 5 --limit_val_batches 2 --eval_start_stride 300"

# run NAME LOG ARGS...: train or evaluate, fail on errors in the log
run() {
  local name=$1 log=$2; shift 2
  uv run python -m neural_lam.train_model $COMMON $SMOKE_ARGS --logger_run_name $name "$@" \
    > $log 2>&1
  ! failed $? $log
}

# variants: run name -> model arguments
declare -A P_ARGS=(
  [p2-g0]="$HILAM --graph_names $G0"
  [p2-g4]="$HILAM --graph_names $G0 --advect online"
)
declare -A T0_ARGS=(
  [t0-g0]="$HILAM --graph_names $G0"
  [t0-g0-pl6]="--model hi_lam --processor_layers 6 --mesh_aggr mean --graph_names $G0"
  [t0-g0s]="--model hi_lam --processor_layers 2 --mesh_aggr sum --graph_names $G0"
  [t0-g1]="$HILAM --graph_names $G1"
  [t0-g2]="--model graph_lam --processor_layers 4 --mesh_aggr mean --graph_names $G2"
)

p_branch() {  # $1 variant: train 1 step, fine-tune 4 steps, evaluate both
  local r=$X$1 a=${P_ARGS[$1]}
  step "train $r (6 epochs, 1 step)"
  run $r $L/train_$r.log $a $TRAIN || { step "FAILED: training $r (see $L/train_$r.log)"; return 1; }
  [ -f saved_models/$r/last.ckpt ] || { step "FAILED: $r wrote no last.ckpt"; return 1; }
  step "fine-tune $r-ar4 (1 epoch, 4 steps)"
  run $r-ar4 $L/train_$r-ar4.log $a $FINETUNE --load saved_models/$r/last.ckpt \
    || { step "FAILED: fine-tuning $r-ar4 (see $L/train_$r-ar4.log)"; return 1; }
  for m in $r $r-ar4; do
    step "test evaluation, 6-step rollout: $m"
    run $m-test6 $L/eval_$m.log $a $EVAL6 --load saved_models/$m/last.ckpt \
      --save_eval_to_zarr_path $L/pred_$m.test6.zarr \
      || { step "FAILED: evaluation of $m (see $L/eval_$m.log)"; return 1; }
  done
  step "done $r"
}

t0_sequence() {  # all T0 runs one after the other; returns the number of failures
  local nfail=0 r a v
  for v in t0-g0 t0-g0-pl6 t0-g0s t0-g1 t0-g2; do
    r=$X$v a=${T0_ARGS[$v]}
    step "train $r (synthetic shift, 1 epoch)"
    if ! run $r $L/train_$r.log $a $T0; then
      step "FAILED: training $r (see $L/train_$r.log)"; nfail=$((nfail + 1)); continue
    fi
    step "test evaluation on the synthetic test set, 3-step rollout: $r"
    run $r-test3 $L/eval_$r.log $a --synthetic_shift 3 9 $EVAL3 \
      --load saved_models/$r/last.ckpt --save_eval_to_zarr_path $L/pred_$r.test3.zarr \
      || { step "FAILED: evaluation of $r (see $L/eval_$r.log)"; nfail=$((nfail + 1)); }
  done
  return $nfail
}

step "start P-G0, P-G4 and the T0 sequence in parallel"
p_branch p2-g0 & p0=$!
S=$([ "$SMOKE" = 1 ] && echo 20 || echo 120)
sleep $S  # stagger the start (data loading, raster set-up)
p_branch p2-g4 & p4=$!
sleep $S
t0_sequence & pt=$!
ok=1
wait $p0 || { ok=0; step "P-G0 failed"; }
wait $p4 || { ok=0; step "P-G4 failed"; }
wait $pt; nt=$?
[ $nt = 0 ] || { ok=0; step "T0: $nt run(s) failed"; }
[ $ok = 1 ] || fail "see the STEP lines above"
step "DONE"
