#!/bin/bash
# Continue training the extended-graph hi_lam model of l7_domain23 on l7_domain50:
# datastores (+NaN check) -> extended ICON graph -> zero-shot test eval of the
# domain23 model -> 10 more epochs on domain50 (weights only) -> test eval.
# Each step logs a "STEP ..." line; the pipeline stops at the first failure.
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/l7d50  # logs and test predictions (gitignored)
mkdir -p $L
export DVC_WORKING_DIR=$(pwd)
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:mlruns}
D=l7_domain50
CFG=data/experiment/config/config.$D.yaml
GRAPH=icon_tree123ext_${D}_hierarchical
step() { echo "STEP $(date -u +%FT%T) $*"; }
fail() { step "FAILED: $*"; exit 1; }

step "datastores"
# the /dmidata symlinks need a valid Kerberos ticket; without one zarr silently reads NaN
for v in lhfl_s sob_t thb_t t_seasfc; do
  ls /home/has/data/sources/icon/ICON312_v1.0.0.zarr/$v/ > /dev/null 2>&1 || fail "cannot read source $v (/dmidata: kinit?)"
done
# dask spills to $TMPDIR by default (root partition, 300 GB): two concurrent builds filled it
export DASK_TEMPORARY_DIRECTORY=/home/has/.cache/dask-scratch
mkdir -p $DASK_TEMPORARY_DIRECTORY
nancheck() { uv run python src/nancheck.py data/experiment/data/datastore.$1.$D.zarr 2>&1 | grep NANCHECK; }
# sequential builds; a datastore that already passes the NaN check is kept
for kind in interior boundary; do
  out=data/experiment/data/datastore.$kind.$D.zarr
  if [ -d $out ] && [[ "$(nancheck $kind)" == *": OK "* ]]; then echo "keeping $out"; continue; fi
  rm -rf $out
  cfg=data/experiment/config/datastore.$kind.$D.yaml; extra=""
  # boundary: explicit band cells instead of domain_cropping (which computes on the full grid);
  # statistics are the full-grid ones, copied from the domain23 boundary datastore
  [ $kind = boundary ] && { cfg=data/experiment/config/datastore.boundary.$D.cells.yaml; extra="--dask-distributed-local-core-fraction 0.5"; }
  uv run mllam_data_prep $cfg --output $out $extra > $L/mdp_${kind}_l7d50.log 2>&1 &
  pid=$!
  # watchdog: stop the build before dask's spill fills the disk
  while kill -0 $pid 2>/dev/null; do
    if [ $(du -s --block-size=1G $DASK_TEMPORARY_DIRECTORY | cut -f1) -gt 200 ]; then
      pkill -P $pid; kill $pid; sleep 10; rm -rf $DASK_TEMPORARY_DIRECTORY/dask-scratch-space
      fail "dask spill > 200 GB in $kind build"
    fi
    sleep 30
  done
  rm -rf $DASK_TEMPORARY_DIRECTORY/dask-scratch-space
  if [ $kind = boundary ]; then
    uv run python src/band_config.py copy_stats data/experiment/data/datastore.boundary.l7_domain23.zarr $out || fail "copy stats"
  fi
  r=$(nancheck $kind); echo "$r"; [[ "$r" == *": OK "* ]] || fail "nancheck $kind"
done

step "graph"
uv run python src/build_icon_graph.py --config_path $CFG --domains-file data/domains.level7.py \
  --domain domain50 --tree-levels 1 2 3 --g2m_radius 0.8 --g2m_radius_boundary 0.8 --two_dim_features \
  --extend-mesh-over-boundary --graph_name $GRAPH --save_dir data/graph 2>&1 | grep -E "mesh level|g2m:|m2g:|Created|Error|assert" \
  || fail "graph"
[ -f data/graph/$GRAPH/m2g_features.pt ] || fail "graph files"

COMMON="--config_paths $CFG --graph_names $GRAPH --graph_dir data/graph
  --model hi_lam --hidden_dim 200 --hidden_dim_grid 200 --processor_layers 2 --mesh_aggr mean
  --precision bf16-mixed --batch_size 1 --num_workers 4 --seed 11
  --ar_steps_train 1 --num_past_boundary_steps 2 --num_future_boundary_steps 0
  --lr 0.001 --min_lr 0.00001 --val_interval 5 --ar_steps_eval 5 --val_steps_to_log 1 2 3 4 5
  --num_sanity_steps 1 --plot_vars u_10m qv_2m --eval_init_times
  --logger mlflow --logger-project l7-graph-boundary-test"

step "zero-shot eval of the domain23 model on domain50"
uv run python -m neural_lam.train_model $COMMON --epochs 10 --logger_run_name l7d50-zeroshot-from-d23-ext-test \
  --eval test --load saved_models/l7d23-icon-ext/last.ckpt --n_example_pred 0 \
  --save_eval_to_zarr_path $L/pred_d50_zeroshot.zarr > $L/eval_d50_zeroshot.log 2>&1 || fail "zero-shot eval"
grep -q test_mean_loss $L/eval_d50_zeroshot.log || fail "zero-shot eval (no test loss)"
grep -E "test_mean_loss|test_loss_unroll" $L/eval_d50_zeroshot.log

step "continue training on domain50 (weights of l7d23-icon-ext, 10 epochs)"
uv run python -m neural_lam.train_model $COMMON --epochs 10 --logger_run_name l7d50-icon-ext-from-d23 \
  --load saved_models/l7d23-icon-ext/last.ckpt > $L/train_d50.log 2>&1 || fail "training"
[ -f saved_models/l7d50-icon-ext-from-d23/last.ckpt ] || fail "no checkpoint"

step "test eval after continued training"
uv run python -m neural_lam.train_model $COMMON --epochs 10 --logger_run_name l7d50-icon-ext-from-d23-test \
  --eval test --load saved_models/l7d50-icon-ext-from-d23/last.ckpt --n_example_pred 0 \
  --save_eval_to_zarr_path $L/pred_d50_trained.zarr > $L/eval_d50_trained.log 2>&1 || fail "eval"
grep -q test_mean_loss $L/eval_d50_trained.log || fail "eval (no test loss)"
grep -E "test_mean_loss|test_loss_unroll" $L/eval_d50_trained.log

step "DONE"
