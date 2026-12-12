#!/bin/bash
# Fair-CRPS ensemble fine-tune of a deterministic multi-step checkpoint: Gaussian noise
# (NOISE_DIM per mesh node) added on the coarse mesh levels, ENS members unrolled per
# sample over AR steps, loss = fair CRPS weighted like wMAE. Evaluation produces one
# stochastic member per job (selected by --seed) into evals/<run>_m<seed>_unroll30.zarr,
# on start times 3 h apart (EVAL_STRIDE 18 x 10 min, from index EVAL_OFFSET 15 =
# 2020-02-12 03:00, i.e. 03, 06, ... UTC: 57 of the 1034 starts of the full evals),
# followed by percentiles per member.
# Usage (repo root): [CONFIG=.. BASE_RUN=.. RUN=.. AR=.. EPOCHS=.. SKIP_TRAIN=1 MEMBERS=".."] bash machines/submit_crps_ft.sh
set -e
cd /leonardo_work/DestE_340_26/users/hschulz0/repos/mllam-exps-ShCu
BASE_RUN=${BASE_RUN:-sfconly_wmse_ar4ft}
CONFIG=${CONFIG:-sfconly_wmse}
RUN=${RUN:-sfconly_crps_m2_ar4ft}
PROJECT=${PROJECT:-fair_crps_statsv2_split13_hidden200}
BASE=./saved_models/$BASE_RUN/last.ckpt
ENS=${ENS:-2}
AR=${AR:-4}
EPOCHS=${EPOCHS:-4}
NOISE_DIM=${NOISE_DIM:-16}
NOISE_LEVELS=${NOISE_LEVELS:-"1 2"}
TRAIN_TIME=${TRAIN_TIME:-20:00:00}
EVAL_STRIDE=${EVAL_STRIDE:-18}
EVAL_OFFSET=${EVAL_OFFSET:-15}
N_STARTS=$(( (1034 - EVAL_OFFSET - 1) / EVAL_STRIDE + 1 ))
# ~10-12 h for all 1034 starts
EVAL_TIME=${EVAL_TIME:-02:00:00}
MEMBERS=${MEMBERS:-"1 2 3 4 5 6 7 8"}

common_args() { # num_workers
  echo --config_paths ./data/experiment/config/config.domain03.$CONFIG.yaml \
    --logger mlflow --logger-project $PROJECT \
    --num_workers $1 --batch_size 1 --hidden_dim 200 --hidden_dim_grid 200 --precision bf16-mixed \
    --processor_layers 2 --model hi_lam --mesh_aggr mean \
    --num_future_boundary_steps 0 --num_past_boundary_steps 2 \
    --val_interval 50 --ar_steps_eval 30 --val_steps_to_log 1 2 3 4 5 --num_sanity_steps 1 \
    --eval_init_times --plot_vars t_2m --metrics_watch val_rmse, mse, random_metric --num_nodes 1 \
    --graph_names triangular2D_split13_domain03_hierarchical --graph_dir data/graph \
    --loss fair_crps --noise_dim $NOISE_DIM --noise_levels $NOISE_LEVELS
}

# SKIP_TRAIN=1: only (re-)run the member evals on the existing saved_models/$RUN/last.ckpt
# (remove an incomplete evals/<run>_m<seed>_unroll30.zarr first, evaluation appends)
if [ "${SKIP_TRAIN:-0}" = 1 ]; then
  test -f ./saved_models/$RUN/last.ckpt
  dep=""
  echo "$RUN train skipped"
else
  train=$(sbatch --parsable --export=ALL,DVC_EXP_NAME=$RUN,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -J $RUN \
    -A deste_340_26 --mem 200GB -p boost_usr_prod --qos normal -t $TRAIN_TIME \
    --gres gpu:4 --ntasks-per-node 4 -c 8 ./machines/slurm.neural-lam.sh \
    $(common_args 4) --ensemble_size $ENS --epochs $EPOCHS --ar_steps_train $AR --grad_checkpointing \
    --lr 0.0001 --min_lr 1e-05 --load $BASE --logger_run_name $RUN)
  dep="--dependency=afterok:$train --kill-on-invalid-dep=yes"
  echo "$RUN train=$train"
fi

for m in $MEMBERS; do
  run=${RUN}_m$m
  test ! -e ./evals/${run}_unroll30.zarr || { echo "evals/${run}_unroll30.zarr exists, skipping member $m"; continue; }
  eval=$(sbatch --parsable $dep \
    --export=ALL,DVC_EXP_NAME=$run -J $run-eval \
    -A deste_340_26 --mem 64GB -p boost_usr_prod --qos normal -t $EVAL_TIME \
    --gres gpu:1 --ntasks-per-node 1 -c 8 ./machines/slurm.neural-lam.sh \
    $(common_args 1) --seed $m --eval_start_stride $EVAL_STRIDE --eval_start_offset $EVAL_OFFSET --logger_run_name ${run}_eval \
    --n_example_pred 0 \
    --load ./saved_models/$RUN/last.ckpt --eval val \
    --save_eval_to_zarr_path ./evals/${run}_unroll30.zarr)

  Z=../evals/${run}_unroll30.zarr
  pct=$(sbatch --parsable --dependency=afterany:$eval --kill-on-invalid-dep=yes \
    -D $(pwd)/analysis -A deste_340_26 -p boost_usr_prod --qos normal -c 8 --mem 48GB -t 00:30:00 \
    -J percentiles_$run -o /leonardo/home/userexternal/hschulz0/logs/percentiles_$run.%j.log \
    --wrap "Z=$Z; uv run python -c \"import sys,xarray as xr,pandas as pd; st=pd.Index(xr.open_dataset('\$Z',engine='zarr').start_time.values); assert len(st)==$N_STARTS and st.nunique()==$N_STARTS and st.is_monotonic_increasing, f'incomplete zarr: {len(st)} {st.nunique()}'\" && uv run python compute_percentiles.py --predictions $run=\$Z --output percentiles_$run.nc --margin 0.005")

  echo "  member $m eval=$eval percentiles=$pct"
done
