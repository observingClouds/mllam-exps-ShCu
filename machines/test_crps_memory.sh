#!/bin/bash
# Short debug-queue test of the fair-CRPS ensemble fine-tune: speed, GPU memory and
# whether training runs at all with ENS members x AR rollout steps per sample
# Usage (repo root): [AR=.. ENS=.. CONFIG=.. BASE_RUN=..] bash machines/test_crps_memory.sh
cd /leonardo_work/DestE_340_26/users/hschulz0/repos/mllam-exps-ShCu
AR=${AR:-4}
ENS=${ENS:-2}
CONFIG=${CONFIG:-sfconly_wmse}
BASE_RUN=${BASE_RUN:-sfconly_wmse_ar4ft}
run=debug_${CONFIG}_crps_m${ENS}_ar${AR}_memtest
sbatch --parsable --export=ALL,DVC_EXP_NAME=$run,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -J $run -A deste_340_26 -p boost_usr_prod --qos boost_qos_dbg \
  -t 00:25:00 --mem 200GB --gres gpu:4 --ntasks-per-node 4 -c 8 -o /leonardo/home/userexternal/hschulz0/logs/neurallam.%j.log \
  --wrap "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv -l 30 > logs/$run.gpumem.\$SLURM_JOB_ID.csv & bash ./machines/slurm.neural-lam.sh \
    --config_paths ./data/experiment/config/config.domain03.$CONFIG.yaml \
    --logger mlflow --logger-project debug \
    --num_workers 4 --batch_size 1 --hidden_dim 200 --hidden_dim_grid 200 --precision bf16-mixed \
    --processor_layers 2 --model hi_lam --mesh_aggr mean --epochs 1 --ar_steps_train $AR \
    --num_future_boundary_steps 0 --num_past_boundary_steps 2 --lr 0.0001 --min_lr 1e-05 \
    --val_interval 50 --ar_steps_eval 30 --val_steps_to_log 1 2 3 4 --num_sanity_steps 0 \
    --eval_init_times --plot_vars t_2m --metrics_watch val_rmse, mse, random_metric --num_nodes 1 \
    --graph_names triangular2D_split13_domain03_hierarchical --graph_dir data/graph --grad_checkpointing \
    --loss fair_crps --ensemble_size $ENS --noise_dim 16 --noise_levels 1 2 \
    --load ./saved_models/$BASE_RUN/last.ckpt --logger_run_name $run"
