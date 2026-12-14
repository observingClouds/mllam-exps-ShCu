# Training experiments on l7_domain23: findings so far

Status: December 2026. All experiments use one level-7 subdomain (domain23) and start from
the same deterministic model. This document summarizes what was tried, what came out, and
what is still open, as the basis for further experiments.

## Summary

- **The deterministic model blurs within the first step.** It is trained with wMSE. At
  +10 min, its small-scale amplitude is already only about 0.6–0.7 of the truth's. Longer
  unrolling, a deeper processor and two extra coarse mesh levels did not change that.
- **The blurring is not a limit of the data.** An "advection oracle" shifts the initial
  field per 20 km tile, using the shift that best matches the truth. It beats the model
  clearly for `qv_2m` and `u_10m` at +10 min (relative RMSE 0.56 vs 0.99, and 0.61 vs
  0.92). The structures mostly move with the flow, about 12 m/s, and the model doesn't
  reproduce that sharply.
- **An ensemble trained with the fair CRPS is a much better probabilistic forecast.** It
  is fine-tuned from the deterministic model, with noise injected on the mesh. Its CRPS is
  20–60 % better than the deterministic MAE, and its ensemble mean beats the deterministic
  RMSE after about 20–30 min.
- **A per-cell fair CRPS rewards grid-cell noise.** Members then show speckle instead of
  structures.
- **Each of three loss additions fixed part of the problem:**
  1. CRPS on 1–8 km tile means: coherent spread, no `qv_2m` dry drift.
  2. Training on 2- and 4-step rollouts: noise no longer accumulates over the rollout.
  3. A penalty on the small-scale amplitude of each member: speckle mostly gone. Best
     ensemble-mean scores so far, but the ensemble is now under-dispersive (spread/RMSE
     about 0.5).
- **Open problem:** members still don't produce realistic cold pools with sharp gust
  fronts. Existing cold pools fade within about 30–60 min.

## Data, grid and mesh

### Domain and data

| | |
|---|---|
| Source | ICON simulation; level-7 subdomain `domain23` (`data/domains.level7.py`) |
| Interior | 131,072 ICON triangle cells, about 0.25 km apart (nearest-neighbour distance) |
| Extent | rhomboid, lon −58.66 to −57.00, lat 13.05 to 14.15 (about 180 × 120 km bounding box) |
| Boundary | band of 55,939 cells around the interior (`src/band_config.py`) |
| Time step | 10 min |
| Splits | train 2020-01-11 23:00 – 01-31 10:00; val 02-12 – 02-19 10:00; test 02-01 – 02-12 |
| State (interior) | `u_10m v_10m qv_2m tqc_dia t_2m lhfl_s rain_gsp_rate pres_sfc sob_t thb_t` |
| Forcing (interior) | `t_seasfc`, hour of day (cos, sin), `toa_radiation` |
| Static | `lsm` |
| Boundary input | interior state variables plus `t_seasfc`; 2 past boundary steps, no future steps |
| Standardization | statistics of l7_domain23, so that other level-7 domains can be trained together |

Datastores and graphs are built by the DVC pipeline (`dvc.yaml`, parameters in
`params.yaml`: `l7-datastores`, `l7-graph`).

### Graph: `icon_tree123ext_l7_domain23_hierarchical`

The mesh nodes are cells of coarser ICON grid levels (an ICON "tree"). The mesh is extended
over the boundary band (`--extend-mesh-over-boundary`). It is built by
`src/build_icon_graph.py --tree-levels 1 2 3 --g2m_radius 0.8 --g2m_radius_boundary 0.8
--two_dim_features --extend-mesh-over-boundary`.

| Mesh level | Nodes | Spacing | m2m edges | Edges up to next level |
|---|---|---|---|---|
| 0 (finest) | 23,903 | ~0.75 km | 141,994 | 41,835 |
| 1 | 6,130 | ~1.5 km | 36,112 | 10,697 |
| 2 | 1,577 | ~3 km | 9,160 | – |

- **Grid to mesh (g2m):** 561,033 edges from the 187,011 grid nodes (interior plus band).
- **Mesh to grid (m2g):** 393,216 edges, exactly 3 per interior cell: the corners of the
  containing mesh triangle.
- **Cells per mesh node:** each level-0 mesh node stands for about 5.5 interior cells.
  The finest scale the processor can represent explicitly is therefore about 0.75 km,
  about 3 grid cells. Anything finer has to come from the m2g decoder.
- **5-level variant** (`icon_tree12345ext_…`, built locally, not DVC-tracked): adds level
  3 (433 nodes, ~6 km) and level 4 (119 nodes, ~12 km).

### Model

- **Architecture:** neural-lam `hi_lam` (hierarchical graph model), hidden dimension 200,
  `--processor_layers 2`, `--mesh_aggr mean`.
- **Precision and batching:** bf16-mixed, batch size 1.
- **Code:** neural-lam fork, branch `feat/multi-domain-training`, which includes
  `feat/fair-crps-ensemble`.
- **Epoch length:** one epoch is about 2,797 batches.
- **Training cost** (H100 96 GB):

  | Setup | Memory | Speed |
  |---|---|---|
  | deterministic, 1 step | ~10 GB + ~9 GB per unrolled step | – |
  | deterministic, 5 steps without gradient checkpointing | 56 GB | 1.3 s/batch |
  | deterministic, 10 steps without checkpointing | out of memory | – |
  | deterministic, 10 steps with checkpointing | 19 GB | 4.5 s/batch |
  | 4-member ensemble, 1 step | 48 GB | ~25 min/epoch |
  | 2-member ensemble, 4 steps | 75 GB | ~55 min/epoch |

## Evaluation

- **Test set:** 10-step (100 min) test rollouts. Ensembles are evaluated on every 18th
  forecast start (3 h apart, 88 forecasts), with 4 members from `--seed 1..4`.
- **Units:** all scores are in units of each variable's training standard deviation, for
  `qv_2m`, `t_2m` and `u_10m`.
- **Scores** (`analysis/compare_crps.py`):
  - fair CRPS; for a single deterministic forecast this equals the MAE;
  - RMSE of the ensemble mean;
  - spread / RMSE of the ensemble mean; 1 means calibrated;
  - **sharpness** at +10 min: the std of one member's field divided by the truth's. The
    *small-scale* version uses each cell's deviation from the mean of its 6 nearest
    neighbours. A value above 1 means grid-scale noise, below 1 means blurring.
- **Rollout figures** (`analysis/plot_rollout.py`): all show the forecast from
  2020-02-07 03:30.

## Experiments

### 1. Deterministic baseline: `l7d23-icon-ext`

- **Setup:** wMSE, 1-step training (`ar_steps_train 1`), 10 epochs, cosine learning rate.
- **Result:** fields are smooth from the first step on. At +10 min the small-scale std
  ratio is about 0.66 for `qv_2m`, 1.05 for `t_2m` and 1.10 for `u_10m`. The whole-field
  ratio is 0.62, 0.80 and 0.66. For `t_2m` the low whole-field value comes from blurred
  structures, not noise.
- **Over the rollout:** the forecast drifts towards a smooth, banded pattern.

### 2. Longer unrolling: `pipeline.l7d23_unroll_finetune.sh`

- **Setup:** wMSE fine-tune from the baseline with 2 → 4 → 6 → 8 unrolled steps, one
  epoch each.
- **Result:** worse on test at every lead. Mean test loss 1.69 vs 1.52; step 1 0.32 vs
  0.28; step 10 3.18 vs 2.70. In the example forecast the `qv_2m` drift was smaller.
- **Conclusion:** unrolling with MSE does not help sharpness. It makes the forecast more
  conservative.
- Figure: `docs/figures/l7d23/rollout_d23_unroll_qv_2m.png`

### 3. Reach: deeper processor and more mesh levels (`pipeline.l7d23_reach_test.sh`)

- **Setup:** short trainings from scratch (killed after 4 epochs, on the 10-epoch
  schedule):
  - 6 processor layers (`pl6`);
  - the 5-level graph (`tree5`).
- **Result:** test mean loss over 5 steps: base 0.928, pl6 0.910, tree5 0.926.
  Sharpness at +10 min is identical for all three.
- **Conclusion:** the limit is not the reach of the processor or the coarse scales.
- Figure: `docs/figures/l7d23/rollout_d23_reach_qv_2m.png`

### 4. Advection oracle (`analysis/advection_oracle.py`)

- **Data finding:** structures move about 7 km west and 2 km south per 10 min.
- **Correlation of consecutive snapshots:**

  | | `qv_2m` | `t_2m` | `u_10m` |
  |---|---|---|---|
  | no shift | 0.10 | 0.27 | 0.13 |
  | one shift for the whole domain | 0.64 | 0.84 | 0.62 |
  | best shift per 20 km tile | 0.88 | – | 0.85 |

- **Oracle:** for each 20 km tile, the initial field is shifted by the best-matching
  displacement and damped by the MSE-optimal factor. Both are taken from the truth, so
  this is an optimistic bound.
- **Scores** at +10 min, within-tile anomalies, 4 tiles × 27 forecasts:

  | | `qv_2m` | `t_2m` | `u_10m` |
  |---|---|---|---|
  | persistence | 1.33 / 0.97 | 1.24 / 0.92 | 1.36 / 0.95 |
  | oracle | **0.56** / 0.83 | **0.80** / 0.60 | **0.61** / 0.80 |
  | baseline (10 epochs) | 0.99 / 0.52 | 0.84 / 0.73 | 0.92 / 0.56 |

  Each cell shows relative RMSE / std ratio.
- **Conclusion:** for `qv_2m` and `u_10m` a forecast can be both much more accurate and
  sharper than the model. The MSE-trained model is far from the MSE limit, so the
  blurring is not just MSE "hedging". A version that takes the shift from the predicted
  wind instead of the truth has not been tried yet.

### 5. Fair CRPS ensemble: `pipeline.l7d23_fair_crps.sh` → `l7d23-icon-ext-fcrps-ens4`

- **Setup:**
  - fine-tuned from the baseline with `--loss fair_crps --ensemble_size 4`;
  - Gaussian noise (`--noise_dim 16`) on mesh levels 1 and 2 at every step;
  - 1-step training, 4 epochs, constant learning rate 1e-4.
- **Result:** large probabilistic gains (table below), and the ensemble mean beats the
  deterministic model after about 30–60 min. But:
  - members are speckled: their small-scale std is 2.4–4.5 times the truth's;
  - no coherent structures;
  - a dry drift in `qv_2m`;
  - spread/RMSE is about 0.6 for `qv_2m`.
- **Why:** the fair CRPS per grid cell is minimized just as well by noise that is
  uncorrelated from cell to cell as by realistic structures, and noise is easier to
  produce.
- Figure: `docs/figures/l7d23/rollout_d23_fcrps_qv_2m.png`

### 6. Multi-scale fair CRPS: `pipeline.l7d23_fair_crps_tiles.sh` → `…-fcrps-ens4-tiles2-8`

- **Setup:**
  - loss = per-cell fair CRPS + fair CRPS of the means over 2 km and 8 km tiles, weight 1
    each (`--crps_tile_km 2 8`);
  - each tile size uses two tile grids, shifted by half a tile;
  - otherwise as experiment 5.
- **Result:**
  - better CRPS for `qv_2m` and `u_10m`;
  - `qv_2m` spread nearly calibrated; dry drift gone;
  - `t_2m` noise grows over the rollout: ensemble-mean RMSE at +100 min is 1.74 vs 1.09;
  - speckle unchanged.
- Figure: `docs/figures/l7d23/rollout_d23_fcrps_tiles_t_2m.png`

### 7. Tiles 1–8 km and rollout training: `pipeline.l7d23_fair_crps_ms_unroll.sh`

- **Setup:**
  - loss: tiles of 1, 2, 4 and 8 km, per-cell term weight 0.5 (`--crps_cell_weight 0.5`);
  - stage 1 (`l7d23-fcrps-ms`): 4 members, 1 step, 2 epochs;
  - stage 2: 2 members, 2-step rollouts, 1 epoch;
  - stage 3 (`l7d23-fcrps-ms-ar4`): 2 members, 4-step rollouts, 1 epoch.
- **Result:**
  - Stage 1 keeps the initial cold pools in `t_2m` recognisable for about 30 min.
  - Stage 3 stops the noise from building up: `t_2m` RMSE per member stays flat, and its
    spread matches its error. It has the best long-lead `t_2m` CRPS so far.
  - Short-lead CRPS is slightly worse than in experiment 6.
  - `u_10m` becomes under-dispersive at long leads.
  - Speckle only slightly reduced: small-scale std ratio 2.1 / 3.6 / 3.6.
- Figure: `docs/figures/l7d23/rollout_d23_fcrps_ms_t_2m.png`

### 8. Small-scale amplitude penalty: `pipeline.l7d23_fair_crps_ss.sh` → `l7d23-fcrps-ms-ss`

- **Setup:** experiment 7's stage 3 continued with the penalty
  `--small_scale_weight 2 --small_scale_tiles_km 1 8`, 4-step rollouts, 2 members,
  2 epochs.
- **The penalty:**
  - small-scale part = each cell's deviation from its 1 km tile mean;
  - its RMS amplitude is compared per 8 km region and per member with the truth's;
  - the penalty is |member amplitude − truth amplitude| / std, which penalizes noise and
    blurring alike.
- **Result:**
  - small-scale std ratio drops to 1.2 / 1.7 / 1.7;
  - members show 1–3 km patches instead of speckle, and the initial cold pools stay
    recognisable for about 30–40 min;
  - best ensemble-mean RMSE of all runs, e.g. `t_2m` at +100 min 0.78 vs 1.28 for the
    deterministic model;
  - CRPS about the same as experiment 7;
  - spread/RMSE drops to about 0.5 for all three variables. Much of the earlier spread was
    the speckle itself.
- Figures: `docs/figures/l7d23/rollout_d23_fcrps_ss_qv_2m.png`, `…_ss_t_2m.png`

### Training history of the ensemble models

Each step starts from the previous checkpoint:

| Model | Loss / setup | Epochs |
|---|---|---|
| `l7d23-icon-ext` | wMSE, 1 step | 10 |
| `…-fcrps-ens4-tiles2-8` | fair CRPS + 2 and 8 km tiles, 4 members, 1 step | 4 |
| `l7d23-fcrps-ms` | 1–8 km tiles, per-cell weight 0.5, 4 members, 1 step | 2 |
| `l7d23-fcrps-ms-ar2` | same, 2 members, 2 steps | 1 |
| `l7d23-fcrps-ms-ar4` | same, 2 members, 4 steps | 1 |
| `l7d23-fcrps-ms-ss` | + small-scale penalty, 2 members, 4 steps | 2 |

The per-cell fair-CRPS model of experiment 5 (`l7d23-icon-ext-fcrps-ens4`, 4 epochs) is a
separate branch from the baseline. None of the stochastic steps was trained to
convergence.

## Comparison of all ensembles

88 forecasts, 4 members, values at +10 / +100 min.

**Fair CRPS** (deterministic: MAE; lower is better)

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| deterministic baseline | 0.52 / 0.96 | 0.29 / 0.99 | 0.31 / 0.68 |
| 5 per-cell fair CRPS | 0.40 / 0.65 | 0.23 / 0.51 | 0.24 / 0.40 |
| 6 + 2 and 8 km tiles | **0.32** / **0.56** | **0.21** / 0.72 | **0.21** / **0.36** |
| 7 1–8 km tiles, stage 1 | 0.34 / 0.59 | **0.21** / 0.56 | 0.22 / 0.37 |
| 7 1–8 km tiles, 4-step (stage 3) | 0.35 / 0.58 | 0.23 / 0.42 | 0.23 / 0.44 |
| 8 + small-scale penalty | 0.34 / 0.61 | 0.22 / **0.41** | 0.23 / 0.41 |

**RMSE of the ensemble mean**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| deterministic baseline | 0.68 / 1.19 | **0.47** / 1.28 | **0.43** / 0.88 |
| 5 | 0.72 / 1.12 | 0.57 / 1.09 | 0.46 / 0.75 |
| 6 | 0.64 / 1.11 | 0.54 / 1.74 | 0.44 / 0.86 |
| 7 stage 1 | 0.64 / 1.13 | 0.50 / 1.23 | 0.44 / 0.78 |
| 7 stage 3 | 0.67 / 1.05 | 0.55 / 0.92 | 0.47 / 0.80 |
| 8 | **0.62** / **1.04** | 0.50 / **0.78** | 0.44 / **0.73** |

**Spread / RMSE** (1 = calibrated)

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| 5 | 0.60 / 0.57 | 0.89 / 0.85 | 0.65 / 0.72 |
| 6 | 0.79 / 0.94 | 1.03 / 0.98 | 0.93 / 1.30 |
| 7 stage 1 | 0.76 / 0.83 | 0.87 / 0.89 | 0.87 / 1.10 |
| 7 stage 3 | 0.71 / 0.66 | 0.76 / 0.95 | 0.86 / 0.70 |
| 8 | 0.58 / 0.51 | 0.49 / 0.52 | 0.55 / 0.48 |

**Sharpness of one member at +10 min**, std relative to truth, whole field | small scale

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| deterministic baseline | 0.62 \| 0.66 | 0.80 \| 1.05 | 0.66 \| 1.10 |
| 5 | 0.99 \| 2.39 | 1.17 \| 4.53 | 1.00 \| 3.37 |
| 6 | 1.11 \| 2.32 | 1.25 \| 4.67 | 1.27 \| 4.13 |
| 7 stage 1 | 1.14 \| 2.27 | 1.15 \| 3.74 | 1.25 \| 3.81 |
| 7 stage 3 | 1.09 \| 2.05 | 1.10 \| 3.55 | 1.25 \| 3.57 |
| 8 | 0.91 \| **1.18** | 0.92 \| **1.65** | 0.91 \| **1.69** |

## What each change did

| Change | Effect |
|---|---|
| Longer MSE unrolling | more conservative; worse scores |
| Deeper processor, more mesh levels | no effect at 4 epochs |
| Fair CRPS per cell, noise on mesh levels 1–2 | large CRPS gain; speckle; `qv_2m` dry drift |
| CRPS on tile means (1–8 km) | coherent spread; no dry drift; speckle stays |
| Training on 2- and 4-step rollouts | noise no longer builds up; better long-lead `t_2m` |
| Small-scale amplitude penalty | speckle mostly gone; best ensemble mean; spread too small |

## Open questions and next experiments

1. **Restore spread without speckle.**
   - Put noise also on mesh level 0, or increase `--noise_dim`; the penalty now stops
     extra noise from becoming speckle.
   - Alternatively lower the penalty weight from 2 to 1.
2. **Remaining excess at cell scale.** The penalty acts on deviations from 1 km tile means;
   use 0.5 km inner tiles, or add a second inner scale.
3. **Cold pools.** Members don't generate new cold pools or sharp gust fronts. Possible
   directions:
   - longer rollouts (6–10 steps) with gradient checkpointing;
   - longer training at the final loss: no stochastic stage has converged;
   - more ensemble members in rollout training (2 now, limited by memory).
4. **Advection.** Test a baseline that advects with the predicted or initial wind, using
   no truth. It shows how much of the oracle's gain a model could reach with information
   it actually has.
5. **More data and domains.** All results come from one domain and about 20 days of
   training data. The pipeline already supports training on several level-7 domains
   (domain23 and domain50).
6. **Variable sets.** Experiments with reduced sets of state and forcing variables are on
   hold; feature selection is not implemented yet.

## Where things are

| What | Where |
|---|---|
| Pipelines | `machines/pipeline.l7d23_*.sh` |
| Checkpoints | `saved_models/<run>/last.ckpt` |
| Test predictions (zarr) | `logs/l7d23_unroll/`, `logs/l7d23_reach/`, `logs/l7d23_fair_crps*/` |
| Evaluation scripts | `analysis/compare_crps.py`, `analysis/plot_rollout.py`, `analysis/advection_oracle.py` |
| MLflow | experiment `l7-graph-boundary-test` |

**New neural-lam options** (in `feat/multi-domain-training`):

| Option | Meaning |
|---|---|
| `--loss fair_crps --ensemble_size N` | fair-CRPS ensemble training with N members |
| `--noise_dim D --noise_levels L…` | Gaussian noise on the given mesh levels |
| `--crps_tile_km`, `--crps_tile_weights`, `--crps_cell_weight` | multi-scale fair CRPS |
| `--small_scale_weight`, `--small_scale_tiles_km` | small-scale amplitude penalty |
| `--eval_start_stride` | evaluate every n-th forecast start |
