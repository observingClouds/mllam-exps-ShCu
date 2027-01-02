# Next experiments on l7_domain23: transport, graph design and cold pools

Status: December 2026. Builds on `docs/l7d23_experiments.md` ("the findings" below). This
document first explains what limits the forecast, then derives design rules for sub-km
graphs, then proposes experiments in phases. Each phase settles a question that the next
one depends on.

## 1. What limits the forecast

Four constraints together explain the main findings: blurring at the first step, the
large gap to the advection oracle, and cold pools that fade within 30–60 min. Each
constraint is a property of the setup, not of the loss.

### 1.1 The model does not move structures, even where its graph could

**Reach of the current graph.** The current `hi_lam` with `--processor_layers 2` runs
two down-up sweeps. Each sweep passes messages once along the same-level edges on the
way down and once on the way up. That is 4 same-level hops per level and step:

| Mesh level | Edge length (median) | Resolvable features (~2× spacing) | Reach per step (4 hops) |
|---|---|---|---|
| 0 | 0.95 km | ≳ 2 km | ~4 km |
| 1 | 1.9 km | ≳ 4 km | ~8 km |
| 2 | 3.8 km | ≳ 8 km | ~15 km |

The edge lengths are measured from the graph. `docs/l7d23_experiments.md` gives
0.75 / 1.5 / 3 km, which appear to be spacings from the area per node.

**Scale analysis** (`analysis/advection_oracle_scales.py`; same tiles and 27 test
forecasts as the advection oracle; +10 min). It shows which scales have to be moved, and
how far.

- **Displacement per step.** Measured per 20 km tile from `u_10m`: median 5.8 km, p90
  7.4 km, p99 8.9 km.
- **Steady motion.** The displacement from t−1 to t predicts the one from t to t+1 to
  within 0.3 km (median; p90 0.8 km).
- **Only scales above about 3 km carry skill at +10 min.** In each candidate below, only
  the part above the cutoff is moved, and the part below it either stays in place or is
  dropped. "Moving everything" is the advection oracle. Scores are relative RMSE of the
  within-tile anomalies:

  | Candidate | `qv_2m` | `t_2m` | `u_10m` |
  |---|---|---|---|
  | baseline model | 0.99 | 0.84 | 0.92 |
  | move everything (oracle) | 0.56 | 0.80 | 0.61 |
  | move scales > 1.5 km only | 0.54 | 0.79 | 0.59 |
  | move scales > 3 km only | 0.54 | 0.78 | 0.59 |
  | move scales > 6 km only | 0.61 | 0.77 | 0.66 |
  | **truth-free:** past displacement, scales > 3 km, one global damping factor | **0.58** | 0.86 | **0.65** |

  Moving scales below 3 km adds nothing: they decorrelate within 10 min. Scales of
  3–6 km do matter, worth about 0.07 for `qv_2m` and `u_10m`.
- **A truth-free advection beats the trained model.** It shifts each tile by its
  displacement from t−1 to t, with one damping factor for the whole domain. It is better
  than the model for `qv_2m` (0.58 vs 0.99) and `u_10m` (0.65 vs 0.92). `t_2m` is the
  exception; it is less advective, because it is tied to the sea surface and cold pools
  recover.
- **The model fails even at the coarse scales its graph can represent.** Relative RMSE
  per scale band, model vs undamped truth-free advection:

  | Band | `qv_2m` | `t_2m` | `u_10m` |
  |---|---|---|---|
  | > 6 km (levels 1–2 represent these, with 8–15 km reach) | 0.93 vs **0.42** | **0.71** vs 0.86 | 0.82 vs **0.55** |
  | 3–6 km | 1.03 vs **0.74** | **1.14** vs 1.22 | 1.00 vs **0.80** |
  | < 3 km | 1.10 vs 1.04 | 1.26 vs 1.32 | 1.14 vs 0.98 |

  The model's std ratio for scales > 6 km is only 0.54 for `qv_2m`. It damps structures
  in place instead of moving them.

**Consequences:**

1. Reach is not the main problem. Levels 1 and 2 reach 8–15 km and resolve structures
   from 4–8 km upwards, and the model still doesn't move 6–20 km structures. It does not learn transport, either because a
   shift is hard to express with stacked message passing, or because
   training doesn't find it. The 6-layer and 5-level runs of the reach test showed no
   effect for the same reason.
2. Transport is needed for scales ≥ 3 km over up to about 9 km per step. Structures
   below 3 km don't need to be moved; they have to be generated (phase 3). This makes
   the requirements on the graph much smaller than in a design that moves everything.
3. A deterministic model that blurs below 3 km at +10 min is correct under MSE. What is
   wrong is the blurring of 3–20 km structures.

### 1.2 The decoder is Eulerian

- `m2g` uses exactly 3 edges per cell, from the corners of the containing level-0 mesh
  triangle. It is close to a barycentric interpolation of a field on a 0.95 km mesh.
- The grid representation that `m2g` updates is the cell's own embedding of `X_t` and
  `X_{t-1}`, added as a residual. Detail finer than the mesh is therefore available only
  at the cell where it was at time t, not where it is moving to.

Sub-mesh detail can be kept in place (persistence) or smoothed away, but it cannot be
moved. A sharp front at 0.25 km also needs nonlinear processing at grid resolution, which
the decoder does not have.

### 1.3 The noise has no spatial or temporal structure

`base_hi_graph_model.py` draws noise independently per sample, mesh node and step, and
adds it on levels 1 and 2. This has two consequences.

- **In space**, independent noise per node is the natural source of the speckle in
  experiment 5. The loss additions in experiments 6–8 suppress its symptoms. The
  structure-free source is still there, which is why the penalty also takes away much of
  the spread (spread/RMSE about 0.5).
- **In time**, fresh noise at every step gives a member no memory of its own
  perturbation. A cold pool that one member starts at +10 min is not continued
  consistently at +20 min, because the noise that triggered it is gone. Births and
  life cycles of new cold pools need perturbations that persist over 30–60 min.

FGN (Alet et al. 2025) shows that fair CRPS on per-point marginals gives realistic joint
structure when the noise is low-dimensional and global. Their noise is a 32-dimensional
vector per member, which enters all layers through conditional layer norm. Spatial
structure then has to come from the network.

### 1.4 The inflow boundary is unknown after about 2 steps

- The boundary band reaches at most 12.8 km from the interior (median 5.3 km), measured
  from the domain23 datastores.
- With `num_past_boundary_steps 2` and `num_future_boundary_steps 0`, the band holds
  information for about 1–2 steps of advection.
- At 12 m/s easterly flow, air from about 70 km upstream reaches the eastern part of the
  domain by +100 min. That is a large fraction of the about 180 km east–west extent.

The model cannot know what flows into that region, so long-lead scores mix forecast
skill with guessing the inflow. Some of the "fading" of cold pools may be cold pools
leaving the domain and being replaced by smooth guessed inflow.

An operational sub-km model is nested in a km-scale host. Future boundaries from the host
are therefore legitimate input, as in the MEPS/COSMO neural-lam setups.

### 1.5 Little data

The model is trained on about 20 days of one 180 × 120 km domain. Most events involve
existing cold pools; there are probably only a few hundred cold-pool births.
Generating new cold pools is a rare-event problem.

## 2. Design rules for the graph at sub-km resolution

km-scale models (GraphCast-, StormCast- or MEPS-type) step 1–6 h on 1–3 km grids, so
features move 1–10 grid lengths per step, and the coarse levels of a hierarchy do the
transport well. Here features move about 23 grid lengths (5.8 km / 0.25 km) per step,
and the useful signal at +10 min sits at scales ≥ 3 km (section 1.1).

- **R1 Transport explicitly, or in one hop.** A structure ≥ 3 km must be moved by up to
  about 9 km per step: p99 of the displacement plus a few m/s of gust-front
  propagation. The data show the model does not learn this through stacks of short
  hops. Either the transport is built into the model, by warping with a displacement
  field, or the level that resolves about 4 km (level 1, 1.9 km edges) gets edges that cover
  9 km in 1–2 hops.
- **R2 Aggregation must keep a single message.** A shift means "take the value from
  the node upstream". Mean aggregation over a mixed set of short and long edges dilutes
  that message. Use sum aggregation, or attention over edges, so that one upstream
  sender can dominate. (`hi_lam` always sums: `--mesh_aggr` is read only by
  `graph_lam`, so every `hi_lam` run in this document, including section 1.1, used sum
  aggregation; see 2e.)
- **R3 Lagrangian skip.** The grid-resolution input added back by the decoder residual
  must be at the departure point, not at the cell itself. Otherwise the decoder anchors
  structures in place, which matches the damping seen in section 1.1.
- **R4 Generate small scales locally.** Scales below 3 km are not moved but regenerated.
  The finest level and the decoder need local capacity to make sharp fronts, but no long
  reach. Long-range edges on level 0 are not needed.
- **R5 Isotropy with direction.** Cold-pool fronts spread in all directions, while the
  background flow is mostly easterly. Stencils cover all directions, and edge features
  carry (dx, dy).
- **R6 Boundary covers the inflow.** The band plus the future boundary must cover the
  displacement over the forecast, or the evaluation must exclude the inflow strip.

### Graph and model variants

The interior is a 256 × 256 parallelogram lattice with two triangles per cell
(131,072 = 2 · 256²), in canonical row-major order. The mesh nodes are ICON vertices of
the coarser tree levels, which are also a lattice. Coarse ICON vertices are a subset of
the finer ones.

G0, G0s, G1 and G2 change only the graph files or a command-line option; neural-lam
loads the graphs as they are. G4 is a change to the model. G3 is used in phase 3.

| ID | Variant | Change | Size | Rules |
|---|---|---|---|---|
| G0 | current hierarchical graph, tree levels 1–3 | – | – | – |
| G0s | G0 with sum aggregation | `--mesh_aggr sum`: has no effect on `hi_lam`, which always sums, so G0s = G0 (2e) | – | R2 |
| G1 | **dilated levels 1 and 2** | extra same-level edges in the 6 lattice directions: on level 1 at 2, 3 and 5 lattice steps (3.8, 5.7, 9.5 km), on level 2 at 2 and 3 steps (7.6, 11.4 km) | +104 k and +17 k edges (m2m 187 k → 308 k) | R1, R5 |
| G2 | **flat multimesh** (GraphCast-like, `graph_lam`) | all edges of tree levels 1–4 (0.75–6 km) on the level-0 node set, as in a multimesh | ~190 k edges | R1 |
| G4 | **advect-then-correct** on G0 | see below | almost free | R1, R3 |
| G5 | G4 on G1 | | | R1–R3, R5 |
| G3 | (phase 3) sharp decoder | m2g from all level-0 nodes within ~1.2 km (6–12 per cell); 2 grid-level GNN layers on the ICON cell adjacency | ~1.6 M grid edges | R4 |

**Dilated edges (G1)** are built geometrically, so that they also work on the mesh
extension over the band, which has no lattice coordinates.

1. Take the 6 lattice directions from the level's own edges in the local tangent plane.
2. For each node and target point `p + k · e_m`, connect the nearest node, if it lies
   within a quarter of the level's spacing of the target.
3. Give the edges the same 2-D features as the existing m2m edges, so that (dx, dy)
   tells the hops apart.

There are no long edges on level 0 (rule R4).

**Advect-then-correct (G4):**

1. **Displacement estimate, not learned.** From the model's two input states
   (`X_{t-1}`, `X_t`; in a rollout, its own last two states), cross-correlate per
   20 km tile on a ~0.35 km raster, as in `analysis/advection_oracle_scales.py`. Use
   overlapping tiles with a 5 km stride, then smooth and interpolate to the cells. This
   is an FFT on the GPU, computed once per step and without gradient. It uses only what
   the model has as input, so it is truth-free in rollouts as well.
2. **Warp.** Gather `X_t` (interior + band) onto the raster with a precomputed
   nearest-cell map, `grid_sample` it bilinearly at the departure points `x − d`, and
   gather the result back to the cells. With `d` ≤ 9 km, departure points stay within
   the 12.8 km band.
3. **Inputs.** Add `W(X_t)` to the grid inputs, next to `X_t` and `X_{t-1}`, and the
   displacement `d` as two extra channels.
4. **Lagrangian residual.** `X_{t+1} = W(X_t) + Δ`. The grid embedding sees `X_t` too,
   so Δ can locally return towards the Eulerian state for `t_2m`, which advection does
   not describe well (section 1.1).
5. **Optional (G4b).** A small head on mesh level 1 predicts a correction `δd`, used
   through the differentiable `grid_sample`.

The scale analysis puts the gain of this design in numbers. Step 1 alone, with one
damping factor, reaches 0.58 / 0.86 / 0.65 at +10 min, against the baseline's
0.99 / 0.84 / 0.92 (`qv_2m` / `t_2m` / `u_10m`). The network then only has to learn the
correction.

## 3. Experiments

All experiments evaluate as in phase 0. Short runs use the same budget: 4 epochs, cosine
learning rate, the same seed. The variant should be the only difference.

### Phase 0: evaluation that can see cold pools (no training)

Without these metrics, the later phases can't show whether cold pools improved.

| ID | What | Output |
|---|---|---|
| E0.1 | **Inflow-aware masks**: score separately (a) the whole interior, (b) "known" cells whose upstream departure point at lead t lies inside interior + band, using the truth-mean wind per forecast, and (c) the inflow strip | Share of the +100 min error that comes from inflow. Rerun the existing tables with mask (b) |
| E0.2 | **Advection baseline without truth** (open question 4): estimate the shift per 20 km tile from `X_{t-1} → X_t` by cross-correlation, then advect `X_t`, `X_{t+1}`, … by it. Variants: domain-wide shift; tile shifts; 10 m wind × factor | The skill reachable with information the model has; the target for G4 |
| E0.3 | **Cold-pool objects**: `t_2m` anomaly from the 20 km tile mean below −0.5 K (also test −1 K), connected components ≥ 1 km². Compare count, area distribution, mean ΔT, and lifetime from overlap tracking between steps, member vs truth | Cold-pool births, deaths and lifetimes per run |
| E0.4 | **Gust-front metrics**: distribution of the 10 m wind convergence −∇·v and of \|∇t_2m\| at object edges; 99th-percentile ratio member/truth | Front sharpness, which an RMS sharpness misses |
| E0.5 | **Spectra on the lattice**: 2-D FFT per triangle sub-lattice, with a window, of `t_2m`, `qv_2m` and `u_10m`; ratio member/truth per wavelength at +10, +50 and +100 min | Shows at which scale energy is lost or added. Replaces the 6-neighbour small-scale ratio |
| E0.6 | **Rain FSS** of `rain_gsp_rate` at 1, 4 and 16 km | Convective cells are the source of new cold pools |

**Done so far:** E0.1 (the "known cells" mask of `analysis/score_phase2.py`), E0.2 (the A1
and warp references, 2a and 2e), and E0.3–E0.5 in `analysis/coldpool_metrics.py`
(below). E0.6 (rain FSS) is still open.

#### Cold-pool metrics of the phase-2 models (E0.3–E0.5)

`analysis/coldpool_metrics.py`, on the 158 test forecasts of 2e; output in
`logs/l7d23_phase2/coldpool_metrics.{csv,log}`. The metrics are computed on the 0.25 km
interior raster, in a region eroded by 10 km (7,080 km²). Cold pools are objects of 8-connected pixels where the
`t_2m` anomaly from the 20 km moving mean is below −0.5 K (or −1 K), of at least 1 km².
An object is born if it overlaps no object of the previous step, neither in place nor
moved by the domain-median displacement (0.5 km tolerance). Spectra: 8 windows of 40 km
with a Hann taper. Fronts: p99 of `|∇t_2m|` and of the 10 m convergence `−∇·v`.

In the truth, cold pools at −0.5 K occur at 1.72 per 1000 km² and cover 2 % of the area
(mean 11 km², mean anomaly −0.67 K); about 3.1 are born per hour per 1000 km². At −1 K:
0.43 per 1000 km², 1.5 births per hour per 1000 km².

| At +60 min | `t_2m` variance 4–8 km (model / truth) | `qv_2m` variance 4–8 km | objects < −0.5 K per 1000 km² | births per h per 1000 km² | pixel hit rate | p99 `\|∇t_2m\|` (model / truth) | p99 `−∇·v` (model / truth) |
|---|---|---|---|---|---|---|---|
| truth | 1 | 1 | 1.72 | 3.1 | 1 | 1 | 1 |
| persistence | 0.99 | 0.98 | 1.72 | 0 | 0.04 | 1.01 | 1.00 |
| warp | 0.98 | 0.91 | 1.72 | 0.9 | 0.04 | 0.98 | 0.94 |
| P-G0, fine-tuned | 0.11 | 0.21 | 0.02 | 0.01 | 0 | 0.34 | 0.48 |
| P-G4 (1 step) | 1.21 | 0.37 | 3.08 | 3.3 | 0.07 | 1.20 | 0.50 |
| P-G4, fine-tuned (1 epoch) | 0.26 | 0.31 | 0.29 | 0.35 | 0.01 | 0.43 | 0.40 |
| P-G4, fine-tuned (3 epochs, 2g) | 0.36 | 0.30 | 0.43 | 0.48 | 0.01 | 0.52 | 0.40 |

Findings:

- **The fine-tuned models lose almost every cold pool within an hour.** P-G4
  (1 epoch) goes from 1.72 to 0.29 objects per 1000 km² by +60 min. Its objects at −1 K
  are gone by +30 min. It has about a tenth of the truth's births. The models without
  the warp (G0) lose all objects within 30 min.
- **The 1-step P-G4 has the right number of objects but in the wrong places:** the
  growing `t_2m` small scales of 2e form spurious objects (hit rate 0.07). The 4-step
  fine-tune removes them and damps the real cold pools with them.
- **The spectra quantify the damping.** P-G4 (1 epoch) keeps about 70 % of the variance
  at 2–40 km at +10 min. At +60 min it keeps 20–35 % for `t_2m` and `u_10m`, 20–50 % for
  `qv_2m`, and less than 10 % below 2 km. Fronts weaken at the same rate. The
  warp keeps more than 90 % of them.
- **The G0 models have grid-scale noise in `u_10m`:** 2 to 6 times the truth's variance
  at 0.5–1 km. P-G4 shows none after fine-tuning.
- **Phase 3 has these targets:** births close to 3 per hour per 1000 km² instead of 0.35,
  spectral ratios of about 1, and a hit rate above that of the 1-step model.
- **Caveats:**
  - The tracking creates some births by itself: the warp shows about 0.9 per hour.
  - With 8 windows, the 16–40 km band is noisy.
  - The raster's linear interpolation smooths everything below about 1 km.
  - Lifetimes cannot be measured from 60-min rollouts.

### Phase 1: boundary (deterministic baseline, cheap)

| ID | Change | Question |
|---|---|---|
| B1 | `num_future_boundary_steps 1` | How much of the long-lead error, and of the cold-pool "fading", is unknown inflow? |
| B2 | B1 + band widened to ~20 km | Does a band of about 3 steps of advection help further? |

The band's information enters the mesh through the extended level-0 mesh. B2 matters most
for G0, with short level-0 reach, and less for G1 and G2.

**Decision:** if B1 clearly helps on the inflow strip, keep future boundaries for all
later phases. They are physically justified for a nested sub-km model.

**What B1 adds:** neural-lam's boundary window is counted from the target time t+1, so
with `num_future_boundary_steps 0` every step already sees the band at t+1. B1 adds the
band at t+2.

**B1 running** (`machines/pipeline.l7d23_phase1_b1.sh`, started 2026-12-15): P-G4 with
`--num_future_boundary_steps 1`, otherwise as the first wave (6 epochs with 1 step, then 1
epoch with 4 steps, `--advect online` for comparability with `p2-g4-ar4`). Then the
6-step test evaluations, and scores against P-G4 in `scores_real_b1.csv`, where the
"known cells" column is the inflow mask.

### Phase 2: transport (deterministic)

**Question:** which graph or model change makes the model move structures ≥ 3 km
correctly, at the lowest cost?

Phase 2 is deterministic, with plain wMSE. Below 3 km there is no deterministic skill at
+10 min (section 1.1), so blurring there is correct, and a spectral loss would only
confuse the comparison. The comparison is made per scale band instead.

#### 2a. Reference without training

| ID | What |
|---|---|
| A1 | **Truth-free advection over the rollout:** shift by `k · d` at lead k, using the displacement from `X_{t-1} → X_t`, scales > 3 km, one damping factor per lead (fitted on training data). Leads +10 to +60 min. The reference row of every phase-2 table |
| A2 | **How steady is `d`?** Compare `d(t+k)` with `d(t)` for k = 1…10. Decides whether G4 can keep `d` from the initial states over a rollout or must re-estimate it each step. Done: 2f |

Both are extensions of `analysis/advection_oracle_scales.py`. A1 needs tiles with
margins up to 6 × 9 km, so use fewer, central tiles at long leads.

#### 2b. T0: can the architecture execute a known shift?

This is a synthetic task that isolates transport from physics and from uncertainty.

- **Input:** `X_t`, plus the displacement `(dx, dy)` as a forcing channel that is
  constant over the domain.
- **Target:** the > 3 km part of `X_t`, shifted by `(dx, dy)`. The small scales are
  removed from the target, so it is fully predictable.
- **Displacement:** drawn per sample, uniform in direction, magnitude 3–9 km.
- **Implementation:** a wrapper around the dataset that replaces the target. It uses the
  same raster and `grid_sample` warp as G4, so the code is shared.

| Run | Graph |
|---|---|
| T0-G0 | G0 |
| T0-G0-pl6 | G0, 6 processor layers |
| T0-G0s | G0, sum aggregation (turned out to be identical to T0-G0, see 2e) |
| T0-G1 | G1 |
| T0-G2 | G2 |

- **Budget:** 1 epoch each (about 25–40 min on the H100).
- **Score:** relative RMSE and std ratio per band (> 6 km, 3–6 km), and as a function of
  the displacement magnitude.
- **Expectation:** if G0 already gets low errors here, the graph can shift and the real
  runs fail for a reason in training. Then G4 and the loss matter more than the graph.
  If G0's error grows with the displacement and G1 or G2 stays low, reach and hops are
  the cause.

G4 is not tested in T0, because it executes the shift by construction.

#### 2c. G-sweep on real data

| Run | Variant | What it tests |
|---|---|---|
| P-G0 | G0 | reference at the same budget as the others |
| P-G0s | G0, sum aggregation | R2 on its own (moot: `hi_lam` already sums, see 2e) |
| P-G1 | G1 | reach for 3–9 km at level 1 |
| P-G2 | G2 | flat multimesh against the hierarchy |
| P-G4 | G4 on G0 | explicit transport |
| P-G4b | G4 with the learned correction `δd` | whether a learned correction of `d` helps |
| P-G5 | G4 on G1 | whether graph reach still adds anything once transport is explicit |

- **Training:** wMSE, 6 epochs with 1 step, then 1 epoch with 4 steps. The same seed
  and learning rate schedule for all runs.
- **Order:** run P-G4 and P-G0 first, in parallel with T0. G4 does not depend on T0.
  Run P-G1, P-G2 and P-G5 only if T0 shows a graph effect.
- **Scores:**
  - relative RMSE and std ratio per band (> 6 km, 3–6 km, < 3 km), at +10, +30 and
    +60 min;
  - whole-field RMSE, with and without the inflow strip (E0.1);
  - for each run, the gap to A1 at the same lead.
- **Success:** for `qv_2m` and `u_10m` at +10 min, the > 6 km and 3–6 km bands are at
  or below A1 (about 0.42 and 0.74 for `qv_2m`; 0.55 and 0.80 for `u_10m`), and they
  stay there at +60 min. `t_2m` is not worse than P-G0.
- **Decision:** take the cheapest variant within about 5 % of the best into phase 3.

#### 2d. Code for phase 2

| Part | Where | Needed for | Status |
|---|---|---|---|
| `--dilate LEVEL:S1,S2,…` | `src/build_icon_graph.py` | G1 | done |
| `--flat-multimesh` (merge tree levels into the level-0 node set) | `src/build_icon_graph.py` | G2 | done |
| flat graphs in `load_graph` (the non-hierarchical branch failed) | `neural_lam/graph_data.py` | G2 | fixed |
| `GridRaster`: cells ↔ 0.25 km raster (Delaunay weights), bilinear sampling, `warp` | `neural_lam/warp.py` | T0, G4 | done, tested |
| `DisplacementEstimator`: FFT cross-correlation per tile on the raster | `neural_lam/warp.py` | G4 | done, tested |
| `--advect {none,fixed,online}` and the Lagrangian residual | neural-lam `base_graph_model.py` | G4 | done |
| `--synthetic_shift MIN MAX` target wrapper (`SyntheticShiftDataset`) | neural-lam `weather_dataset.py` | T0 | done |
| band scores for rollouts, A1, T0 scores | `analysis/score_phase2.py` | all | done |
| A2: steadiness of `d`, fixed/online/oracle-`d` warps | `analysis/displacement_steadiness.py` | A2 | done |
| `--directional`: along, across and size of `d` per edge, embedded and added to every edge set | neural-lam `directional.py`, `base_graph_model.py`, `base_hi_graph_model.py`, `graph_lam.py` | 2i | done, tested |
| `equi_hi_lam`: SO(2)-equivariant scalar + vector message passing on the hierarchical mesh, semi-Lagrangian transport blocks (`--equi_transport_levels`, `--equi_transport_fixed_disp`) | neural-lam worktree `neural-lam-equivariant` (branch `feat/equivariant-mp`): `equivariant.py`, `models/equi_hi_lam.py`, `train_model.py` | 2j | done, tested |
| `--equi_no_warp`: with `--advect`, estimated displacement as input and transport `D` (per mesh node), no warp | neural-lam branch `feat/equivariant-mp`: `equivariant.py` (`mesh_displacements`), `models/equi_hi_lam.py`, `train_model.py` | 2k | done, tested |
| dense displacement oracle: `D` fitted through the warp on 20–2.5 km control grids | `analysis/dense_displacement_oracle.py` | 2h | done |

**`--advect`** (graph models; needs `--num_past_boundary_steps 2`):

- **What the model does at each step.**
  - It estimates the displacement `d` from `X_{t-1}` and `X_t` with
    `DisplacementEstimator`, over the interior and the band, using the correlation of
    `--advect_vars` (default `qv_2m u_10m v_10m t_2m`).
  - It warps `X_t` by `d`.
  - It adds `W(X_t)` and `d / 5 km` to the grid inputs. This is +10 + 2 channels.
  - It predicts `X_{t+1} = W(X_t) + Δ`, with the output clamping applied around
    `W(X_t)`.
- **The two modes.** `online` re-estimates `d` at every rollout step, from the model's
  own last two states. `fixed` estimates `d` once, from the initial states, and keeps it
  for the whole rollout. Which one is right depends on A2.
- **Where the band state comes from.** The band state at `t-1` and `t` is taken from the
  windowed boundary forcing. For the step that predicts `t+1`, window −2 is `t-1` and
  window −1 is `t` (checked on the data). It is converted to the standardization of
  the interior. The column map is in the graph payload (`advect_bnd_*`), so it holds
  for each domain.
- **Raster and estimator.** They are built once per domain and device. This takes
  about 4 s.
- **Checked on 9 test forecasts.** At +10 min, the untrained model's `W(X_t)` has an
  RMSE of 0.32 / 0.41 / 0.27 (`qv_2m` / `t_2m` / `u_10m`). Persistence has
  0.71 / 0.80 / 0.55.

**`--synthetic_shift MIN MAX`** (T0; `--synthetic_lowpass_km`, default 3):

- **The task.** For each sample, `d` is drawn with a uniform direction and a magnitude
  uniform in [MIN, MAX] km per step. `S_j` is `X_t` moved by `j·d`, low-passed above
  3 km for `j ≥ 1`.
  - init = (`S_-1`, `S_0`);
  - target k = `S_k`;
  - the state variables in the boundary forcing are replaced by `S_j` at the matching
    time;
  - `d / 5 km` is added as two forcing channels.
- **Splits.** The task replaces all splits. In val and test, `d` is fixed per sample,
  given by `SyntheticShiftDataset.displacement(idx)` with seed 0. This is needed to
  score against `|d|`.
- **Limitation at lead ≥ 2.** From lead 2 on, the shift `k·d` can reach beyond the
  12.8 km band. There the target keeps the low-passed field without a shift. Score
  multi-step T0 only on cells whose departure point lies inside interior + band.
  Train T0 with 1 step.

Example (P-G4 and T0-G0, with the settings of the other phase-2 runs):

```
python -m neural_lam.train_model $COMMON --graph_names icon_tree123ext_l7_domain23_hierarchical \
    --num_past_boundary_steps 2 --advect online ...
python -m neural_lam.train_model $COMMON --graph_names icon_tree123ext_l7_domain23_hierarchical \
    --num_past_boundary_steps 2 --synthetic_shift 3 9 --epochs 1 ...
```

**First wave:** `machines/pipeline.l7d23_phase2_transport.sh`. It runs P-G0 and P-G4
(6 epochs with 1 step, then 1 epoch with 4 steps, then test rollouts to +60 min) in
parallel with the T0 runs T0-G0, T0-G0-pl6, T0-G0s, T0-G1 and T0-G2. `SMOKE=1` runs the
whole chain in a few minutes. In the smoke run, T0-G2 (`graph_lam`) hit the known
loader teardown abort after its 5 limited batches; its checkpoint and test evaluation
were fine. The full run (2026-12-14/15, 13 h on one H100 with the three branches in
parallel) had no failures; results in 2e.

**Built graphs** (in `data/graph`, not tracked by DVC):

- G1 `icon_tree123ext_dil1-235_2-23_l7_domain23_hierarchical`
  (`--tree-levels 1 2 3 --dilate 1:2,3,5 2:2,3`)
- G2 `icon_tree1234ext_multimesh_l7_domain23` (`--tree-levels 1 2 3 4 --flat-multimesh`)

Both trained for 20 batches: G1 with `hi_lam`, G2 with `graph_lam` (1.7 M parameters with
4 processor layers, against 8.2 M for `hi_lam`).

**Warp module check** (`analysis/warp_advection_check.py`, the same 27 test forecasts,
+10 min). The displacement is estimated from `X_{t-1}` and `X_t` over interior + band;
`X_t` is then warped by it. This takes 32 ms per step on the H100.

| | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| RMSE in std units, baseline model | 0.67 | 0.47 | 0.43 |
| RMSE in std units, persistence | 0.70 | 0.69 | 0.51 |
| RMSE in std units, **warp, undamped** | **0.29** | **0.35** | **0.24** |
| within-tile rel. RMSE, numpy "past d, global a" (section 1.1) | 0.60 | 0.87 | 0.66 |
| within-tile rel. RMSE, warp, one damping factor | **0.55** | **0.63** | **0.61** |
| within-tile rel. RMSE, advection oracle (truth displacement) | 0.56 | 0.80 | 0.61 |

At +10 min, the warp without any training halves the RMSE of the trained model. It is
better than the numpy version, most of all for `t_2m`, because the displacement:

- comes from four variables together;
- is smooth and sub-pixel;
- is interpolated to each cell instead of one integer shift per tile.

Without using the truth, it matches the advection oracle. This makes P-G4 the first run
to do.

#### 2e. Results of the first wave

Scores from `analysis/score_phase2.py` (every 10th test forecast, 158 forecasts; 49
overlapping 20 km tiles at least 5 km inside the interior). Predictions, scores and
tables are in `logs/l7d23_phase2/` (`pred_*.zarr`, `scores_{real,synthetic}.csv`,
`score_{real,synthetic}.log`). The tiles cover more of the domain than the central
tiles of section 1.1, so the band scores here are not directly comparable with the
numbers there; compare against the A1 and persistence rows of the same table.

Note on the losses logged during training: validation (12–19 February) and test
(1–12 February) are different periods, and the test losses are about 2–3 times lower.

**Real data: RMSE in training std at +10 / +30 / +60 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| persistence | 0.71 / 0.75 / 0.78 | 0.69 / 0.81 / 0.84 | 0.51 / 0.53 / 0.55 |
| A1 (`X_t` > 3 km moved by `k · d`, truth-free) | 0.30 / 0.49 / 0.62 | 0.33 / 0.59 / 0.75 | 0.23 / 0.39 / 0.48 |
| warp (all scales moved by `k · d`) | 0.31 / 0.54 / 0.67 | 0.36 / 0.62 / 0.78 | 0.24 / 0.42 / 0.51 |
| P-G0 | 0.69 / 0.85 / 1.01 | 0.60 / 0.68 / 0.74 | 0.49 / 0.59 / 0.74 |
| P-G0, fine-tuned with 4 steps | 0.68 / 0.83 / 0.98 | 0.60 / 0.68 / 0.73 | 0.49 / 0.59 / 0.70 |
| P-G4 (`--advect online`) | 0.29 / 0.45 / 0.54 | 0.33 / 0.51 / 0.68 | 0.23 / 0.35 / 0.42 |
| P-G4, fine-tuned with 4 steps | 0.30 / 0.45 / 0.53 | 0.33 / 0.49 / 0.58 | 0.23 / 0.35 / 0.40 |

Restricting to the "known" cells (inflow mask of E0.1, departure point by the mean
10 m wind inside interior + band) changes these by at most 0.03 up to +60 min.

**Real data: band > 6 km, relative RMSE (std ratio) at +10 / +60 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| A1 | 0.39 (0.95) / 1.11 (0.95) | 0.46 (0.97) / 1.29 (0.98) | 0.50 (0.94) / 1.26 (0.95) |
| A1 damped (one factor per lead) | 0.39 / 0.94 | 0.45 / 0.99 | 0.50 / 0.99 |
| P-G0 | 1.05 (0.52) / 1.13 (0.55) | 1.00 (0.56) / 1.06 (0.39) | 1.05 (0.56) / 1.13 (0.54) |
| P-G4 | 0.38 (0.91) / 0.93 (0.72) | 0.41 (0.88) / 1.09 (0.86) | 0.49 (0.86) / 1.07 (0.66) |
| P-G4, fine-tuned | 0.38 (0.90) / 0.92 (0.67) | 0.42 (0.87) / 1.00 (0.53) | 0.49 (0.84) / 1.00 (0.53) |

Findings on real data:

- **P-G0 is worse than persistence** for `qv_2m` and `u_10m` from +30 min. It keeps half
  of the variance at every scale (std ratio 0.4–0.55) and has no skill above 6 km
  (relative RMSE ≥ 1). This repeats section 1.1 for the rollout.
- **Most of P-G4's gain is the warp.** The truth-free A1 alone has 1.6–2.3 times lower
  RMSE than P-G0 for `qv_2m` and `u_10m`; P-G4's learned correction lowers it by another
  8–13 % at +30 to +60 min and by almost nothing at +10 min.
- **The 4-step fine-tuning matters for P-G4's `t_2m`**, although the mean test loss
  hardly changed (0.761 → 0.764). Without it, the `t_2m` small scales of P-G4 grow over
  the rollout (std ratio 3–6 km 1.16, < 3 km 1.19 at +60 min). With it, `t_2m` RMSE at
  +60 min drops from 0.68 to 0.58, better than P-G0 (0.74).
- **Success criterion of 2c:** at +10 min, the > 6 km band of P-G4 is at A1 for
  `qv_2m` and `u_10m` and below it for `t_2m`. At +60 min, nothing (A1 included) has
  skill above 6 km (relative RMSE about 1). A2 (2f) shows that this is not because
  the displacement drifts: even the true displacement at every step keeps little of it.

**T0: synthetic shift, relative RMSE > 3 km (std ratio) at +10 / +30 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| persistence | 1.40 (1.10) / 1.50 (1.10) | 1.25 (1.05) / 1.45 (1.06) | 1.43 (1.11) / 1.51 (1.12) |
| T0-G0 | 1.13 (0.62) / 1.12 (0.50) | 1.04 (0.68) / 1.12 (0.54) | 1.13 (0.59) / 1.12 (0.49) |
| T0-G0-pl6 | 1.12 (0.61) / 1.12 (0.49) | 1.02 (0.63) / 1.11 (0.51) | 1.14 (0.62) / 1.14 (0.53) |
| T0-G0s | 1.13 (0.61) / 1.12 (0.50) | 1.02 (0.60) / 1.09 (0.47) | 1.14 (0.62) / 1.13 (0.53) |
| T0-G1 | 1.13 (0.60) / 1.11 (0.48) | 1.03 (0.65) / 1.13 (0.54) | 1.13 (0.60) / 1.12 (0.50) |
| T0-G2 | 1.12 (0.59) / 1.11 (0.47) | 1.02 (0.60) / 1.11 (0.52) | 1.12 (0.57) / 1.11 (0.48) |

A forecast of zero anomaly has relative RMSE 1. The target is reproduced exactly by
moving `X_t` by `k · d` (checked in the script, max difference 6e-7).

Findings on T0:

- **No graph executes the shift after 1 epoch, although `d` is an input.** All are
  worse than a zero anomaly above 3 km, with half the variance. The graphs differ by
  less than 0.03. Their error grows only slightly with the displacement magnitude
  (`qv_2m` at +10 min: 1.08 for 3–5 km, 1.16 for 7–9 km).
- **The forecasts are not moved at all.** Fitting the multiple `s` of `d` for which
  `X_t` > 3 km moved by `s · k · d` is closest to the forecast gives `s = 0` for every
  run, lead and variable (T0-G2, `qv_2m` at +10 min: a tie between 0 and −1). The models
  smooth `X_t` in place. Every RMSE curve over `s` has a second, weaker minimum at
  `s = −1`, which is `X_{t-1}`, the other input state; nothing points towards `s = 1`.
- The differences in validation loss between the T0 runs (0.53–0.65) come from how well
  they smooth, not from transport.
- **T0-G0s is not a sum-aggregation test.** `--mesh_aggr` is passed only to the
  processor of `graph_lam`. In `hi_lam` every InteractionNet (g2m, m2g, same-level, up,
  down) uses the default sum aggregation, and `--mesh_aggr mean` in the pipelines is
  ignored. T0-G0 and T0-G0s are therefore the same configuration with the same seed
  (11). Their differences come from non-deterministic GPU training in bf16 and measure
  run-to-run noise: up to 0.02 in relative RMSE and up to 0.08 in std ratio (`t_2m` at
  +10 min: 0.68 against 0.60). Of the T0 runs only T0-G2 (`graph_lam`) used mean
  aggregation, and it is no different from the others. R2 was met in all `hi_lam` runs,
  including P-G0 and P-G4.
- **Decision (2c):** T0 shows no graph effect, so P-G1, P-G2 and P-G5 are not run.
  Reach and hops are not what keeps the model from moving structures. A message-passing
  layer can shift a field only by weighting messages with the projection of the edge
  vector on `d`; the models could learn this from the edge features, but do not at this
  budget. Explicit transport (G4) is the way forward.

#### 2f. A2: how steady is the displacement?

`analysis/displacement_steadiness.py`, on the same 158 test forecasts; output in
`logs/l7d23_phase2/displacement_steadiness.{csv,log}`. `d_k` is the displacement per
step that the estimator of `--advect` finds from the truth `X_{t+k-1} → X_{t+k}`; `d_0`
is the one a forecast knows at its start. RMS `|d_0|` is 5.9 km per 10 min.

**The truth displacement against `d_0`:**

| Lead | +10 | +30 | +60 | +100 min |
|---|---|---|---|---|
| median `\|d_k − d_0\|` per cell (km per step) | 0.12 | 0.25 | 0.37 | 0.49 |
| RMS `\|d_k − d_0\|` / RMS `\|d_0\|` | 0.14 | 0.20 | 0.21 | 0.21 |
| median position error of keeping `d_0` (km) | 0.1 | 0.5 | 1.4 | 3.0 |
| p90 position error of keeping `d_0` (km) | 0.4 | 1.5 | 3.2 | 6.1 |

The position error is `|Σ_{j≤k} d_j − k d_0|`. After an hour, a fixed `d_0` puts half
the cells within 1.4 km of where the true displacement would, small against the > 6 km
structures. The RMS difference is larger than the median because of a few tiles.

**The displacement used at step k against the truth `d_k`** (RMS vector error, km per
step): fixed `d_0` 0.80 / 1.19 / 1.22 at +10 / +30 / +60 min; re-estimated online from
the warp-only chain 0.80 / 0.97 / 1.06; re-estimated online from the P-G4 forecasts (what
`--advect online` does) 0.80 / 1.00 / 1.07.

**Forecasts made only by moving `X_t` step by step** (band from the boundary data at
each step, as `--advect`), `qv_2m`:

| Forecast | RMSE +10 / +30 / +60 | > 6 km rel. RMSE (std ratio) +10 / +60 |
|---|---|---|
| persistence | 0.71 / 0.75 / 0.78 | 1.29 / 1.40 |
| warp, fixed `d_0` | 0.31 / 0.49 / 0.59 | 0.39 (0.99) / 1.08 (0.97) |
| warp, online `d` | 0.31 / 0.49 / 0.59 | 0.39 (0.99) / 1.07 (0.97) |
| warp, true `d_k` at every step (uses the truth) | 0.30 / 0.48 / 0.57 | 0.39 (1.00) / 1.03 (0.99) |
| P-G4, fine-tuned | 0.30 / 0.45 / 0.53 | 0.38 (0.90) / 0.92 (0.67) |

`t_2m` and `u_10m` show the same: the true `d_k` lowers the RMSE at +60 min by 0.01–0.02
against fixed `d_0`, and online and fixed differ by at most 0.01 at every lead.

Findings:

- **`d` is steady over an hour**, and keeping `d_0` costs little. Online re-estimation
  is a bit closer to the true `d_k` but makes no difference to the forecast. `fixed` is
  as good as `online` and needs one estimate per rollout instead of one per step.
- **A better displacement would not keep the skill.** With the true `d_k`, the > 6 km
  relative RMSE of `qv_2m` at +60 min only goes from 1.08 to 1.03. The loss of skill at
  long leads comes from the structures changing (cold pools forming, spreading and
  decaying), not from moving them to the wrong place.
- **P-G4's learned correction is mostly a damping.** The warps keep the full variance
  while losing correlation; P-G4 lowers the > 6 km std ratio from 0.90 at +10 min to
  0.67 at +60 min, the MSE-optimal response to what it cannot predict. Its > 6 km score
  at +60 min (0.92) is about that of A1 with the fitted damping factor (0.94, 2e).
- **Caveats:** `d_k` comes from the same estimator (20 km tiles every 5 km, smoothed),
  so "true `d_k`" is the oracle for motion at tile scale only; the divergent outflow of a
  cold pool below about 10 km is not represented. The estimator's noise is part of
  `d_k − d_0`, so `d` is if anything steadier than measured.

#### 2g. Longer 4-step fine-tune of P-G4

`machines/pipeline.l7d23_phase2_g4_finetune.sh` (6 h on one GPU): starting from the
1-step P-G4, 3 epochs with 4 steps and a cosine lr from 1e-4 to 1e-5 (`p2-g4-ar4x3`). The
first fine-tune ran 1 epoch at a constant lr of 1e-4. Both used `--advect online`. Each was
evaluated on the same 158 test forecasts; the scores are in
`logs/l7d23_phase2/{scores_real_g4ft.csv,score_real_g4ft.log}`.

| +10 / +30 / +60 min | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| RMSE, 1 epoch | 0.30 / 0.45 / 0.53 | 0.33 / 0.49 / 0.58 | 0.23 / 0.35 / 0.40 |
| RMSE, 3 epochs | 0.30 / 0.45 / 0.53 | 0.33 / 0.49 / 0.61 | 0.23 / 0.35 / 0.40 |
| > 6 km rel. RMSE (std ratio) at +60, 1 epoch | 0.92 (0.67) | 1.00 (0.53) | 1.00 (0.53) |
| > 6 km rel. RMSE (std ratio) at +60, 3 epochs | 0.92 (0.65) | 1.01 (0.59) | 1.01 (0.55) |

Findings:

- **The longer fine-tune gains nothing.** `qv_2m` and `u_10m` change by at most 0.005
  in RMSE at any lead.
- **`t_2m` gets worse after 30 min:** RMSE at +60 min rises from 0.58 to 0.61, and the
  3–6 km relative RMSE from 1.12 to 1.16. The model damps `t_2m` less (std ratio < 3 km at
  +60 min: 0.43 → 0.53), but the extra detail is not in the right places.
- The one epoch of 4-step training already gave the whole gain. The 1-epoch model
  (`p2-g4-ar4`) remains the starting model for phase 3.

#### 2h. Dense displacement oracle: is finer motion worth resolving?

A2 can only see motion at the scale of the estimator's 20 km tiles, and the divergent
outflow of a cold pool below about 10 km is not part of it. A finer displacement field
would need explicit transport in the model: vector variables, a learned per-cell `δd`,
or an equivariant processor. This oracle measures what such a field could gain at best.

`analysis/dense_displacement_oracle.py`, on the same 158 test forecasts as A2. Output
is in `logs/l7d23_phase2/dense_displacement_oracle{,_no_t2m}.{csv,log}`.

- **The fit.** For each truth step `X_{t+k-1} → X_{t+k}`, a displacement field `D_k` on
  a regular control grid (bilinear between control points) is fitted by gradient descent
  through the differentiable warp (`GridRaster.warp_raster`). It minimizes the MSE of
  the warped state against the truth over the interior, on low-passed fields (3 km for
  control spacings ≥ 10 km, 1.5 km below). The fit starts from the tile `d_k` of A2 and
  goes coarse to fine: 20, 10, 5 and 2.5 km, each spacing starting from the previous
  result.
- **The forecasts.** As the A2 chains: `X_t` moved step by step by `D_k`, with the band
  from the boundary data at each step.
- **Two checks against fitting that is not transport.** A fine field can also stretch
  and squeeze structures, which mimics growth and decay.
  - *Truth-free*: `D_0` fitted the same way to `X_{t-1} → X_t`, which a forecast knows
    at its start, and kept over the rollout (the dense counterpart of `--advect fixed`).
  - *Held-out variable*: `D` fitted on `qv_2m`, `u_10m` and `v_10m` only, and scored on
    `t_2m`, which the fit did not see.

**The fit:** the RMS of `D − d_k` is 0.4 / 0.7 / 0.9 / 1.0 km per step for 20 / 10 / 5 /
2.5 km (RMS `|d_k|` 5.9 km). The one-step RMSE of the 1.5 km low-passed fields is 0.59
without motion, 0.26 with the tile `d_k`, 0.21 with the 5 km field and 0.18 with the
2.5 km field.

**Fitted on all four variables: > 6 km relative RMSE at +10 / +30 / +60 min**

| Displacement | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| fixed tile `d_0` (truth-free) | 0.39 / 0.79 / 1.08 | 0.47 / 0.96 / 1.27 | 0.52 / 0.99 / 1.25 |
| tile `d_k` (A2 oracle) | 0.39 / 0.77 / 1.03 | 0.46 / 0.91 / 1.23 | 0.50 / 0.94 / 1.21 |
| dense 20 km | 0.38 / 0.76 / 1.01 | 0.44 / 0.88 / 1.19 | 0.50 / 0.93 / 1.20 |
| dense 10 km | 0.37 / 0.74 / 1.00 | 0.40 / 0.83 / 1.18 | 0.47 / 0.90 / 1.21 |
| dense 5 km | 0.33 / 0.69 / 0.96 | 0.34 / 0.75 / 1.11 | 0.43 / 0.86 / 1.19 |
| dense 2.5 km | 0.26 / 0.58 / 0.82 | 0.26 / 0.59 / 0.92 | 0.37 / 0.73 / 1.03 |
| dense 5 km, fixed `D_0` (truth-free) | 0.45 / 0.84 / 1.10 | 0.54 / 1.02 / 1.29 | 0.59 / 1.04 / 1.26 |
| dense 2.5 km, fixed `D_0` (truth-free) | 0.47 / 0.84 / 1.08 | 0.55 / 1.00 / 1.25 | 0.60 / 1.03 / 1.23 |

For RMSE: `qv_2m` at +10 / +30 / +60 min is 0.30 / 0.48 / 0.57 with the tile `d_k`,
0.26 / 0.42 / 0.52 with the 5 km field and 0.22 / 0.36 / 0.45 with the 2.5 km field.
P-G4 fine-tuned has 0.30 / 0.45 / 0.53 (2e).

**`t_2m` held out of the fit: `t_2m` scores at +10 / +30 / +60 min**

| Displacement | > 6 km rel. RMSE | RMSE |
|---|---|---|
| tile `d_k` (A2 oracle) | 0.46 / 0.91 / 1.23 | 0.35 / 0.55 / 0.70 |
| dense 20 km | 0.46 / 0.90 / 1.22 | 0.35 / 0.55 / 0.70 |
| dense 10 km | 0.44 / 0.89 / 1.27 | 0.34 / 0.56 / 0.74 |
| dense 5 km | 0.43 / 0.95 / 1.37 | 0.32 / 0.60 / 0.83 |
| dense 2.5 km | 0.43 / 0.94 / 1.34 | 0.32 / 0.60 / 0.84 |

In the same run, the fitted `qv_2m` still gains as much as before (> 6 km at +60 min:
0.78 with the 2.5 km field).

Findings:

- **Fitted to the truth, finer fields look like a large gain.** Almost all of it
  appears below 10 km: 20 and 10 km fields stay within 0.05 of the tile oracle, while
  the 2.5 km field lowers the > 6 km relative RMSE at +60 min to 0.82 (`qv_2m`) and
  0.92 (`t_2m`).
- **It is not motion that the variables share.** With `t_2m` held out, fields finer than
  20 km make `t_2m` worse than the tile `d_k` from +30 min (> 6 km at +60 min: 1.23 →
  1.34–1.37; RMSE 0.70 → 0.83). Only at +10 min is there a small gain (0.46 → 0.43). The
  fine fields mainly reshape each variable they are fitted to: growth and decay,
  not transport. `t_2m` is the least advective variable (1.1), so this is the
  strictest test, but `qv_2m` and the winds cannot be checked the same way without
  dropping the variables that carry the motion.
- **It cannot be known at the start.** A dense `D_0` from `X_{t-1} → X_t`, kept fixed,
  is worse than the tile `d_0` up to +30 min and equal at +60 min (`qv_2m` > 6 km at
  +10 min: 0.47 with 2.5 km, 0.45 with 5 km, 0.39 with the tile). The fine part of the
  motion does not persist from one step to the next.
- **Decision:** resolving motion below the tile scale gains nothing a forecast could
  use. This confirms dropping P-G4b (2f), and rules out a finer estimator for
  `--advect` and vector or equivariant variables whose purpose would be to carry finer
  transport. With the tile `d` from `--advect`, transport is already resolved
  explicitly. What remains is the evolution of the structures (phase 3).

#### 2i. T0 with directional edge features: can the graph shift once direction is easy?

Section 2e left one explanation for why no graph shifts in T0: a message-passing layer
can shift only by weighting each message by how far its edge points along `d`, and the
models did not find this from the raw edge vector and a constant `d` channel. T0-G0d
hands them that weighting directly.

- **Change (`--directional`, `neural_lam/directional.py`):** for every edge with vector
  `e` (km, tangent plane) and the displacement `d` at the receiver, three features
  `[e·d / L², e×d / L², |d| / L]` with `L = max(|e|, ½ median |e| of the edge set)`
  (the floor handles the zero-length up and down edges). They are embedded by a
  separate MLP per edge set and added to the static edge embedding of g2m, m2g, the
  same-level, up and down edges. `d` comes from the `--synthetic_shift` forcing channel
  (or from `--advect`), as a grid field. On the mesh it is the mean over the g2m edges from
  interior cells (level 0) and over the up edges (higher levels). Features are
  computed in float32, outside autocast. +0.37 M parameters (8.2 M → 8.6 M). 5 unit tests
  in `tests/test_directional.py`.
- **Run:** `machines/pipeline.l7d23_t0_directional.sh`, T0-G0 settings (`hi_lam`, G0, 2
  processor layers, seed 11, 1 epoch), 3-step test rollout, scored with
  `analysis/score_phase2.py synthetic`. Output in `logs/l7d23_phase2/`
  (`pred_t0-g0d.test3.zarr`, `scores_synthetic_directional.csv`,
  `score_synthetic_directional.log`). Training 42 min, evaluation 37 min.

**Relative RMSE > 3 km (std ratio) at +10 / +30 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| T0-G0 | 1.13 (0.62) / 1.12 (0.50) | 1.04 (0.68) / 1.12 (0.54) | 1.13 (0.59) / 1.12 (0.49) |
| T0-G0s (= T0-G0, second run) | 1.13 (0.61) / 1.12 (0.50) | 1.02 (0.60) / 1.09 (0.47) | 1.14 (0.62) / 1.13 (0.53) |
| T0-G0d | 1.14 (0.64) / 1.14 (0.53) | 1.03 (0.66) / 1.14 (0.58) | 1.15 (0.64) / 1.14 (0.54) |

**Best multiple `s` of `d`, and RMSE to `X_t` > 3 km moved by `s · k · d` (`s = 0` /
`s = 1`) at +10 / +30 min**

| Run | `s` | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|---|
| T0-G0 | 0 everywhere | 0.36 / 0.56, 0.51 / 0.67 | 0.29 / 0.55, 0.38 / 0.64 | 0.30 / 0.41, 0.40 / 0.49 |
| T0-G0d | 0 everywhere | 0.34 / 0.56, 0.47 / 0.65 | 0.29 / 0.54, 0.36 / 0.65 | 0.25 / 0.40, 0.37 / 0.48 |

Findings:

- **The directional features do not make the model shift.** `s = 0` for every
  variable and lead: the forecast is still `X_t` smoothed in place, and it is much
  closer to that than to the target. The error still hardly depends on `|d|`
  (`qv_2m` at +10 min: 1.09 for 3–5 km, 1.17 for 7–9 km).
- **The differences to T0-G0 are within the run-to-run noise** measured by T0-G0s
  (2e). T0-G0d is up to 0.02 worse in relative RMSE above 3 km, keeps up to 0.05 more
  variance (except `t_2m` at +10 min), and has 1–3 % lower interior RMSE (`u_10m` at +30 min: 0.475 against
  0.488). That is a slightly better smoother, not a mover.
- **What this rules out:** at this budget, the obstacle is not that the direction of
  `d` is hard to read from the edge features. A shift of 3–9 km in one step needs a
  receiver to pick the value of the sender about `|d|` upstream. With sum aggregation
  over edges of 0.3–3.8 km and an MLP per edge, that means stacking several sharply
  weighted hops in the same direction. One epoch of MSE training does not find that
  solution, because smoothing in place is a much closer local minimum. More epochs,
  equivariant layers or rotation augmentation are what is left to test inside the
  learned model.
- **Decision:** explicit transport (G4, `--advect`) remains the only working way to
  move structures. No P-run with `--directional`.

#### 2j. T0 with equivariant vector channels and transport blocks: can the model learn the shift, and can it execute it?

2i rules out the edge features as the obstacle. This section changes the processor
itself. Every hidden node carries vector channels next to its scalars, and the layers
are rotation-equivariant, so "move along `d`" is the same operation in every direction.
A transport block that can move a level by any `d` in one step is added on top. The model
works on the triangular mesh as it is. Nothing in it needs the raster, so a model
that shifts here would no longer need the raster warp.

- **Model (`equi_hi_lam`, neural-lam worktree `neural-lam-equivariant`, branch
  `feat/equivariant-mp`, `neural_lam/equivariant.py`, `neural_lam/models/equi_hi_lam.py`):**
  the topology of `hi_lam`: g2m, a hierarchical processor with down and up sweeps per
  layer, then m2g.
  - **Inputs:** the vector inputs are the wind at `t` and `t − 1` and `d / 5 km`, as
    complex numbers. Everything else is a scalar, together with `|v|²` of each vector
    input. No absolute position is an input.
  - **Messages:** each message is computed in the frame of its edge and rotated back.
    The edge MLP sees `v·conj(ê)` of the sender and receiver vectors, so it reads
    "along" and "across" the edge directly. Vectors are mixed by complex-linear maps and
    normalised by an equivariant `VectorNorm`.
  - **Outputs:** `u_10m` and `v_10m` come from the vector channels; all other variables
    come from the scalars.
  - **Transport block (`--equi_transport_levels`):** a semi-Lagrangian step on one mesh
    level, applied after the up sweep of every processor layer.
    - Each node reads 4 departure displacements `D_k`, computed from its vector
      channels and zero at the start.
    - It averages its neighbours within 12 km with weights `softmax(−|x_i − x_j − D_k|² / 2σ_k²)`.
      The width `σ_k` is learned.
  - **Tests:** 5 unit tests in `tests/test_equivariant.py`: equivariance of the complex
    linear map, the interaction net and the transport block (learned and fixed `D`),
    and that the kernel moves a field by `D`.
- **Runs** (`machines/pipeline.l7d23_t0_equivariant.sh`, T0-G0 settings: G0, 2
  processor layers, hidden dim 200, 64 vector channels, seed 11, 1 epoch):

  | Run | Transport blocks | Parameters | Training |
  |---|---|---|---|
  | T0-E | none | 13.5 M | 64 min |
  | T0-ET | levels 1 and 2 (1.9 and 3.8 km), after both processor layers, learned `D_k` (initial `σ` 1.0 and 1.9 km) | 14.4 M | 64 min |
  | T0-ETF | as T0-ET, but `D_k = d` for every head (`--equi_transport_fixed_disp`), only after the last processor layer, so that each level is moved by `d` once | 13.9 M | 34 min |

  Scores (3-step test rollout, 158 forecasts) are in `logs/l7d23_phase2/`
  (`pred_t0-e{,t,tf}.test3.zarr`, `scores_synthetic_equivariant.csv`,
  `score_synthetic_equivariant.log`).

**Relative RMSE > 3 km (std ratio) at +10 / +30 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| T0-G0 | 1.13 (0.62) / 1.12 (0.50) | 1.04 (0.68) / 1.12 (0.54) | 1.13 (0.59) / 1.12 (0.49) |
| T0-E | 1.08 (0.54) / 1.09 (0.42) | 0.96 (0.56) / 1.09 (0.47) | 0.97 (0.38) / 1.01 (0.22) |
| T0-ET | 1.08 (0.54) / 1.08 (0.41) | 0.97 (0.60) / 1.11 (0.53) | 0.97 (0.40) / 1.02 (0.25) |
| T0-ETF | **0.87 (0.76) / 0.95 (0.72)** | **0.44 (0.95) / 0.65 (0.93)** | **0.47 (0.95) / 0.73 (0.94)** |

**Best multiple `s` of `d` (+10 / +20 / +30 min), and RMSE to `X_t` > 3 km moved by
`s · k · d` (`s = 0` / `s = 1`) at +10 min**

| Run | `s`: `qv_2m` | `s`: `t_2m` | `s`: `u_10m` | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|---|---|---|
| T0-G0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.36 / 0.56 | 0.29 / 0.55 | 0.30 / 0.41 |
| T0-E | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.42 / 0.54 | 0.34 / 0.51 | 0.28 / 0.31 |
| T0-ET | −1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.45 / 0.55 | 0.32 / 0.51 | 0.28 / 0.31 |
| T0-ETF | **1 / 0 / 1** | **1 / 1 / 1** | **1 / 1 / 1** | 0.48 / **0.44** | 0.53 / **0.27** | 0.37 / **0.18** |

Interior RMSE (training std) at +10 / +30 min: `qv_2m` 0.56 / 0.66 (T0-G0), 0.54 / 0.63
(T0-E), 0.55 / 0.67 (T0-ET), 0.44 / 0.54 (T0-ETF); `t_2m` 0.55 / 0.63, 0.51 / 0.62,
0.51 / 0.64, 0.27 / 0.43; `u_10m` 0.41 / 0.49, 0.31 / 0.33, 0.31 / 0.34, 0.18 / 0.31.

**Learned departure points of T0-ET** (diagnostic,
`analysis/probe_transport_displacements.py`, run with the T0-ET arguments and `--load saved_models/t0-et/last.ckpt`; `D_k` averaged over the nodes of a level on 8
test forecasts, mean `|d|` 6.2 km):

| Block | rms `\|D_k\|` (km), 4 heads | mean component of `D_k` along `d` / `\|d\|` |
|---|---|---|
| layer 1, level 1 | 6.8 – 12.7 | −0.53 to −0.36 |
| layer 1, level 2 | 12.7 – 14.4 | −0.52 to +0.69 |
| layer 2, level 1 | 12.6 – 16.6 | −0.55 to +0.82 |
| layer 2, level 2 | 16.2 – 23.2 | −0.48 to +0.78 |

Findings:

- **Vector channels alone do not make the model shift.** T0-E has `s = 0` everywhere.
  Its lower RMSE than T0-G0 (up to 0.16 lower relative RMSE in `u_10m`, 0.04–0.08 in
  `t_2m` and `qv_2m`) comes from smoothing more: the std ratio of `u_10m` falls to
  0.22–0.38, and the forecast moves further from the shifted field, not closer to it.
- **Learned transport blocks do not find the shift either.** T0-ET is within the
  run-to-run noise of T0-E (2e). Its departure points are 7–23 km rms, against a 6 km
  shift, and many lie at or beyond the 12 km neighbourhood. Their component along `d`
  has no consistent sign across heads, and the across component is as large. The
  blocks have become a non-local mixer. The learned `σ` stayed at its initial
  value (1.0–1.1 and 1.8–1.9 km).
- **With `D = d` given, the same block shifts.** T0-ETF has `s = 1` in 8 of 9
  variable–lead pairs (only `qv_2m` at +20 min stays at 0, by 0.45 against 0.50). It
  roughly halves the relative RMSE above 3 km in `t_2m` and `u_10m` and keeps 93–95 % of their variance. The
  learned kernels became sharper (`σ` 0.82–0.84 km on level 1, 1.49–1.57 km on level
  2), as a sharper interpolation should. So neither the vector processor nor the grid
  path prevents moving structures: the processor carries a shifted mesh state through
  m2g, and the model learns to use it in one epoch. **The obstacle in T0 was always to
  find `D`, not to execute it.**
- **What T0-ETF does not do perfectly:**
  - `qv_2m` gains least: relative RMSE 0.87–0.95 and a std ratio of 0.72–0.76.
  - In all variables the error grows with lead (`t_2m` RMSE to the target 0.27 / 0.35 /
    0.41). Each step interpolates on the 1.9 and 3.8 km levels with a Gaussian
    kernel, so the moved field is smoothed again at every step. The raster warp
    interpolates at 0.35 km.
- **Answer to "does equivariant transport make the warp unnecessary?":** only if `D`
  comes from outside the learned weights. Learned from the vector channels by MSE
  training, it does not converge to the displacement, even in a task where
  the displacement is an input. Given `D`, the transport block does the warp's job on
  the mesh, without the raster. This is the mesh-native alternative to `--advect`.
- **Decision:** keep `--advect` (P-G4) as the transport of the real-data model. The
  candidate to replace the raster is a transport block whose `D` is set from the
  estimated displacement (the FFT `DisplacementEstimator`, as in `--advect fixed`). It
  needs a real-data run, P-ETF against P-G4. It is worth running only if the
  smoothing loss of the mesh interpolation, seen in `qv_2m`, stays below what P-G4
  loses on the raster.

#### 2k. P-ETF: transport on the mesh with the estimated displacement, against P-G4

2j showed that a transport block shifts when it is given `D`. P-ETF gives it the
displacement that P-G4 warps with, on real data, and drops the raster warp.

- **Model:** `equi_hi_lam` as T0-ETF (G0, 2 processor layers, hidden dim 200, 64
  vector channels, transport blocks on levels 1 and 2 after the last processor layer).
  - **Displacement:** estimated at every step from `X_{t−1}`, `X_t` by the same FFT
    estimator as P-G4 (`--advect online`).
  - **No warp (`--equi_no_warp`):** `X_t` is not warped. The displacement is a vector input
    and the departure displacement of every transport head. A mesh node takes the mean of
    the displacements of its g2m senders (level 0) and of its up senders (higher levels).
    The model predicts the tendency relative to `X_t`.
  - **Where the raster is still used:** only inside the displacement estimator.
  - **Parameters:** 13.9 M (P-G4: 8.2 M).
- **Training:** the P-G4 recipe (`machines/pipeline.l7d23_phase2_etf.sh`): 6 epochs with
  1 step (2 h 35 min), then 1 epoch with 4 steps (`p2-etf-ar4`, 1 h 43 min). Each is
  evaluated on 6-step test rollouts (43 min each) and scored with
  `analysis/score_phase2.py real` (`scores_real_etf.csv`, `score_real_etf.log`, 158
  forecasts).

**Interior RMSE (training std) at +10 / +30 / +60 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| P-G4 | 0.29 / 0.45 / 0.54 | 0.33 / 0.51 / 0.68 | 0.23 / 0.35 / 0.42 |
| P-G4-ar4 | 0.30 / 0.45 / **0.53** | 0.33 / 0.49 / 0.58 | 0.23 / 0.35 / 0.40 |
| P-ETF | **0.27** / 0.45 / 0.59 | **0.24** / 0.40 / 0.54 | **0.16** / 0.28 / 0.39 |
| P-ETF-ar4 | 0.29 / **0.43** / 0.55 | 0.25 / **0.38** / **0.52** | 0.17 / **0.28** / **0.36** |

**Relative RMSE > 3 km (std ratio) at +10 / +60 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| P-G4 | 0.45 (0.90) / 0.98 (0.68) | 0.49 (0.87) / 1.16 (0.90) | 0.54 (0.85) / 1.09 (0.63) |
| P-G4-ar4 | 0.45 (0.89) / 0.97 (0.64) | 0.50 (0.86) / 1.02 (0.53) | 0.55 (0.83) / 1.02 (0.51) |
| P-ETF | 0.40 (0.91) / 1.03 (0.83) | 0.34 (0.93) / 0.93 (0.70) | 0.37 (0.92) / 1.00 (0.74) |
| P-ETF-ar4 | 0.43 (0.84) / 0.94 (0.67) | 0.37 (0.89) / 0.89 (0.53) | 0.39 (0.86) / 0.92 (0.56) |

Findings:

- **P-ETF-ar4 beats P-G4-ar4 in `t_2m` and `u_10m` at every lead** (at +10 min the
  1-step P-ETF is lower still). Its interior RMSE is 24 / 22 / 11 % lower in `t_2m` and
  27 / 21 / 10 % lower in `u_10m` (+10 / +30 / +60 min). Above 3 km it is the first
  model with a relative RMSE below 1 at +60 min in all three variables.
- **`qv_2m`: better structures, worse tile means at long leads.** The interior RMSE of
  P-ETF-ar4 is lower than that of P-G4-ar4 up to +40 min (0.478 against 0.485), but 0.02
  higher at +60 min (0.549 against 0.529). Within the 20 km tiles it stays better at
  +60 min in every band (relative RMSE 0.91 against 0.92 above 6 km, 1.03 against 1.09
  for 3–6 km, 1.04 against 1.06 below 3 km). The extra error is therefore in the
  tile means, a drift of the larger scales, and not a loss of structure from
  interpolating on the mesh. The cause is not known.
- **P-ETF-ar4 is smoother at small scales:** its `qv_2m` std ratio for 3–6 km is 0.68 / 0.47
  at +10 / +60 min, against 0.87 / 0.53 for P-G4-ar4. Part of its lower error there is
  damping.
- **The 4-step fine-tuning acts as for P-G4.** It lowers the error from +30 min on, at the
  cost of variance (std ratio > 3 km at +60 min: 0.53–0.67, as P-G4-ar4).
- **The comparison is confounded.** P-ETF changes two things at once: the
  equivariant processor with vector wind, and mesh transport instead of the warp. T0-E
  (2j) showed that the equivariant processor alone lowers the `u_10m` error a lot. So part of the gain,
  especially in `u_10m`, may not come from the transport. Two runs would separate the
  effects (same recipe, about 6 h each):
  - **P-EW:** `equi_hi_lam` with the raster warp (`--advect online` without
    `--equi_no_warp`, no transport blocks), the equivariant processor with P-G4's
    transport;
  - **P-E:** `equi_hi_lam` without displacement or transport, the equivariant processor
    alone.
- **Decision:** a model without the raster warp can match or beat P-G4, so the warp is
  not required; the raster remains only in the displacement estimator. Which of the two
  changes causes the gain stays open until P-EW and P-E have run. All of this is one seed
  per model. P-ETF-ar4 is the candidate start for phase 3, but its cold-pool metrics
  (`analysis/coldpool_metrics.py`) have not been computed, and its `qv_2m` drift needs a
  look first.

#### 2l. P-EW and P-E: processor or transport?

P-ETF (2k) changed the processor and the transport at once. Two controls separate them,
both `equi_hi_lam` on G0 with the P-G4 recipe (`machines/pipeline.l7d23_phase2_equi_controls.sh`,
13.5 M parameters, run in parallel; training 3 h 45 min + 2 h 45 min each):

- **P-EW:** the equivariant processor with P-G4's raster warp (`--advect online`), no
  transport blocks.
- **P-E:** the equivariant processor alone: no displacement, no warp, no transport.

Scores: `scores_real_equi_controls.csv`, `score_real_equi_controls.log` (158 forecasts).

**Interior RMSE (training std) at +10 / +30 / +60 min, after 4-step fine-tuning**

| Run | Processor | Transport | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|---|---|
| P-G0 (1 step) | `hi_lam` | none | 0.69 / 0.85 / 1.01 | 0.60 / 0.68 / 0.74 | 0.49 / 0.59 / 0.74 |
| P-G4-ar4 | `hi_lam` | raster warp | 0.30 / 0.45 / 0.53 | 0.33 / 0.49 / 0.58 | 0.23 / 0.35 / 0.40 |
| P-E-ar4 | equivariant | none | 0.31 / 0.45 / 0.57 | 0.27 / 0.40 / 0.53 | 0.18 / 0.28 / 0.37 |
| P-ETF-ar4 | equivariant | mesh blocks, estimated `D` | 0.29 / 0.43 / 0.55 | 0.25 / 0.38 / 0.52 | 0.17 / 0.28 / 0.36 |
| P-EW-ar4 | equivariant | raster warp | **0.25 / 0.41 / 0.52** | **0.21 / 0.35 / 0.47** | **0.16 / 0.27 / 0.36** |

**Relative RMSE > 3 km (std ratio) at +10 / +60 min, after 4-step fine-tuning**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| P-G4-ar4 | 0.45 (0.89) / 0.97 (0.64) | 0.50 (0.86) / 1.02 (0.53) | 0.55 (0.83) / 1.02 (0.51) |
| P-E-ar4 | 0.47 (0.81) / 0.95 (0.63) | 0.42 (0.87) / 0.91 (0.56) | 0.43 (0.84) / 0.96 (0.58) |
| P-ETF-ar4 | 0.43 (0.84) / 0.94 (0.67) | 0.37 (0.89) / 0.89 (0.53) | 0.39 (0.86) / 0.92 (0.56) |
| P-EW-ar4 | **0.37** (0.91) / **0.91** (0.68) | **0.29** (0.97) / **0.85** (0.67) | **0.37** (0.87) / **0.90** (0.56) |

The 1-step models rank the same way: P-EW is ahead of P-ETF and P-E at every lead and
in every variable.

Findings:

- **Most of P-ETF's gain over P-G4 in `t_2m` and `u_10m` comes from the processor.** P-E,
  with no displacement at all, is 17 / 18 / 9 % below P-G4-ar4 in `t_2m` and 22 / 18 / 8 %
  in `u_10m` (+10 / +30 / +60 min). In `qv_2m` it is level up to +30 min and 8 % worse at
  +60 min.
- **Given the same processor, the raster warp is the better transport.** P-EW-ar4 beats
  P-ETF-ar4 in every variable and lead, most at short leads (`t_2m` 0.21 against 0.25 at
  +10 min, `qv_2m` 0.25 against 0.29). It keeps more variance at scales above 3 km. At
  +60 min the transport adds, over P-E-ar4: in `t_2m` 0.014 (mesh) and 0.060 (warp);
  in `qv_2m` 0.020 and 0.050.
- **P-EW-ar4 is the best phase-2 model** in all three variables at every lead. Against
  P-G4-ar4, its interior RMSE is 16 / 10 / 2 % lower in `qv_2m`, 37 / 29 / 19 % in `t_2m`
  and 32 / 24 / 12 % in `u_10m`.
- **P-E moves structures on real data, which no model did in T0.** Its error is far below
  P-G0's (`t_2m` 0.26 against 0.60 at +10 min, both 1-step models), so it must carry
  structures downstream without being given a displacement. That it learns this here but
  not in T0 fits the training wind: real flow comes from 61–113°, a nearly fixed
  direction, while T0 draws a uniform direction. This is a hypothesis; a check would
  score P-E against `X_t` moved by `s · d` on the real test set, as for T0.
- **Caveats:** one seed per model. `equi_hi_lam` has 13.5–13.9 M parameters against
  8.2 M for `hi_lam`, so part of the processor gain may be capacity. The 6-epoch budget
  is the same for all.
- **Decision (replaces the decision of 2k):** keep the raster warp. Use the equivariant
  processor. P-EW-ar4 is the starting model for phase 3, once its cold-pool metrics
  (`analysis/coldpool_metrics.py`) have been computed. The mesh transport blocks are not
  needed. A transport that does not depend on the raster stays possible but costs
  skill, mainly at short leads.

#### 2m. Does P-E move structures, and what happens to the cold pools?

Two checks after 2l.

- **Movement on real data:** `analysis/score_phase2.py real` now also fits, for every run
  and for the truth, the multiple `s` of `d` for which `X_t` > 3 km moved by `s · k · d`
  is closest to the field (known cells, `s` from −1 to 2 in steps of 0.25). Here `d` is
  the displacement estimated from `X_{t−1}` → `X_t`, as for A1. Output:
  `scores_real_shift.{csv,log}` (158 forecasts).
- **Cold pools, spectra and fronts:** `analysis/coldpool_metrics.py` (E0.3–E0.5, 2b) on
  P-G0, P-G4, P-G4-ar4, P-ETF-ar4, P-E-ar4, P-EW and P-EW-ar4. Output:
  `coldpool_metrics_equi.{csv,log}`.

**Best `s`, and RMSE to `X_t` > 3 km moved by `s · k · d` (`s = 0` / `s = 1`) at +10 / +60 min, `t_2m`**

| Field | Best `s` (all variables, all leads) | +10 min | +60 min |
|---|---|---|---|
| truth | 1 | 0.66 / 0.33 | 0.82 / 0.74 |
| P-G0 | 0 | 0.33 / 0.55 | 0.57 / 0.70 |
| P-G4-ar4 | 1 | 0.57 / 0.14 | 0.66 / 0.49 |
| P-E | 1 | 0.59 / 0.31 | 0.70 / 0.67 |
| P-E-ar4 | 1 | 0.54 / 0.30 | 0.64 / 0.62 |
| P-EW-ar4 | 1 | 0.63 / 0.26 | 0.71 / 0.58 |

**Cold pools (`t_2m` anomaly < −0.5 K) at +10 / +30 / +60 min**

| Run | Objects per 1000 km² | Mean area (km²) | Births per h per 1000 km² | Hit rate | False-alarm ratio |
|---|---|---|---|---|---|
| truth | 1.73 / 1.67 / 1.72 | 11.2 / 11.3 / 10.9 | 3.30 / 2.99 / 3.11 | – | – |
| P-G4 | 1.72 / 2.83 / 3.08 | 7.9 / 5.0 / 5.6 | 2.18 / 6.77 / 3.27 | 0.42 / 0.18 / 0.07 | 0.40 / 0.77 / 0.92 |
| P-G4-ar4 | 1.44 / 0.92 / 0.29 | 9.0 / 5.1 / 4.4 | 1.04 / 0.47 / 0.35 | 0.39 / 0.08 / 0.01 | 0.41 / 0.67 / 0.86 |
| P-ETF-ar4 | 1.22 / 0.52 / 0.12 | 10.4 / 10.6 / 8.6 | 1.91 / 0.58 / 0.23 | 0.49 / 0.18 / 0.03 | 0.24 / 0.40 / 0.52 |
| P-E-ar4 | 1.07 / 0.54 / 0.17 | 10.5 / 11.1 / 8.9 | 1.40 / 0.65 / 0.31 | 0.43 / 0.16 / 0.03 | 0.25 / 0.49 / 0.63 |
| P-EW | 1.49 / 0.88 / 0.40 | 11.9 / 12.7 / 11.1 | 2.53 / 0.99 / 0.64 | **0.66 / 0.30 / 0.08** | 0.27 / 0.50 / 0.68 |
| P-EW-ar4 | 1.40 / 0.86 / 0.32 | 11.5 / 12.1 / 9.9 | 2.22 / 1.02 / 0.40 | 0.61 / 0.30 / 0.07 | 0.26 / 0.47 / 0.60 |

Strong cold pools (< −1 K) per 1000 km² at +10 / +30 / +60 min: truth 0.42 / 0.39 / 0.40,
P-G4-ar4 0.14 / 0.01 / 0.00, P-EW-ar4 0.25 / 0.07 / 0.01, P-EW 0.26 / 0.10 / 0.04.

**`t_2m` spectral ratio forecast / truth at +10 / +60 min**

| Run | 1–2 km | 2–4 km | 4–8 km | 16–40 km |
|---|---|---|---|---|
| P-G4-ar4 | 0.53 / 0.09 | 0.70 / 0.25 | 0.71 / 0.26 | 0.78 / 0.28 |
| P-E-ar4 | 0.41 / 0.18 | 0.33 / 0.14 | 0.53 / 0.16 | 0.86 / 0.39 |
| P-EW-ar4 | 0.39 / 0.04 | 0.49 / 0.10 | 0.72 / 0.19 | 1.02 / 0.56 |

Findings:

- **P-E moves structures by the estimated displacement without being given it.** Its best
  `s` is 1 in every variable and lead, as for the truth and the warp models, and its
  distance to the field moved by `s = 1` is close to the truth's own (`t_2m` 0.31
  against 0.33 at +10 min). P-G0 (`hi_lam`, no warp) stays at `s = 0`. So on real
  data the equivariant processor learns the transport that `hi_lam` could not, and that
  no model learned in T0. This is consistent with the hypothesis of 2l (a nearly fixed
  wind direction), but does not prove it.
- **The equivariant models keep cold pools in the right places but still lose them.**
  P-EW and P-EW-ar4 have the highest hit rate (0.61–0.66 at +10 min, 0.30 at +30 min,
  against 0.39 and 0.08 for P-G4-ar4). Their false-alarm ratio is lower, and the mean
  object area stays at the truth's (10–12 km², P-G4-ar4: 4–9 km²). The object count
  still falls to a fifth of the truth's by +60 min (P-EW-ar4 0.32 against 1.72).
  Births fall from two thirds of the truth's at +10 min to an eighth at +60 min, and
  strong cold pools are almost gone by +30 min.
- **Without the warp, cold pools are lost faster:** P-E-ar4 and P-ETF-ar4 have fewer objects
  and lower hit rates than P-EW-ar4 at every lead. The transport on the mesh does not
  bring back what the raster warp keeps.
- **The 4-step fine-tuning costs cold pools here too.** P-EW has more objects, larger
  ones, more births at +10 and +60 min and more strong cold pools than P-EW-ar4, at a slightly
  higher false-alarm ratio, while P-EW-ar4 has the lower RMSE (2l). P-G4's 1-step model makes
  too many objects in the wrong places (births 6.8 at +30 min); P-EW's does not.
- **Spectra:** the equivariant models keep the large scales (16–40 km) much longer
  (P-EW-ar4 0.56 at +60 min against 0.28) but damp 1–4 km more than P-G4-ar4.
- **Artefact in the wind of all equivariant models:** the `u_10m` spectral ratio at
  0.5–1 km is 3.0–4.3 at +10 min (P-G4-ar4: 0.9). It stays at 4.3–4.5 for P-E-ar4 to
  +60 min and falls to 1.0 for P-EW-ar4. The vector output has excess variance at the
  grid scale. It does not show in the RMSE but needs fixing before phase 3, for
  example by smoothing in the decoder or a small-scale penalty on the wind.
  *Corrected in 2n:* the excess is not specific to the equivariant models. It is a peak at
  the scale of the level-0 mesh (0.7–1.1 km), which the 0.5–1 km band averages with a
  deficit. `hi_lam` has it too (P-G0 10.1 at 0.9–1 km; P-G4-ar4 2.6). The edge frames of
  the equivariant decoder make it 4–7 times larger.
- **Decision:** P-EW-ar4 stays the starting model for phase 3. P-EW (1 step) is the
  alternative if cold-pool structure is valued above RMSE. The grid-scale wind noise
  is the first thing to fix (done in 2n: P-EWi-ar4 replaces P-EW-ar4). Phase 3 has to
  provide the births and the strong cold pools that all deterministic models lose.

**Next for phase 2:**

- P-G4b (a learned correction `δd`) is dropped: even the true displacement gains only
  about 4 % at +60 min. Use `--advect fixed` from now on, unless a later model makes
  structures change in a way that moves them. A finer displacement field does not
  help either (2h).
- Longer 4-step fine-tuning of P-G4: done (2g); it gains nothing.
- Transport is as good as deterministic MSE training can make it. What is left at longer
  leads is the evolution of structures, which phase 3 handles with spread instead of
  damping; P-G4 fine-tuned for 1 epoch with 4 steps (`p2-g4-ar4`) is its starting model.
- T0 with directional edge features (`--directional`): done (2i); the model still
  does not shift.
- Equivariant vector-channel message passing (`equi_hi_lam`): done (2j). It does
  not learn the shift, with or without transport blocks. A transport block given
  `D = d` shifts (T0-ETF, `s = 1`).
- P-ETF (mesh transport with the estimated displacement, no warp): done (2k). It is
  better than P-G4 in `t_2m` and `u_10m`, and in `qv_2m` up to +40 min.
- P-EW and P-E: done (2l). The gain comes mostly from the equivariant processor; with
  it, the raster warp beats the mesh transport. P-EW-ar4 (equivariant processor with the
  warp) is the best phase-2 model and the candidate start for phase 3.
- Movement check and cold pools of the equivariant models: done (2m). P-E shifts by the
  estimated displacement on real data. P-EW-ar4 keeps cold pools in place better than
  P-G4-ar4 but still loses most within an hour. Open: grid-scale noise in the
  equivariant wind output (`u_10m` spectral ratio 3.0–4.3 at 0.5–1 km, +10 min); see 2n.
- The wind artefact: done (2n). It is an imprint of the level-0 mesh (0.95 km) in the decoder.
  The interpolating decoder of P-EWi removes the part from the edge frames. The rest comes from
  interpolating from only 3 mesh nodes, which all GNN decoders here share. Learned weights over
  12 mesh nodes (P-EWk12) do not remove it. Fixed Gaussian weights (P-EWg) remove most of it
  (peak 8× → 1.8× the truth's power) at the same RMSE, and are the wind decoder from here on.
- All-or-nothing cloud (2o): the models never predict clear sky, a quarter of the cells get
  negative `tqc_dia`, and cloud cover triples within an hour. Plan: measure how much the warp
  smears cloud (step 0), then add limits and cloud inputs (P-EWc), then a gate on the state
  (P-EWcg). Done as one run, P-EWcg: cloud and rain now have exact zeros and no negative
  values, and the cloud-mask FSS is at the warp's level. But the gate loses cover at long
  leads, and its loss weight was too high: all other variables are 18–33 % worse at
  +10 min. P-EWcg-w (gate loss weights / 20) brings `t_2m` and `u_10m` back to P-EWg's
  RMSE (`qv_2m` 4–8 % worse), and the cover-keeping gate in evaluation keeps the cloud and
  rain cover at the truth's for the whole hour (cloud-mask FSS 0.82 at 8 km, +60 min, above
  the warp). Cold-pool hit rates and births rise somewhat. P-EWcg-w with the cover gate is
  the base for 2p.
- Variable sets (2p): does predicting cloud and rain improve the other variables and the cold
  pools? Yes, where the convection is (one seed each). Against V0 (6 variables), V2 (P-EWcg-w)
  has 4–7 % lower `t_2m` RMSE and 3–5 % lower wind RMSE near rain, and 1.8–2.4× the cold-pool
  hit rate. Radiation alone (V1) adds almost nothing, and the gate adds to the gain. The cost
  is 3–10 % higher `t_2m` and `lhfl_s` RMSE away from rain and a higher `qv_2m` RMSE everywhere.
  A 1.6× wider V2 does not reduce that cost, so it is not a lack of capacity. Separating the
  variables shows that `tqc_dia` carries the gain: V0 + `tqc_dia` alone is 9–10 % better in
  `t_2m` near rain over the first 30 min, also better than V0 away from rain, and costs a
  quarter of V2's `qv_2m`. Rain keeps cold pools alive for 5 h, but misplaced, which costs
  RMSE; the radiation fields add only cost.

#### 2n. The wind artefact: an imprint of the mesh in the decoder

2m found too much `u_10m` variance at 0.5–1 km in the equivariant models. This section finds
where it comes from, fixes the larger part in the decoder (P-EWi) and finds the source of the
rest.

**Where in the spectrum.** `analysis/fine_spectra.py` computes FFT spectra in 40 km Hann
windows on the 0.25 km raster, with bands of 0.1 km around the mesh scale. The excess is a
narrow peak at 0.7–1.1 km. Below and above it, all models have less variance than the truth.
So the 0.5–1 km band of 2m averaged a peak with a deficit.
Further checks:
- The peak is not a fixed set of cells.
- The predictions are stored at full precision.
- The alternation between up and down triangles is small.

The level-0 mesh edges are 0.95 km long and its rows 0.82 km apart. The peak is at these
scales, and it is also in `hi_lam` without the warp (P-G0).

**`u_10m` spectral ratio forecast / truth at +10 min** (158 forecasts, stride 20; P-G0 and
P-E-ar4 in `fine_spectra_g0_e.csv`, the rest in `fine_spectra_ewi.csv`)

| Run | Decoder | 0.6–0.7 km | 0.7–0.8 km | 0.8–0.9 km | 0.9–1 km | 1–1.1 km | 1.1–1.25 km |
|---|---|---|---|---|---|---|---|
| P-G0 | `hi_lam` | 3.2 | 5.4 | 6.7 | 10.1 | 7.4 | 3.1 |
| P-G4-ar4 | `hi_lam` | 1.2 | 1.9 | 2.2 | 2.6 | 1.9 | 1.0 |
| P-E-ar4 | equivariant, edge frames | 5.9 | 17.3 | 18.4 | 18.2 | 8.1 | 2.3 |
| P-EW-ar4 | equivariant, edge frames | 4.4 | 11.8 | 12.0 | 12.0 | 6.6 | 2.1 |
| P-EWi-ar4 | equivariant, interpolating | 2.6 | 4.1 | 4.5 | 7.5 | 4.7 | 1.6 |

**Source in P-EW-ar4.** `analysis/probe_wind_gridscale.py` runs a model on 8 test forecasts
for one step and splits the `u_10m` tendency of the decoder (m2g) into its parts.
- The decoder's tendency has 3.4 times the truth tendency's power at 0.7–1 km.
- All of it comes from the update `dv` of the grid vectors. The interior input vectors
  passed through add almost nothing.
- Within `dv`, the edge-frame term (`Σ_j A_ij ê_ij` over the 3 incoming edges) has 6 % of
  its power at 0.7–1 km, against 0.07 % for the sender term (`Σ_j g_ij V v_j`).

The edge frames are the cause. Each cell sums learned coefficients times the unit vectors to
the 3 corners of its triangle. These directions jump from one triangle to the next, so the
field jumps at every triangle edge. The vector normalisation after it, computed per cell,
peaks at the same scale.

**Fix: an interpolating decoder** (`--equi_m2g_vectors interp`, neural-lam branch
`feat/equivariant-mp`).
- The grid vector update is `dv_i = V' Σ_j w_ij V v_j`, with weights `w_ij` from a softmax
  over the incoming edges of `i`, per channel, on a learned logit of the edge's invariants.
- There is no edge-frame term, gate or normalisation. The decoded vectors are a convex
  combination of the mesh vectors.
- It stays equivariant. A uniform mesh field decodes to a uniform grid field: spread below
  1e-4, against more than 0.05 with the edge frames (tests in `tests/test_equivariant.py`).
- The scalar decoder is unchanged.

P-EWi is P-EW with this decoder, trained with the same recipe
(`machines/pipeline.l7d23_phase2_ewi.sh`; training 2 h 25 min, fine-tuning 1 h 40 min).
Outputs: `scores_real_ewi.csv`, `fine_spectra_ewi.csv`, `coldpool_metrics_ewi.csv`.

**Spectral ratio forecast / truth at +10 / +60 min, edge frames → interpolating**

| Variable, band | P-EW → P-EWi | P-EW-ar4 → P-EWi-ar4 |
|---|---|---|
| `u_10m` 0.7–0.8 km | 11.1 / 5.6 → 4.9 / 2.5 | 11.8 / 4.5 → 4.1 / 1.3 |
| `u_10m` 0.8–0.9 km | 13.0 / 7.6 → 5.1 / 2.8 | 12.0 / 4.9 → 4.5 / 1.5 |
| `u_10m` 0.9–1 km | 12.6 / 6.0 → 8.6 / 4.6 | 12.0 / 3.2 → 7.5 / 2.4 |
| `v_10m` 0.8–0.9 km | 6.3 / 4.1 → 2.7 / 1.5 | 5.8 / 2.5 → 2.3 / 0.7 |
| `v_10m` 0.9–1 km | 6.9 / 3.1 → 4.9 / 2.5 | 6.7 / 1.5 → 4.3 / 1.2 |
| `t_2m` 0.7–0.8 km | 1.49 / 0.40 → 0.85 / 0.19 | 1.30 / 0.23 → 0.71 / 0.05 |

**Interior RMSE (training std) at +10 / +30 / +60 min**

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| P-EW | 0.243 / 0.422 / 0.550 | 0.202 / 0.365 / 0.494 | 0.152 / 0.271 / 0.373 |
| P-EWi | 0.238 / 0.422 / 0.559 | 0.203 / 0.369 / 0.504 | 0.149 / 0.270 / 0.375 |
| P-EW-ar4 | 0.249 / 0.405 / 0.519 | 0.208 / 0.349 / **0.469** | 0.157 / 0.266 / 0.357 |
| P-EWi-ar4 | **0.243 / 0.397 / 0.505** | **0.206 / 0.348** / 0.476 | **0.154 / 0.261 / 0.350** |

**Cold pools (< −0.5 K) at +10 / +30 / +60 min**

| Run | Objects per 1000 km² | Births per h per 1000 km² | Hit rate | False-alarm ratio |
|---|---|---|---|---|
| truth | 1.73 / 1.67 / 1.72 | 3.30 / 2.99 / 3.11 | – | – |
| P-EW | 1.49 / 0.88 / 0.40 | 2.53 / 0.99 / 0.64 | 0.66 / 0.30 / 0.08 | 0.27 / 0.50 / 0.68 |
| P-EWi | 1.48 / 0.90 / 0.56 | 2.51 / 1.09 / 0.97 | 0.66 / 0.29 / 0.10 | 0.27 / 0.50 / 0.70 |
| P-EW-ar4 | 1.40 / 0.86 / 0.32 | 2.22 / 1.02 / 0.40 | 0.61 / 0.30 / 0.07 | 0.26 / 0.47 / 0.60 |
| P-EWi-ar4 | 1.33 / 0.75 / 0.29 | 2.02 / 0.74 / 0.27 | 0.60 / 0.28 / 0.07 | 0.25 / 0.45 / 0.59 |

**Source of the rest.** The probe on P-EWi-ar4 (8 test forecasts, one step) gives the power
of the `u_10m` tendency parts. The last column is the 0.9–1 km band relative to the 4–10 km
band, which is how sharply each field shows the mesh. The "truth through the decoder" rows
take the truth tendency, average it onto the level-0 mesh nodes along the g2m edges, and
interpolate it back with the given m2g weights.

| Field | 0.9–1 km | 1–1.1 km | 4–10 km | 0.9–1 / 4–10 |
|---|---|---|---|---|
| truth tendency | 1.0 | 2.4 | 1.6e5 | 0.6e-5 |
| warp increment (warped `X_t` − `X_t`) | 0.95 | 1.8 | 1.6e5 | 0.6e-5 |
| decoder update `dv` | 2.5 | 4.2 | 1.0e4 | 25e-5 |
| truth through the decoder, learned weights | 34 | 14 | 1.2e5 | 29e-5 |
| truth through the decoder, inverse-distance weights | 46 | 63 | 1.2e5 | 38e-5 |
| truth through the decoder, uniform weights | 172 | 97 | 1.1e5 | 150e-5 |

Findings:

- **The edge frames caused most of the artefact.** Without them the `u_10m` peak at
  0.7–0.9 km falls to about a third (P-EWi-ar4 4.1–4.5 at +10 min against 11.8–12.0).
  The excess in `t_2m` and `qv_2m` at 0.7–0.9 km also goes (P-EWi-ar4 `t_2m` 0.71 against
  1.30), although their decoder did not change. The scalar decoder reads the decoded
  vectors through their invariants, so the imprint had reached them too.
- **The interpolating decoder costs nothing.**
  - P-EWi-ar4 has the lowest RMSE in `qv_2m` and `u_10m` at every lead, 3 % lower than
    P-EW-ar4 in `qv_2m` at +60 min. `t_2m` is equal up to +30 min and 1.5 % worse at
    +60 min.
  - The relative RMSE above 3 km is equal (`u_10m` 0.37 / 0.90 at +10 / +60 min for both),
    and so is the best shift (`s = 1`).
  - Cold pools are about the same. The 1-step P-EWi keeps more of them than P-EW at
    +60 min (0.56 against 0.40 objects, 0.97 against 0.64 births). After fine-tuning,
    P-EWi-ar4 has slightly fewer than P-EW-ar4.
- **The rest of the peak, at 0.9–1.1 km, comes from interpolating from only 3 mesh nodes.**
  - Each grid cell receives the 3 corners of its level-0 triangle. A smooth field sampled
    on the 0.95 km mesh and interpolated back from 3 nodes has kinks at the triangle edges,
    which put power at the mesh scale.
  - The truth tendency through the decoder shows the mesh as sharply as the model's own
    update (29e-5 against 25e-5). So the mesh field is not rougher than the truth: the
    decoding adds the peak.
  - The learned weights are sharp: on average 1.8 senders count (`1/Σ w²`) and the largest
    weight is 0.71. They are closer to nearest-node than to linear interpolation, but
    already smoother than inverse-distance weights.
  - The warp and the input vectors have no excess. P-G0 (`hi_lam`, scalar decoder, same
    3-node m2g) has the same peak at 0.9–1 km (10.1).
- **Size:** the remaining peak holds about 4e-5 of the forecast's `u_10m` variance. It
  shows in spectra and maps of the wind, not in the RMSE.
- **Decision:** P-EWi-ar4 replaces P-EW-ar4 as the starting model for phase 3.

**A wider decoder stencil: P-EWk12.**
- `src/build_icon_graph.py --m2g_knn 12` connects each interior cell to its 12 nearest
  level-0 mesh nodes, out to 1.7 km. These always include its 3 corners. This is graph
  `icon_tree123ext_m2gk12_l7_domain23_hierarchical`. All its other files are identical to
  G0, and the edge features keep their scale because the longest m2m edge is unchanged.
- With 12 nodes, the softmax weights could form a smooth overlapping kernel instead of a
  3-node interpolation.
- P-EWk12 is P-EWi on this graph, with the same recipe
  (`machines/pipeline.l7d23_phase2_ewk.sh`; training 3 h 15 min, fine-tuning 2 h 20 min).
  Outputs: `scores_real_ewk.csv`, `fine_spectra_ewk.csv`, `coldpool_metrics_ewk.csv`.

**`u_10m` spectral ratio forecast / truth, P-EWi → P-EWk12**

| Run, lead | 0.7–0.8 km | 0.8–0.9 km | 0.9–1 km | 1–1.1 km |
|---|---|---|---|---|
| 1 step, +10 min | 4.9 → 4.8 | 5.1 → 5.7 | 8.6 → 7.9 | 5.5 → 4.4 |
| ar4, +10 min | 4.1 → 4.5 | 4.5 → 5.5 | 7.5 → 8.0 | 4.7 → 3.6 |
| ar4, +60 min | 1.3 → 1.4 | 1.5 → 1.7 | 2.4 → 2.1 | 1.4 → 0.9 |

- **The wider stencil hardly changes the peak.** The interior RMSE is within 1 % of
  P-EWi's in every variable and lead (P-EWk12-ar4 at +60 min: `qv_2m` 0.504, `t_2m`
  0.471, `u_10m` 0.353), the best shift stays `s = 1`, and the cold-pool metrics are
  about the same (P-EWk12-ar4 0.85 objects per 1000 km² at +30 min against 0.75).
- **The probe on P-EWk12-ar4 shows why.**
  - The learned weights are broader than with 3 nodes: on average 4.1 senders count, and
    the largest weight is 0.42.
  - But the decoder update shows the mesh as sharply as P-EWi's (25e-5 at 0.9–1 km relative
    to 4–10 km), and so does the truth through the learned decoder (31e-5).
  - The set of 12 nodes changes from one cell to the next while its outer nodes still carry
    weight, so the decoded field still jumps. Even uniform weights over the 12 nodes leave a
    strong imprint (64e-5).
  - The training loss barely rewards a smooth kernel, because the peak holds about 4e-5 of
    the variance.

**Which fixed weights would remove the imprint?** `analysis/decoder_kernel_test.py` puts the
truth tendency (8 test forecasts) through the decoder path with fixed weights, without a
model. "Imprint" is the power at 0.9–1.1 km relative to 4–10 km; the truth's own is 1.0e-5.

| Decoder weights | Imprint | Power at 2–4 km relative to the truth |
|---|---|---|
| 3 corners, inverse distance squared | 44e-5 | 0.31 |
| 3 corners, uniform | 120e-5 | 0.23 |
| 12 nodes, uniform | 41e-5 | 0.02 |
| 12 nodes, Gaussian σ = 0.35 km | 33e-5 | 0.29 |
| 12 nodes, Gaussian σ = 0.4 km | 9.2e-5 | 0.25 |
| 12 nodes, Gaussian σ = 0.45 km | 2.1e-5 | 0.22 |
| 12 nodes, Gaussian σ = 0.5 km | 0.4e-5 | 0.18 |
| 12 nodes, Wendland kernel, R = 1.5 km | 4.1e-5 | 0.25 |

- **A fixed smooth kernel removes the imprint.** A Gaussian of about half the mesh spacing
  (σ = 0.45–0.5 km) brings it to the truth's own level. Its weight at the edge of the
  stencil (the 12th node is at least 1.5 km away) is about 1 %.
- **The cost is some damping at 2–4 km:** 0.18–0.22 of the truth's power there, against 0.31
  for the 3-node decoder. Most of the loss already happens when the field is averaged onto
  the mesh. In the model the kernel applies only to the decoder's update, and the fine
  structure comes mostly from the warp, so the cost should be smaller there.

**Next: fixed Gaussian decoder weights (P-EWg).**
- `--equi_m2g_vectors gauss --equi_m2g_sigma_km 0.45` (neural-lam branch
  `feat/equivariant-mp`): the grid vector update is `dv_i = V' Σ_j w_ij V v_j`, with fixed
  `w_ij ∝ exp(−d_ij² / (2σ²))` over the incoming m2g edges, normalised per cell.
- The scalar decoder is unchanged.
- The model converts the edge lengths to km with the level-0 mesh edges and node positions.
- P-EWg is P-EWk12 with this decoder, on the 12-neighbour graph, with the same recipe
  (`machines/pipeline.l7d23_phase2_ewg.sh`). It is scored next to P-G4-ar4, P-EW-ar4,
  P-EWi-ar4 and P-EWk12-ar4 (`*_ewg.csv`).

**P-EWg results** (`scores_real_ewg.csv`, `fine_spectra_ewg.csv`, `coldpool_metrics_ewg.csv`).
The Gaussian decoder removes most of the imprint at no cost in RMSE.

`u_10m` power relative to the truth's

| Run, lead | 0.7–0.8 km | 0.8–0.9 km | 0.9–1 km | 1–1.1 km |
|---|---|---|---|---|
| P-EWi-ar4, +10 min | 4.1 | 4.5 | 7.5 | 4.7 |
| P-EWk12-ar4, +10 min | 4.5 | 5.5 | 8.0 | 3.6 |
| P-EWg, +10 min | 1.4 | 1.4 | 2.1 | 2.7 |
| **P-EWg-ar4, +10 min** | **1.2** | **1.2** | **1.8** | **2.2** |
| P-G4-ar4, +10 min | 1.8 | 2.1 | 2.6 | 1.9 |
| P-EWi-ar4, +60 min | 1.3 | 1.5 | 2.4 | 1.4 |
| **P-EWg-ar4, +60 min** | **0.7** | **0.6** | **0.6** | **0.6** |
| P-G4-ar4, +60 min | 0.4 | 0.4 | 0.5 | 0.4 |

- **The peak is gone.**
  - At +10 min the power at 0.9–1 km falls from 7.5–8× to 1.8× the truth's, below the
    GNN's 2.6×. A small excess remains at 1–1.1 km (2.2×); by +30 min it is 1.1×.
  - At +60 min the band has 0.6 of the truth's power. Like the GNN (0.4–0.5), the model now
    loses fine structure there instead of adding mesh noise.
- **The RMSE is unchanged.** At +60 min P-EWg-ar4 against P-EWi-ar4: `qv_2m` 0.506 / 0.505,
  `t_2m` 0.478 / 0.476, `u_10m` 0.350 / 0.350. The best shift stays `s = 1`. The lead over
  P-G4-ar4 (`t_2m` 0.582, `u_10m` 0.404) stays.
- **The damping at 2–3 km is small:** at +10 min `t_2m` keeps 0.39 of the truth's power
  there (P-EWi-ar4 0.43), and `u_10m` 0.56 (0.59).
- **Cold pools are the same within noise.** At +30 min the hit rate is 0.167 (P-EWi-ar4
  0.154, P-G4-ar4 0.041), with 0.44 objects per 1000 km² (truth 1.03). At +60 min: hit rate
  0.040, false-alarm ratio 0.48, mean anomaly −0.81 K (truth −0.90 K).
- As for the other models, the 4-step fine-tune matters: the 1-step P-EWg has `t_2m` 0.507
  at +60 min.
- **Consequence:** the Gaussian decoder with σ = 0.45 km is the wind decoder from here on.
  P-EWcg (2o) uses it.

#### 2o. All-or-nothing cloud: how `tqc_dia` (and rain) should enter and leave the model

The cloud scheme of the simulations has no cloud fraction: a cell is either cloudy or has no
cloud water at all. Over the test period 74 % of all `tqc_dia` values are exactly 0. In-cloud
values span three orders of magnitude (percentiles 5 / 50 / 95 / 99.9: 0.000 / 0.011 / 0.40 /
2.0 kg m⁻²; cores reach 5–7 kg m⁻²). The models treat it like any other variable:
- It is standardised with the plain mean and std (0.020 / 0.107 kg m⁻²), so zero is
  −0.19 std and a core of 6 kg m⁻² is +56 std.
- It has no output limit and no transform.
- It has the same loss weight as every other variable.

**What the best model does with it** (P-EWi-ar4, fraction of cells, every 20th test forecast)

| | Negative | Exactly 0 | 0–0.003 kg m⁻² | Cloudy (> 0.01 kg m⁻²) | Maximum (kg m⁻²) |
|---|---|---|---|---|---|
| truth | 0 | 0.75 | 0.075 | 0.12 | 5.0–6.6 |
| +10 min | 0.27 | 0.00 | 0.31 | 0.18 | 3.6 |
| +30 min | 0.28 | 0.00 | 0.15 | 0.28 | 2.0 |
| +60 min | 0.30 | 0.00 | 0.10 | 0.33 | 2.3 |

The model never predicts clear sky. A quarter of the domain is negative, the cloud cover
nearly triples by +60 min, and the cores are halved. Under MSE the best forecast of a
field that is either 0 or cloud is its expected value, which acts like a cloud fraction
times the in-cloud water: a state the scheme never produces.

The grid-to-mesh figure for `tqc_dia` shows the same from the other side. Averaging onto
the 0.95 km mesh and decoding back costs 35–40 % of the field's std in RMSE (0.068–0.076
against 0.198 kg m⁻², 2020-02-08 14 UTC). A 1.5 km core of 6 kg m⁻² loses half its peak, and
the water moves into a ring around it. For `t_2m` the same path costs 0.045–0.050 K.

**What this means for each part of the model**
- **Output and loss.**
  - A lower limit of 0 removes the negative values. neural-lam's `output_clamping.lower` uses a
    softplus, so the values become small and positive but never exactly 0.
  - Exact zeros and sharp edges need a mask per cell: a cloud probability trained with binary
    cross-entropy on `tqc_dia > threshold`, times an in-cloud amount. The amount should be
    on a log (or Box-Cox) scale, so the cores do not dominate the loss.
  - The fork has a work-in-progress gate (`output_clamping.gated_features`, commit `d8cee58`)
    with a binary cross-entropy term. As far as I can see it blends the *tendency* towards
    the zero threshold, so a closed gate gives `X_t` + threshold, not 0. It is also only in
    the `hi_lam` path; `equi_hi_lam` refuses gated features. A gate on the state is needed.
- **Encoder.** The g2m mean mixes how many cells are cloudy with how much water they hold:
  a thin full deck and a single thick core can give the same mesh value. A cloud-mask input
  (0/1 per cell) and the log amount let each mesh node carry a cloud fraction and an in-cloud
  amount. At 0.95 km a cloud fraction is also the physically sensible mesh variable.
- **Decoder.** Cloud must not be interpolated. A convex interpolation, like the wind decoders
  of 2n, can only blur. The scalar decoder is a per-cell network with the cell's own inputs
  and should stay one: the mesh says where cloud forms or decays at about 1 km, and the cell
  decides cloud or no cloud from its own and the warped state. A mask head on the grid makes
  this explicit.
- **Warp.** The bilinear raster warp makes fractional values at every cloud edge, and the
  smearing adds up over a rollout. It may explain part of the growing cloud cover. Warping
  the mask and the amount separately (threshold the mask after the warp), or using
  nearest-neighbour interpolation for cloud, avoids it.
- **Scores.** RMSE rewards the blur: a misplaced cloud is penalised twice, once where it is
  missing and once where it is false. Cloud needs:
  - the cloud-cover bias;
  - the fractions skill score (FSS) of the mask over several neighbourhood sizes;
  - the in-cloud amount distribution and maximum;
  - the share of fractional values (0–0.003 kg m⁻²), which the scheme rarely produces.
- **Deterministic against generative.** Even with all of this a deterministic model predicts
  probabilities, not cloud states; a thresholded mask at least gives sharp cloud. A field
  that looks like the simulation needs sampling: the ensemble of phase 3, or the generative
  decoder at grid resolution of phase 6.

`rain_gsp_rate` has the same structure and gets the same treatment.

**Plan.** Each step is scored with a new `analysis/cloud_metrics.py`: cloud-cover bias,
FSS of the mask at 0.5 / 2 / 8 km, the fraction of exact zeros, small and negative values,
and the in-cloud quantiles and maximum, for `tqc_dia` and `rain_gsp_rate`. The steps are
also scored with the usual RMSE, spectra and cold-pool metrics.

- **Step 0, no training: how much does the warp smear cloud?** Score the warp-only baseline
  with `cloud_metrics.py` over 6 steps, against persistence. Then score the same warp with
  the mask warped and thresholded separately, and with nearest-neighbour interpolation for
  `tqc_dia` and `rain_gsp_rate`. This decides whether step 1 also changes the warp.
- **Step 1, P-EWc: limits and cloud inputs.** The best wind decoder of 2n (P-EWg if it keeps
  its RMSE, otherwise P-EWi) plus:
  - `output_clamping.lower` 0 for `tqc_dia` and `rain_gsp_rate` (config only);
  - two extra interior inputs per variable and input time step in `equi_hi_lam`: the mask
    (1 above 0.001 kg m⁻² for `tqc_dia`, above 0 for rain) and `log(x + ε)`, computed from
    the physical values;
  - if step 0 shows it matters, the cloud-aware warp.

  Same recipe as P-EW (about 6 h). Expected: no negative values, less smearing at the cloud
  edges, RMSE about unchanged.
- **Step 2, P-EWcg: a gate on the state.** A grid-level mask head in `equi_hi_lam`, from the
  decoded grid scalars, for `tqc_dia` and `rain_gsp_rate`.
  - The new state is `p · A` with an amount `A > 0` (softplus) and cloud probability `p`,
    trained with binary cross-entropy on `x > threshold` plus MSE of `log(A)` in cloudy cells.
  - In evaluation it outputs the thresholded mask times `A`, which gives exact zeros. It can
    also output `p · A`, for comparison with step 1.
  - This replaces the WIP gate for `equi_hi_lam`; the `hi_lam` gate stays as it is.
  - Expected: cloud cover and its FSS close to the truth's and exact zeros, at a somewhat
    higher RMSE (the double penalty).
- Steps 1 and 2 decide how cloud and rain enter phase 3. There the ensemble supplies the
  spread that a thresholded deterministic mask cannot.

**Step 0 results** (`analysis/cloud_metrics.py`, 158 test forecasts; `cloud_metrics_step0.csv`,
`cloud_metrics_step0.log`). The references move the true `X_t`; `warp_iter` is what the
model's raster warp does over a rollout. Cloudy means `tqc_dia` > 0.001 kg m⁻² and rain
> 0.1 mm h⁻¹.

**`tqc_dia` at +10 / +60 min**

| Run | Exactly 0 | 0 < x ≤ 0.001 | Negative | Cover / truth | In-cloud p99 (kg m⁻²) | FSS 0.5 km | FSS 8 km |
|---|---|---|---|---|---|---|---|
| truth | 0.75 / 0.75 | 0.04 / 0.04 | 0 | 1 | 1.06 / 1.07 | – | – |
| persistence | 0.75 / 0.75 | 0.04 / 0.04 | 0 | 1.00 / 1.00 | 1.08 | 0.39 / 0.29 | 0.83 / 0.64 |
| warp (one move by `k·d`) | 0.62 / 0.65 | 0.14 / 0.12 | 0 | 1.18 / 1.13 | 0.95 / 0.98 | 0.74 / 0.38 | 0.96 / 0.74 |
| warp_iter (bilinear, as the model) | 0.62 / **0.24** | 0.14 / **0.45** | 0 | 1.18 / 1.49 | 0.95 / 0.74 | 0.74 / 0.46 | 0.96 / 0.74 |
| warp_iter_mask | 0.80 / 0.81 | 0 / 0 | 0 | 0.98 / 0.92 | 1.02 / 0.89 | 0.73 / 0.42 | 0.97 / 0.76 |
| warp_iter_nn (nearest neighbour) | **0.75 / 0.76** | **0.04 / 0.04** | 0 | **1.00 / 0.98** | **1.07 / 1.06** | 0.73 / 0.43 | **0.97 / 0.78** |
| P-G4-ar4 | 0 / 0 | 0.07 / 0.02 | 0.15 / 0.13 | 3.8 / 4.2 | 0.37 / 0.15 | 0.41 / 0.37 | 0.46 / 0.42 |
| P-EW-ar4 | 0 / 0 | 0.07 / 0.03 | 0.21 / 0.19 | 3.5 / 3.8 | 0.44 / 0.18 | 0.43 / 0.38 | 0.50 / 0.44 |
| P-EWi-ar4 | 0 / 0 | 0.11 / 0.04 | 0.27 / 0.30 | 3.0 / 3.2 | 0.49 / 0.23 | 0.48 / 0.39 | 0.55 / 0.45 |
| P-EWk12-ar4 | 0 / 0 | 0.07 / 0.03 | 0.21 / 0.21 | 3.5 / 3.7 | 0.47 / 0.23 | 0.43 / 0.38 | 0.49 / 0.43 |

Findings:

- **The model's warp smears cloud away within an hour.**
  - Each bilinear move (cells → raster → cells) turns cloud edges into fractional values.
    Iterated over 6 steps, the share of cells with exactly no cloud falls from 0.75 to 0.24,
    and 45 % of all cells end up with traces of at most 0.001 kg m⁻².
  - The cover grows by half, and the in-cloud p99 and the maximum lose a third.
  - Rain behaves the same way: the zero share falls from 0.83 to 0.52, and the cover grows
    by a third.
- **Nearest-neighbour warping keeps the field as the scheme makes it.** With `warp_iter_nn`
  the zero share, the cover, the in-cloud quantiles and the maximum stay at the truth's for
  6 steps.
  - Its FSS is equal or better from 2 km up (8 km: 0.78 against 0.74 at +60 min). It is
    slightly lower at 0.5 km, because the smeared field gets hits by spreading.
  - Rain: FSS at 8 km 0.36 against 0.35 at +60 min, and the cover stays within 5 % of the truth's.
  - Warping the mask separately keeps the zeros but removes the traces the scheme does
    produce (4 %), and it inflates the in-cloud median (0.016 → 0.031 kg m⁻²). So it is the
    worse fix.
- **The models are far worse than their own warp for cloud occurrence, already after one
  step.**
  - At +10 min the FSS at 8 km is 0.46–0.55, against 0.96 for the warp and 0.83 for
    persistence.
  - The cover is 3–4 times the truth's: hit rates are 0.90–0.93 at false-alarm ratios of
    0.70–0.76.
  - The models warp `X_t` like the reference and then add their tendency, so the tendency
    adds the false cloud. It is noise of a few 0.001 kg m⁻² around 0, of both signs
    (15–30 % of the cells are negative). That noise costs nothing in the MSE: 0.001 kg m⁻² is
    0.01 std. Above 0.001 kg m⁻² it counts as cloud.
  - For rain the models match the warp at 0.5 km at +10 min (FSS 0.49–0.57 against 0.54).
    At 8 km and at longer leads they are worse, and P-EW-ar4's rain cover reaches 25 times the
    truth's at +60 min.
- **Consequences for the plan.**
  - Step 1 includes the nearest-neighbour warp for `tqc_dia` and `rain_gsp_rate`.
  - The lower limit alone removes the negative half of the noise but not the false cloud.
    The cover bias is fixed only by a mask (step 2).
  - So step 2 matters more than step 1. Merging the two steps into one run (P-EWcg: limits,
    cloud inputs, nearest-neighbour warp and a state gate) saves a run; the warp and the
    gate can be separated afterwards with the references above.

**P-EWcg results** (`machines/pipeline.l7d23_phase2_ewcg.sh`; `*_ewcg.csv`). P-EWg plus the
nearest-neighbour warp of `tqc_dia` and `rain_gsp_rate`, their mask and log amount as
inputs, and the state gate (hard mask in evaluation, thresholds 0.001 kg m⁻² and 0.1 mm h⁻¹;
loss weights 1 for the BCE and 0.1 for the log error).

Cloud at +10 / +60 min (158 test forecasts)

| Run | Exactly 0 | Negative | Cover / truth | FSS 0.5 km | FSS 8 km | In-cloud p99 (kg m⁻²) |
|---|---|---|---|---|---|---|
| truth | 0.75 | 0 | 1 | – | – | 1.06 / 1.08 |
| warp_iter_nn | 0.75 / 0.76 | 0 | 1.00 / 0.98 | 0.73 / 0.43 | 0.97 / 0.78 | 1.07 / 1.06 |
| P-EWg-ar4 | 0 / 0 | 0.34 / 0.38 | 2.8 / 2.8 | 0.49 / 0.41 | 0.59 / 0.49 | 0.51 / 0.24 |
| P-EWcg | 0.83 / 0.84 | 0 | 0.81 / 0.78 | **0.76 / 0.48** | **0.96 / 0.75** | 0.81 / 0.57 |
| P-EWcg-ar4 | 0.85 / 0.92 | 0 | 0.71 / **0.38** | 0.74 / 0.39 | 0.94 / 0.63 | 0.81 / 0.43 |

Rain: FSS at 8 km 0.94 / 0.31 for P-EWcg against 0.72 / 0.17 for P-EWg-ar4 and 0.86 / 0.36
for `warp_iter_nn`; cover 0.79 / **0.20** of the truth's.

RMSE (physical units) of the other variables

| Run | `qv_2m` +10 / +60 | `t_2m` +10 / +60 | `u_10m` +10 / +60 |
|---|---|---|---|
| P-EWg-ar4 | 0.250 / 0.506 | 0.209 / 0.478 | 0.157 / 0.350 |
| P-EWcg | 0.303 / 0.575 | 0.269 / 0.525 | 0.185 / 0.388 |
| P-EWcg-ar4 | 0.303 / 0.575 | 0.278 / 0.497 | 0.192 / 0.385 |
| P-G4-ar4 | 0.295 / 0.529 | 0.330 / 0.582 | 0.230 / 0.404 |

- **Cloud and rain now look like the simulation.** No negative values; exact zeros; the cover
  bias goes from 2.8× to 0.8×. The FSS of the cloud mask is at the level of the
  nearest-neighbour warp, far above the earlier models at every scale. At +10 min it is
  even above the warp at 0.5 km.
- **But the gate predicts too little cloud and rain at longer leads.**
  - At +60 min P-EWcg-ar4 has 0.38 of the true cloud cover and 0.14 of the rain cover
    (P-EWcg 0.78 and 0.20).
  - A deterministic gate trained with BCE and cut at p = 0.5 says "no cloud" wherever cloud
    is less likely than not. As the uncertainty grows with lead, that is more and more
    cells. The 4-step fine-tune strengthens it, because it trains on later, less certain
    steps.
  - Rain is rare (in 17 % of the cells, many of them below the threshold), so it is hit
    hardest.
- **Every other variable gets worse, by 18–33 % at +10 min and 4–14 % at +60 min.**
  - The standardised RMSE grows in all 10 variables. In the gated ones it hardly changes
    (`tqc_dia` 0.66 → 0.67, rain 0.98 → 0.99).
  - The cause is the loss balance. With weight 1 the BCE of the two gated variables adds
    about 0.5 to the training loss. The MSE of all 10 variables is 0.13 (P-EWg), and each
    one carries a tenth of it. So the gate terms make up about 80 % of the training loss,
    and they train the same encoder, processor and decoder as the other variables.
  - At +60 min P-EWcg-ar4 is still better than the GNN in `t_2m` and `u_10m`, but worse in
    `qv_2m`.
- **Sharper fields and more cold pools, but not better cold pools.**
  - The t_2m power at 2–3 km rises from 0.39 to 0.53 of the truth's at +10 min.
  - P-EWcg-ar4 finds 0.55 cold-pool objects per 1000 km² at +30 min (P-EWg-ar4 0.44, truth
    1.03), at the same hit rate (0.16) and a higher false-alarm ratio (0.66 against 0.58).
- **Consequences.**
  - The gate works; its weight was too high. Put the BCE on the scale of one variable's MSE
    (weight about 0.05, the log error 0.005) and check that the other variables return to
    P-EWg's RMSE (P-EWcg-w).
  - The cover loss at long leads is fixed in evaluation, not in training: cut each step's
    probability at the quantile that keeps the cloud and rain cover of the initial state,
    instead of at 0.5. That needs no new training and can be tested on the P-EWcg
    checkpoints.
  - For 2p: an auxiliary loss on the added variables can cost the shared ones more than the
    added information gains. So the fixed per-variable weights of 2p have to include the
    gate terms.

**P-EWcg-w and the cover-keeping gate** (`machines/pipeline.l7d23_phase2_ewcgw.sh`,
`machines/pipeline.l7d23_phase2_ewcg_cover.sh`; `*_ewcgw.csv`, `*_cover.csv`).
- P-EWcg-w is P-EWcg with the gate loss weights divided by 20 (BCE 0.05, log error 0.005).
- `--equi_gate_eval cover` (no new training) keeps, at each step and for each gated variable,
  the cells with the largest gate probability: as many as are above the threshold in the
  step's input state. Everything else is exactly 0, so the rollout keeps the initial cover.
  Runs with it carry the suffix `-cov`.

RMSE (physical units) at +10 / +30 / +60 min

| Run | `qv_2m` | `t_2m` | `u_10m` |
|---|---|---|---|
| P-G4-ar4 | 0.295 / 0.449 / 0.529 | 0.330 / 0.490 / 0.582 | 0.230 / 0.348 / 0.404 |
| P-EWg-ar4 | 0.250 / 0.401 / 0.506 | 0.209 / 0.351 / 0.478 | 0.157 / 0.262 / 0.350 |
| P-EWcg-ar4 | 0.303 / 0.479 / 0.575 | 0.278 / 0.394 / 0.497 | 0.192 / 0.300 / 0.385 |
| **P-EWcg-w-ar4** | 0.271 / 0.424 / 0.525 | **0.212 / 0.353 / 0.470** | **0.157 / 0.263 / 0.349** |
| P-EWcg-w-ar4-cov | 0.271 / 0.424 / 0.526 | 0.212 / 0.354 / 0.474 | 0.157 / 0.263 / 0.350 |

Cloud and rain at +10 / +60 min

| Run | `tqc_dia` cover / truth | `tqc_dia` FSS 8 km | `tqc_dia` in-cloud p99 | rain cover / truth | rain FSS 8 km |
|---|---|---|---|---|---|
| truth | 1 | – | 1.06 / 1.08 | 1 | – |
| warp_iter_nn | 1.00 / 0.98 | 0.97 / 0.78 | 1.07 / 1.06 | 0.98 / 0.97 | 0.86 / 0.36 |
| P-EWg-ar4 | 2.8 / 2.8 | 0.59 / 0.49 | 0.51 / 0.24 | 2.3 / 4.8 | 0.72 / 0.17 |
| P-EWcg-ar4 | 0.71 / 0.38 | 0.94 / 0.63 | 0.81 / 0.43 | 0.65 / 0.14 | 0.90 / 0.26 |
| P-EWcg-w-ar4 | 0.71 / 0.57 | 0.93 / 0.74 | 0.88 / 0.55 | 0.82 / 0.33 | 0.93 / 0.47 |
| **P-EWcg-w-ar4-cov** | **1.00 / 1.00** | **0.97 / 0.82** | 0.80 / 0.45 | **1.00 / 1.02** | **0.94 / 0.60** |

Cold pools at +30 / +60 min

| Run | Hit rate | False-alarm ratio | Objects per 1000 km² | Births per h and 1000 km² |
|---|---|---|---|---|
| truth | – | – | 1.03 / 1.06 | 2.21 / 2.31 |
| P-EWg-ar4 | 0.167 / 0.040 | 0.58 / 0.48 | 0.44 / 0.17 | 0.41 / 0.18 |
| P-EWcg-ar4 | 0.162 / 0.041 | 0.66 / 0.72 | 0.55 / 0.20 | 0.43 / 0.23 |
| P-EWcg-w-ar4 | 0.186 / 0.060 | 0.59 / 0.63 | 0.49 / 0.24 | 0.56 / 0.28 |

- **With the lower weight, the other variables are back at P-EWg's level.**
  - `t_2m` and `u_10m` are within 1.5 % of P-EWg-ar4 at every lead, and `t_2m` is 2 % better at
    +60 min.
  - `qv_2m` stays 8 / 6 / 4 % worse at +10 / +30 / +60 min. It is the variable most tied to cloud,
    so the cloud inputs or the remaining gate loss may still pull on it; to be checked with
    `--equi_no_gate`, or with a lower weight still.
- **The lower weight also helps the gate itself.** The cover at +60 min rises from 0.38 to 0.57
  for cloud and from 0.14 to 0.33 for rain, and the FSS rises with it. The 4-step fine-tune no
  longer shrinks the cover.
- **The cover-keeping gate fixes the cover at long leads, at no cost in RMSE.**
  - Cloud and rain cover stay at the truth's over the whole hour.
  - The cloud FSS at 8 km at +60 min is 0.82, above the nearest-neighbour warp (0.78). Rain:
    0.60 against 0.36 for the warp and 0.17 for P-EWg-ar4.
  - The other variables change by at most 1 % (`t_2m` at +60 min).
  - The cells it adds beyond p = 0.5 get small amounts, so the in-cloud p99 drops (0.45
    against 1.08 kg m⁻² at +60 min). Rain cores are too weak in all gated runs (p99 0.001–0.003
    against 0.008 mm s⁻¹). The amounts are the next weak point.
- **First sign that better cloud and rain help the cold pools** (one seed each): P-EWcg-w-ar4
  has hit rates of 0.186 / 0.060 against 0.167 / 0.040 for P-EWg-ar4, and 35–55 % more cold-pool
  births. The false-alarm ratio is between those of P-EWg-ar4 and P-EWcg-ar4. The cover
  gate changes the cold-pool metrics by about 0.01 at most.
- **Consequences.**
  - P-EWcg-w with `--equi_gate_eval cover` is the best phase-2 model, and the base for 2p and
    phase 3.
  - For 2p: the gate weights of P-EWcg-w go into the fixed per-variable weights.
  - Open: the `qv_2m` gap, and the in-cloud amounts (a log-amount loss weight on the scale of
    the BCE, or the amount from the warped state where the gate adds cells).

#### 2p. Variable sets: do cloud and rain add skill?

Cloud and rain drive the convective cycle here: rain evaporation makes the cold pools, and
their gust fronts trigger new cells. So a model that predicts `tqc_dia` and `rain_gsp_rate`
should forecast the other variables, and above all the cold pools, better than one that does
not. Showing this needs a model that trains equally well on different variable sets, so that
a difference between sets measures the information in the variables and not a side effect of
the training.

**Why the current setup cannot show it.**
- **Every run so far had cloud and rain in the set, and handled them badly** (2o): cloud
  cover 3–4× the truth's, a quarter of the cells negative. A comparison now would measure a
  badly handled variable, and could conclude that cloud hurts.
- **The loss weights depend on the set.** `UniformFeatureWeighting` gives each variable 1/N.
  Going from 8 to 10 variables lowers the weight of the other 8 by 20 %, which alone changes
  their RMSE.
- **Standardisation:** with the plain mean and std a cloud core is +56 std and dominates
  the gradient of the MSE.
- **The cloud signal is also in other variables.** `sob_t` and `thb_t` (radiation at the top
  of the atmosphere) are mostly cloud signals, and `lhfl_s` and `pres_sfc` respond to
  convection. Removing only `tqc_dia` and rain leaves much of it, so the sets have to be
  defined by information, not by name.
- **The gain is local.** Rain is non-zero in 18 % of the cells, and cold pools cover less. A large gain
  there is well under 1 % of the domain-mean RMSE, which is within seed noise.

**Design rules for a model that trains equally well on any set.**
1. **Fixed loss weight per variable**, not 1/N (`ManualStateFeatureWeighting`, config only).
   The shared variables keep the same weights in every set, and the added ones get their own.
   Their loss terms are logged separately.
2. **An output treatment by type of variable**: continuous variables as now (a tendency,
   standardised by the tendency std); intermittent ones with the gate and a log amount (2o,
   P-EWcg), so that their errors stay in proportion to the others'.
3. **The same recipe, graph, epochs and seeds** for every set, and at least 2–3 seeds per
   set. Sets are compared by paired differences over the same test forecasts, with bootstrap
   intervals.
4. **Optional: an input encoder per variable.** Each variable (with its mask and log
   features) gets a small MLP, and their outputs are summed into the node embedding (as the
   variable tokens of ClimaX or Aurora). Adding a variable then leaves the others' encoders
   unchanged, and a model trained on one set can start the training on another.
5. **Optional: variable dropout.** In training, the inputs of a whole variable group are
   sometimes zeroed and flagged as missing. One model can then be evaluated with and without
   cloud inputs: a cheap first estimate, but no substitute for separately trained models,
   because a model trained with cloud also learns to predict it.

**Runs (after P-EWcg, on its architecture: Gaussian decoder, nearest-neighbour warp, gate).**

| ID | State variables | Question |
|---|---|---|
| V0 | `u_10m`, `v_10m`, `t_2m`, `qv_2m`, `pres_sfc`, `lhfl_s` | Dynamics and surface only, no direct cloud signal |
| V1 | V0 + `sob_t`, `thb_t` | Cloud seen only through radiation |
| V2 | V1 + `tqc_dia`, `rain_gsp_rate` (the current 10) | Cloud and rain predicted explicitly |
| V2o | V2, with the predicted cloud and rain replaced by the truth at each input step | Upper bound: what a perfect cloud forecast gives the other variables |

**Scoring**: only the 6 variables of V0, so that every set is scored on the same thing.
- RMSE and spectra over the domain, and in convective cells: within 5 km of the truth's
  rain or cold-pool objects at the valid time (E0.3, E0.6).
- Cold-pool metrics, above all the births: new cold pools follow the onset of rain, so a
  model without rain cannot know where they appear.
- The lead dependence: rain → cold pool → gust front → new cell takes 30–90 min, longer than
  the current 6 steps. The gain should grow with lead, and the longer rollouts of phase 4
  will show more of it.
- Cloud and rain themselves with `cloud_metrics.py` (V2, V2o).

**Expected outcome.**
- V0 → V1: a small gain.
- V1 → V2: a gain in the convective cells and in cold-pool births, small in the domain mean.
- V2o shows the headroom. If V2 is no better than V1 while V2o is, the information is there
  but the deterministic model cannot predict cloud well enough. The next lever is then the
  ensemble (phase 3), because a deterministic forecast of intermittent cloud is penalised
  twice.

**Cost and code.**
- 4 sets × 6 h ≈ 24 GPU h for one seed each, then more seeds for the pairs that differ by
  less than about twice the seed spread.
- New code:
  - V2o: replace selected state channels by the truth during the rollout;
  - the conditional scores (in convective cells) in `analysis/`;
  - rules 4 and 5, if used.
- The fixed weights and the variable sets themselves are config and datastore changes (one
  datastore per set, from the same zarr).

**Implementation.**
- `--state_vars` (train_model) keeps only the named state variables. It also removes the
  dropped ones from the boundary forcing, which carries the state variables, so that V0 does
  not see cloud through the boundary. The datastores themselves stay unchanged.
- The fixed weights: `ManualStateFeatureWeighting` at 0.1 for all 10 variables, in
  `config.l7_domain23.fixedw.yaml` (made by the pipeline). Weights of variables outside the
  set are ignored. 0.1 is what each variable gets in P-EWcg-w, so its loss is the same and
  P-EWcg-w serves as V2 without retraining. P-EWg is V2 without the gate (same 10 variables,
  same weights, continuous cloud and rain).
- `machines/pipeline.l7d23_phase2_vsets.sh`: V0 and V1 on the P-EWcg-w architecture, minus
  the cloud inputs and the gate (same recipe, seed 11). Scores with
  `analysis/convective_scores.py`: RMSE of the 6 V0 variables over all interior cells, near
  rain (within 5 km of truth rain > 0.1 mm/h at the start or the valid time; 38–43 % of the
  cells) and away from it, with paired bootstrap intervals over the 1574 test starts.
- V2o is not implemented yet.

**Results (V0, V1, V2; one seed each).** RMSE of the 4-step models, relative to V0-ar4 (%);
* = 90 % interval excludes 0. V2 = P-EWcg-w-ar4 (gate), V2ng = P-EWg-ar4 (no gate).

| near rain | +10 min | | | +30 min | | | +60 min | | |
|---|---|---|---|---|---|---|---|---|---|
| | V1 | V2ng | V2 | V1 | V2ng | V2 | V1 | V2ng | V2 |
| `t_2m` | +1.6* | −9.1* | −7.4* | −0.1* | −7.0* | −7.0* | −1.6* | −1.5* | −4.2* |
| `u_10m` | +2.1* | −2.8* | −2.8* | +0.2* | −4.7* | −4.8* | −1.8* | −2.2* | −3.1* |
| `v_10m` | +1.6* | −3.6* | −3.8* | +0.6* | −5.4* | −5.1* | −0.7* | −1.8* | −1.4* |
| `pres_sfc` | −2.4* | −2.1* | −2.4* | −3.0* | −3.1* | −3.4* | −3.9* | −4.0* | −4.1* |
| `lhfl_s` | +2.3* | −0.5* | +1.8* | +1.1* | −2.1* | −2.2* | +0.6* | +2.8* | +0.2 |
| `qv_2m` | +4.9* | +8.0* | +16.6* | +1.4* | +1.6* | +6.3* | +0.1 | +2.5* | +4.8* |

| away from rain | +10 min | | | +30 min | | | +60 min | | |
|---|---|---|---|---|---|---|---|---|---|
| | V1 | V2ng | V2 | V1 | V2ng | V2 | V1 | V2ng | V2 |
| `t_2m` | +2.7* | +5.3* | +5.0* | +2.2* | +3.1* | +3.0* | +2.6* | +8.1* | +9.6* |
| `u_10m` | +1.6* | +3.6* | +4.0* | −1.2* | −2.4* | −1.9* | −4.6* | −5.1* | −4.8* |
| `v_10m` | +1.7* | +4.2* | +4.5* | +1.0* | +0.7* | +1.7* | −0.8* | −0.8* | −0.1 |
| `pres_sfc` | −1.7* | −1.4* | −1.5* | −1.4* | −1.9* | −1.8* | −0.9 | −2.5* | −2.3* |
| `lhfl_s` | +2.3* | +7.7* | +8.6* | +0.6* | +4.6* | +5.1* | −0.1 | +4.7* | +3.9* |
| `qv_2m` | +4.6* | +6.9* | +15.5* | +1.7* | +3.6* | +11.1* | −0.1 | +2.7* | +8.5* |

Cold pools (`t_2m` anomaly below −0.5 K; truth's births 3.0–3.3 per h and 1000 km²):

| | V0-ar4 | V1-ar4 | V2ng | V2 | V2, cover gate |
|---|---|---|---|---|---|
| hit rate +30 / +60 min | 0.191 / 0.044 | 0.175 / 0.044 | 0.312 / 0.075 | 0.338 / 0.106 | 0.339 / 0.108 |
| births +30 / +60 min | 0.37 / 0.16 | 0.38 / 0.15 | 0.76 / 0.35 | 1.01 / 0.53 | 1.02 / 0.57 |
| area fraction +60 min (truth 0.019) | 0.002 | 0.002 | 0.004 | 0.005 | 0.006 |

- **Radiation alone adds almost nothing.** V1 is within ±3 % of V0 near rain, and its cold
  pools are the same. Only `pres_sfc` gains (2–4 %).
- **Cloud and rain add skill where the convection is.** Near rain, V2 has 7 % lower `t_2m`
  RMSE at +10 and +30 min and 4 % at +60 min, and 3–5 % lower wind RMSE; V1 does not. The
  cold pools gain most: hit rate ×1.8 at +30 min and ×2.4 at +60 min, births ×2.7 and ×3.4 (V2
  against V0).
- **The gate adds to it.** V2 against V2ng: hit rate +8 % at +30 min and +41 % at +60 min,
  births +34 % and +52 %, and `t_2m` near rain at +60 min −4.2 % instead of −1.5 %.
- **But the shared variables get worse away from rain**: `t_2m` 3–10 %, `lhfl_s` 4–9 %, and
  the wind at +10 min about 4 %. The model with 10 variables (and the same 13.4 M parameters)
  seems to spend capacity on the convection that the quiet regions then miss.
- **`qv_2m` is worse with cloud everywhere**, twice as much with the gate (+5 to +17 %) as
  without (+2 to +8 %). This is the `qv_2m` gap of P-EWcg-w (2o), now measured against a
  model without cloud.
- The cover gate changes the shared variables by ≤ 0.5 % and adds little to the cold pools.
- Caveats: one seed per set. V0 and V1 have no cloud inputs at all, while V2 also has the
  cloud inputs of P-EWcg; the gain is that of the whole cloud treatment.
- The cold pools of all models are still far from the truth's (births at +60 min 0.5 of 3.1).
  The cloud information helps, but the deterministic model still loses most cold pools
  within the hour.

**Capacity test (P-EWcg-w-h256).** Is the loss away from rain a lack of capacity? P-EWcg-w
with hidden_dim 256 (was 200) and 80 vector channels (was 64): 21.8 M parameters instead of
13.4 M, otherwise the same (`machines/pipeline.l7d23_phase2_cap.sh`). RMSE relative to
V0-ar4 (%), 4-step models:

| | near rain, +10/+30/+60 min | | away from rain, +10/+30/+60 min | |
|---|---|---|---|---|
| | V2 | V2-h256 | V2 | V2-h256 |
| `t_2m` | −7.4* / −7.0* / −4.2* | −7.2* / −6.8* / −3.6* | +5.0* / +3.0* / +9.6* | +4.7* / +3.3* / +9.9* |
| `u_10m` | −2.8* / −4.8* / −3.1* | −0.6* / −2.6* / +0.6* | +4.0* / −1.9* / −4.8* | +7.3* / +2.8* / +1.6* |
| `lhfl_s` | +1.8* / −2.2* / +0.2 | +2.8* / −1.8* / +1.1* | +8.6* / +5.1* / +3.9* | +8.7* / +4.0* / +2.3* |
| `qv_2m` | +16.6* / +6.3* / +4.8* | +16.0* / +5.5* / +3.4* | +15.5* / +11.1* / +8.5* | +13.6* / +9.0* / +5.6* |

| | V0-ar4 | V2 | V2-h256 |
|---|---|---|---|
| cold-pool hit rate +30 / +60 min | 0.191 / 0.044 | 0.338 / 0.106 | 0.348 / 0.097 |
| births +30 / +60 min | 0.37 / 0.16 | 1.01 / 0.53 | 1.07 / 0.53 |
| cloud-mask FSS 8 km, +60 min | – | 0.74 | 0.76 |
| rain-mask FSS 8 km, +60 min | – | 0.47 | 0.42 |

- **More capacity does not close the gap.** Away from rain `t_2m` is as much worse as
  before, the wind is worse than with the smaller model, and `qv_2m` gains only 1–3 points.
  Near rain the `t_2m` gain stays, the wind gain shrinks. Cold pools and cloud: unchanged
  within noise.
- So the cost away from rain comes from the variables themselves, not from the model size.
  P-EWg (no gate, no cloud inputs) has the same cost, and V1 (radiation) a much smaller one,
  so it comes with `tqc_dia` and rain in the state and the loss. A likely mechanism: the
  cloud models also make cold pools where there are none (false-alarm ratio at +60 min 0.63
  against 0.53 for V0), and those spurious cold pools land in the cells away from rain.
- The wider model takes 1.3× the time per epoch (fine-tune 2 h 25 min).
- Found on the way: a memory leak in the Gaussian decoder. Its weight cache was keyed by
  the id of the graph tensor, which is new with every batch, so the cache grew (≈ 0.4 GB per
  5 min) until the GPU ran out of memory late in training (V0, V2-h256). Fixed: the key is
  now the shape, device and values of the edge features. Results are unaffected.

**300-min rollouts (V0, V2).** `machines/pipeline.l7d23_phase2_long.sh`: 30 steps from 87
test starts 3 h apart (`--eval_start_stride 18`), V2 with the cover gate, plotted with
`analysis/long_rollout_plots.py`. V2 keeps cold pools and about twice V0's `t_2m` variance
for the whole 5 h, but after about an hour they are misplaced: `t_2m` RMSE 0.160 against
0.163 K at +60 min, 0.200 against 0.201 K at +300 min. Both models lose the cold tail in the
first hour (1 % quantile of the anomaly −0.67 K for V0, −0.75 K for V2, truth −0.94 K at
+60 min) and then stay stable. `u_10m`: no difference.

**Which cloud variable? (V0t, V0r, V0tr).** `machines/pipeline.l7d23_phase2_vcloud.sh`: V0 plus
`tqc_dia` only (V0t), plus `rain_gsp_rate` only (V0r), and plus both (V0tr, V2 without the
radiation fields). The same recipe, seed, fixed weights (0.1), cloud inputs and gate (gate
loss weights 0.05 / 0.005) as V2, with the gate and the nearest-neighbour warp only on the
added variables. Each run took 6 h for the training, the fine-tune and both evaluations.
RMSE relative to V0-ar4 (%), 4-step models, 1574 starts; * = 90 % interval excludes 0:

| | near rain, +10/+30/+60 min | | | |
|---|---|---|---|---|
| | V0t | V0r | V0tr | V2 |
| `t_2m` | −9.9* / −9.3* / −3.5* | −4.0* / +0.6* / +1.9* | −9.1* / −7.2* / −4.1* | −7.4* / −7.0* / −4.2* |
| `u_10m` | −5.3* / −5.4* / −1.3* | −1.6* / −0.8* / −0.0 | −3.8* / −5.3* / −2.5* | −2.8* / −4.8* / −3.1* |
| `qv_2m` | +3.9* / −0.4* / +1.5* | +8.3* / +2.4* / +1.7* | +12.5* / +2.8* / +1.7* | +16.6* / +6.3* / +4.8* |

| | away from rain, +10/+30/+60 min | | | |
|---|---|---|---|---|
| | V0t | V0r | V0tr | V2 |
| `t_2m` | −2.3* / −4.4* / −0.8* | +1.3* / +0.7* / +4.2* | +1.7* / −0.0 / +5.8* | +5.0* / +3.0* / +9.6* |
| `u_10m` | +2.0* / −2.1* / −3.4* | +1.4* / −2.8* / −4.7* | +4.0* / −2.2* / −4.4* | +4.0* / −1.9* / −4.8* |
| `lhfl_s` | +4.2* / +1.9* / +1.7* | +4.0* / +1.9* / +0.6* | +6.2* / +2.2* / +1.9* | +8.6* / +5.1* / +3.9* |
| `qv_2m` | +4.0* / +1.5* / +2.1* | +7.4* / +3.7* / +1.9* | +10.2* / +5.1* / +2.2* | +15.5* / +11.1* / +8.5* |

| | V0-ar4 | V0t | V0r | V0tr | V2 |
|---|---|---|---|---|---|
| cold-pool hit rate +30 / +60 min | 0.191 / 0.044 | 0.316 / 0.078 | 0.248 / 0.058 | 0.366 / 0.106 | 0.338 / 0.106 |
| false-alarm ratio +60 min | 0.53 | 0.58 | 0.65 | 0.62 | 0.63 |
| births +30 / +60 min | 0.37 / 0.16 | 1.04 / 0.39 | 0.40 / 0.22 | 1.03 / 0.47 | 1.01 / 0.53 |
| `t_2m` RMSE, 300-min set, +60 / +300 min (K) | 0.163 / 0.201 | 0.157 / 0.203 | 0.170 / 0.221 | 0.159 / 0.200 | 0.160 / 0.200 |
| anomaly 1 % quantile +60 / +300 min (truth −0.94 / −0.93 K) | −0.67 / −0.64 | −0.69 / −0.63 | −0.78 / −0.75 | −0.75 / −0.67 | −0.75 / −0.66 |

- **`tqc_dia` carries the gain.** V0t has the largest `t_2m` and wind gain near rain up to
  +30 min, is the only cloud model better than V0 away from rain, and costs a quarter of
  V2's `qv_2m`. It is the best set for the question so far.
- **Rain alone adds little skill.** Its gain near rain is gone by +30 min. It keeps the most
  cold-pool variance: the deepest cold tail and the most `t_2m` spectral power at every lead.
  But it has the most false alarms and, over 300 min, the highest RMSE (+10 % at +300 min).
  Its cells are small, ragged and often near the boundary.
- **Rain on top of `tqc_dia` adds cold pools, not skill.** V0tr has the highest hit rate
  (as high as V2), but loses V0t's gain away from rain, as the false-alarm mechanism
  predicts. V0tr and V2 agree in nearly every score, including the rain FSS (8 km, +60 min:
  0.44 and 0.47). The radiation fields only add the `qv_2m` cost (V2 against V0tr).
- Over 300 min V0t's gain fades after 2 h (RMSE like V0), and its tail and spectrum lie
  between V0 and V2.
- Caveat: one seed each, and V0t and V0r differ by a few percent in some scores.
- `cloud_metrics.py` needs both cloud variables, so it scores V0tr and V2 only.
- Checkpoints: `models/l7d23_phase2/p2-v0{t,r,tr}{,-ar4}` and the 300-min rollouts in
  `predictions/`, all in DVC.

**Next.**
- V0t as the new base: repeat with 2 more seeds for V0, V0t and V0tr to check that the
  differences between them are larger than the seed spread.
- Loss weights instead of capacity: lower the weight of `tqc_dia` and rain (and their gate
  terms) and raise that of `qv_2m`, to find the trade-off between the gain near rain and the
  cost away from it.
- Check the false-alarm mechanism: the `t_2m` error away from rain in cells where the
  model has a cold pool and the truth has none.
- V2o, the upper bound with the truth's cloud and rain in the rollout.

### Phase 3: noise structure and small scales (ensemble; fine-tuned from the best phase-2 model)

This phase also tests the sharp decoder G3, because scales below 3 km have to be generated, not moved.

Use the loss of experiment 8 (tiles of 1–8 km, small-scale penalty), with the penalty
weight lowered to 1, 2 members, and 4-step rollouts.

| ID | Noise | Expected effect |
|---|---|---|
| N0 | current: independent per node and step, levels 1–2 | reference |
| N1 | **global functional noise** (FGN-like): a 32-dimensional vector per member and step, through conditional layer norm in all processor and decoder MLPs | spread as different coherent "versions" of the evolution; no speckle source |
| N2 | **spatially correlated fields**: Gaussian random fields with correlation lengths of 2, 5 and 15 km, sampled on the lattice, on all levels including 0 | local births at the right scale (cold pools 2–20 km) |
| N3 | N1 or N2 (whichever is better) + **AR(1) in time**: `ε_t = ρ ε_{t−1} + √(1−ρ²) η_t`, with ρ = 0.7–0.9 per 10 min | members keep their perturbation, so cold pools that start can develop |

**Targets:** spread/RMSE 0.9–1.1, a spectral ratio of about 1 for scales of 1–20 km, and,
from the E0.3 objects, cold-pool births per hour per 100 km² close to the truth's.

With N1 or N2 the small-scale penalty may become unnecessary. Test that by setting its
weight to 0 in the best N run.

### Phase 4: rollouts for the cold-pool life cycle

Cold pools live 1–3 h. Training on 40-min rollouts (4 steps) cannot teach their decay
or their new triggering along gust fronts.

| ID | Change |
|---|---|
| C1 | 4 → 6 → 10-step curriculum with gradient checkpointing, 2 members. The memory saved by G4 and N1 (simpler noise) may allow 4 members at 6 steps. |
| C2 | C1 + **front loss**: fair CRPS of \|∇t_2m\| and of −∇·v₁₀ on 1 and 4 km tiles. Fronts get gradients even where their position is uncertain |
| C3 | C1 + **event weights**: double the loss weight on cells within 5 km of truth cold-pool objects or rain cells (E0.3 and E0.6) |
| C4 | best of C1–C3, trained to convergence (not done in any stochastic step so far) |

### Phase 5: more data

| ID | Change |
|---|---|
| D1 | Multi-domain training (domain23 + domain50 + further level-7 domains) with the phase 2–4 setup, evaluated on the domain23 test set and on a held-out domain |
| D2 | **180° rotation augmentation**: rotate the parallelogram by 180° (it maps onto itself) and flip the signs of u and v. On an f-plane this keeps the Coriolis term; at 13°N the β-effect and SST gradients over 100 min are small. Mirroring is not allowed, because it flips the Coriolis sign. It doubles the flow regimes (easterly ↔ westerly) and forces the model to learn transport from the wind instead of "everything moves west" |
| D3 | All 42 simulation days for train/val/test, if the split allows |

### Phase 6 (alternative if phases 3–4 stall): generative decoder at grid resolution

The GNN predicts a mean on the mesh. A conditional diffusion or flow-matching model on the
256 × 256 × 2 lattice then generates the grid-scale residual, as CorrDiff and StormCast do
at km scale. Graph-EFM (Oskarsson et al. 2024) is the closer relative: latent variables
on the hierarchical mesh, which already fits the neural-lam code. This is the most
expensive option; consider it only if structured noise plus fronts in the loss does not
create realistic cold pools.

## 4. Order and dependencies

```
Phase 0 (metrics) ──► Phase 1 (boundary) ──► Phase 2 (transport: A1, T0, G-sweep) ──► Phase 3 (noise) ──► Phase 4 (rollouts) ──► Phase 5 (data)
                                                                                         └─► Phase 6 only if needed
```

- **Phases 0 and 1** don't depend on any new code in neural-lam, apart from evaluation
  scripts and setting `num_future_boundary_steps`.
- **Phase 2 can start in parallel with phases 0 and 1.** Its band scores at +10 min
  don't need future boundaries. Its long-lead scores should use the inflow mask of
  E0.1.
- **T0 and P-G4** are the most informative new experiments. Together they show whether
  the failure to move structures comes from the graph or from what the model learns.
- **New code needed:** for phase 2, see 2d. For the later phases:
  - an m2g radius or k option and grid–grid layers (G3);
  - noise options `--noise_type {node,global,grf}` and `--noise_ar_rho` (N1–N3);
  - front-loss and event-weight options (C2, C3);
  - rotation augmentation in the dataset (D2).

## References

- Alet et al. 2025, *Skillful joint probabilistic weather forecasting from marginals*
  (FGN), arXiv:2506.10772
- Pathak et al. 2024/2026, *Kilometer-scale convection allowing model emulation using
  generative diffusion modeling* (StormCast), arXiv:2408.10958, Sci. Adv.
- *Learning to Advect: A Neural Semi-Lagrangian Architecture for Weather Forecasting*
  (PARADIS), 2026, arXiv:2601.21151
- Oskarsson et al. 2023, *Graph-based neural weather prediction for limited area
  modeling*, arXiv:2309.17370
- Oskarsson et al. 2024, *Probabilistic weather forecasting with hierarchical graph
  neural networks* (Graph-EFM), arXiv:2406.04759
- Schulz, Oskarsson, Denby, EGU26-16552
