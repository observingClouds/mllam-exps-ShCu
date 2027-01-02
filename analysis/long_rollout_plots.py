"""
Plots of long rollouts (docs/l7d23_next_experiments.md, 2p) of models with and without cloud
and rain against the truth:
  maps_<var>.png   one forecast: rows truth and each run, columns --map_leads. t_2m as the
                   anomaly from the domain median at that time, with the rain (> 0.1 mm/h)
                   of the truth and of the runs that predict it as contours
  qq_t_2m.png      quantile-quantile plots of t_2m and of its anomaly, forecast against
                   truth over all interior cells and forecasts, one line per --leads
  qq_by_run.png    the same for the anomaly, one panel per lead and one line per run
  spectra.png      power spectra of t_2m and u_10m as the ratio forecast / truth, per lead
                   (0.25 km raster of the interior, square windows of --win_km fully inside
                   it, mean removed, 2-D Hann window; as analysis/fine_spectra.py)
The map forecast is --start, or else the common start with the most truth rain over the
rollout.

usage:
  uv run python analysis/long_rollout_plots.py logs/l7d23_phase2/pred_p2-v0-ar4.test30.zarr \\
      logs/l7d23_phase2/pred_p2-ewcgw-ar4-cov.test30.zarr --labels "V0 (no cloud)" "V2 (cloud, rain)"
"""
import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr

from neural_lam.warp import GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
RAIN_THR = 2.8e-5  # kg m-2 s-1 (0.1 mm/h)

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("preds", nargs="+")
p.add_argument("--labels", nargs="+", default=None)
p.add_argument("--start", default=None, help="start time of the map forecast (ISO)")
p.add_argument("--map_leads", type=int, nargs="+", default=[30, 60, 120, 180, 300], help="min")
p.add_argument("--leads", type=int, nargs="+", default=[10, 60, 120, 180, 300], help="min")
p.add_argument("--win_km", type=float, default=60.0)
p.add_argument("--out_dir", default="logs/l7d23_phase2/long_rollout")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

names = [re.sub(r"^pred_", "", os.path.basename(f.rstrip("/")).split(".")[0]) for f in args.preds]
labels = dict(zip(names, args.labels or names))
preds = {n: xr.open_zarr(f).state for n, f in zip(names, args.preds)}
starts = sorted(set.intersection(*(set(s.start_time.values) for s in preds.values())))
efd = preds[names[0]].elapsed_forecast_duration.values
lead_min = (efd / np.timedelta64(1, "m")).astype(int)
gi = preds[names[0]].grid_index.values
print(f"{len(names)} runs, {len(starts)} common starts, leads up to {lead_min[-1]} min", flush=True)

di = xr.open_zarr(DS_I)
truth = di.state.sel(grid_index=gi)
ll = np.rad2deg(np.c_[di.clon.sel(grid_index=gi).values, di.clat.sel(grid_index=gi).values])
R = GridRaster(ll, len(ll)).cuda()
valid = (R.valid > 0.5).cpu().numpy()
ny, nx = R.shape
dx = R.dx_km


def raster(f):
    """(N,) or (N, V) -> (ny, nx) or (V, ny, nx) numpy, NaN outside the interior."""
    a = torch.tensor(np.asarray(f, dtype=np.float32), device="cuda")
    one = a.ndim == 1
    a = a[:, None] if one else a
    r = R.to_raster(a[None])[0].cpu().numpy()
    r[:, ~valid] = np.nan
    return r[0] if one else r


def tsel(t, var):
    return truth.sel(time=t, state_feature=var).values


def psel(n, s, k, var):
    return preds[n].sel(start_time=s, state_feature=var).isel(elapsed_forecast_duration=k).values


def has(n, var):
    return var in preds[n].state_feature.values


# --- maps of one forecast --------------------------------------------------------------------
if args.start:
    s0 = np.datetime64(args.start)
else:
    rain = [np.mean([(tsel(s + e, "rain_gsp_rate") > RAIN_THR).mean() for e in efd[::6]])
            for s in starts]
    s0 = starts[int(np.argmax(rain))]
print(f"map forecast from {s0}", flush=True)
ks = [int(np.where(lead_min == m)[0][0]) for m in args.map_leads if m in lead_min]
ext = [0, nx * dx, 0, ny * dx]
rows = [("truth", "truth")] + [(n, labels[n]) for n in names]
for var in ["t_2m", "wind"]:
    fig, ax = plt.subplots(len(rows), len(ks), figsize=(3.1 * len(ks), 2.3 * len(rows)),
                           sharex=True, sharey=True, constrained_layout=True)
    for j, k in enumerate(ks):
        t = s0 + efd[k]
        for i, (n, lab) in enumerate(rows):
            get = (lambda v: tsel(t, v)) if n == "truth" else (lambda v: psel(n, s0, k, v))
            if var == "t_2m":
                f = get("t_2m")
                f = f - np.median(f)
                im = ax[i, j].imshow(raster(f), origin="lower", extent=ext, cmap="RdBu_r",
                                     vmin=-3, vmax=3)
            else:
                f = np.hypot(get("u_10m"), get("v_10m"))
                im = ax[i, j].imshow(raster(f), origin="lower", extent=ext, cmap="viridis",
                                     vmin=0, vmax=12)
            if n == "truth" or has(n, "rain_gsp_rate"):
                rr = raster((get("rain_gsp_rate") > RAIN_THR).astype(np.float32))
                ax[i, j].contour(np.nan_to_num(rr), [0.5], colors="k", linewidths=0.5,
                                 extent=ext, origin="lower")
            if i == 0:
                ax[i, j].set_title(f"+{lead_min[k]} min")
            if j == 0:
                ax[i, j].set_ylabel(f"{lab}\nkm")
    for a in ax[-1]:
        a.set_xlabel("km")
    unit = "t_2m minus domain median (K)" if var == "t_2m" else "10 m wind speed (m/s)"
    fig.colorbar(im, ax=ax, shrink=0.6, label=unit)
    fig.suptitle(f"Forecast from {str(s0)[:16]} UTC; contours: rain > 0.1 mm/h "
                 "(truth, and runs that predict rain)")
    fig.savefig(f"{args.out_dir}/maps_{var}.png", dpi=110)
    plt.close(fig)

# --- quantile-quantile plots and spectra over all forecasts ----------------------------------
q = np.concatenate([[0.0005, 0.001, 0.002, 0.005], np.linspace(0.01, 0.99, 99),
                    [0.995, 0.998, 0.999, 0.9995]])
kl = [int(np.where(lead_min == m)[0][0]) for m in args.leads if m in lead_min]
nw = int(round(args.win_km / dx))
vt = torch.tensor(valid, device="cuda")
inside = -F.max_pool2d(-vt.float()[None, None], 3, 1, 1)[0, 0] > 0.5
wins = [(j, i) for j in range(0, ny - nw + 1, nw // 2) for i in range(0, nx - nw + 1, nw // 2)
        if inside[j: j + nw, i: i + nw].all()]
h2 = torch.hann_window(nw, periodic=False, device="cuda")
h2 = h2[:, None] * h2[None]
kf = torch.fft.fftfreq(nw, d=dx, device="cuda")
kr = torch.sqrt(kf[:, None] ** 2 + kf[None] ** 2)
edges = np.geomspace(0.5, args.win_km / 2, 16)
bmask = [(kr >= 1 / b) & (kr < 1 / a) for a, b in zip(edges[:-1], edges[1:])]
wl_mid = np.sqrt(edges[:-1] * edges[1:])
SV = ["t_2m", "u_10m"]
print(f"spectra: {len(wins)} windows of {args.win_km:g} km", flush=True)


def spec(f):
    """(N, V) -> (V, nbands) mean power."""
    a = torch.tensor(np.asarray(f, dtype=np.float32), device="cuda")
    r = R.to_raster(a[None])[0]
    w = torch.stack([r[:, j: j + nw, i: i + nw] for j, i in wins], 1)
    w = (w - w.mean((-1, -2), keepdim=True)) * h2
    pw = torch.fft.fft2(w).abs() ** 2
    return torch.stack([pw[..., m].mean(-1).mean(1) for m in bmask], -1).cpu().numpy()


vals = {(n, k): [] for n in ["truth"] + names for k in kl}
anom = {(n, k): [] for n in ["truth"] + names for k in kl}
sp = {(n, k): [] for n in ["truth"] + names for k in kl}
for i, s in enumerate(starts):
    for k in kl:
        t = s + efd[k]
        tr = truth.sel(time=t, state_feature=SV).transpose("grid_index", "state_feature").values
        fs = {"truth": tr}
        for n in names:
            fs[n] = preds[n].sel(start_time=s, state_feature=SV).isel(
                elapsed_forecast_duration=k).transpose("grid_index", "state_feature").values
        for n, f in fs.items():
            vals[(n, k)].append(f[:, 0])
            anom[(n, k)].append(f[:, 0] - np.median(f[:, 0]))
            sp[(n, k)].append(spec(f))
    if i % 20 == 0:
        print(f"  start {i + 1}/{len(starts)}", flush=True)

rows = []
for (n, k), v in sp.items():
    pw = np.mean(v, 0)
    for iv, var in enumerate(SV):
        for ib, w in enumerate(wl_mid):
            rows.append((n, lead_min[k], var, w, pw[iv, ib]))
spdf = pd.DataFrame(rows, columns=["run", "lead_min", "var", "wavelength_km", "power"])
spdf.to_csv(f"{args.out_dir}/spectra.csv", index=False)

cmap = plt.get_cmap("plasma")
col = {k: cmap(c) for k, c in zip(kl, np.linspace(0, 0.85, len(kl)))}
fig, ax = plt.subplots(2, len(names), figsize=(4.6 * len(names), 8.6), constrained_layout=True)
ax = np.atleast_2d(ax.T).T if len(names) == 1 else ax
for r, (src, what) in enumerate([(vals, "t_2m (K)"), (anom, "t_2m minus domain median (K)")]):
    for c, n in enumerate(names):
        a = ax[r, c]
        for k in kl:
            qt = np.quantile(np.concatenate(src[("truth", k)]), q)
            qf = np.quantile(np.concatenate(src[(n, k)]), q)
            a.plot(qt, qf, ".-", ms=3, lw=1, color=col[k], label=f"+{lead_min[k]} min")
        lo, hi = a.get_xlim()
        a.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        a.set_xlabel(f"truth {what}")
        a.set_ylabel(f"forecast {what}")
        a.set_title(labels[n])
        a.legend(fontsize=8)
fig.suptitle(f"Quantile-quantile plots of t_2m, {len(starts)} forecasts, all interior cells "
             "(quantiles 0.05 % to 99.95 %)")
fig.savefig(f"{args.out_dir}/qq_t_2m.png", dpi=110)
plt.close(fig)

rcol = {n: c for n, c in zip(names, plt.get_cmap("tab10").colors)}
fig, ax = plt.subplots(len(SV), len(kl), figsize=(3.6 * len(kl), 3.4 * len(SV)),
                       constrained_layout=True, sharex=True, sharey="row")
for r, var in enumerate(SV):
    d = spdf[spdf["var"] == var]
    for c, k in enumerate(kl):
        tr = d[(d.run == "truth") & (d.lead_min == lead_min[k])].power.values
        for n in names:
            f = d[(d.run == n) & (d.lead_min == lead_min[k])].power.values
            ax[r, c].loglog(wl_mid, f / tr, color=rcol[n], lw=1.4, label=labels[n])
        ax[r, c].axhline(1, color="k", lw=0.8)
        ax[r, c].set_title(f"{var}, +{lead_min[k]} min")
        ax[-1, c].set_xlabel("wavelength (km)")
    ax[r, 0].set_ylabel("power forecast / truth")
ax[0, 0].legend(fontsize=8)
fig.suptitle(f"Spectral power relative to the truth, {len(starts)} forecasts, "
             f"{len(wins)} windows of {args.win_km:g} km")
fig.savefig(f"{args.out_dir}/spectra.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(1, len(kl), figsize=(3.6 * len(kl), 3.8), constrained_layout=True,
                       sharex=True, sharey=True)
for c, k in enumerate(kl):
    qt = np.quantile(np.concatenate(anom[("truth", k)]), q)
    for n in names:
        ax[c].plot(qt, np.quantile(np.concatenate(anom[(n, k)]), q), ".-", ms=2.5, lw=1,
                   color=rcol[n], label=labels[n])
    lo, hi = qt[0] - 0.1, qt[-1] + 0.1
    ax[c].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[c].set_title(f"+{lead_min[k]} min")
    ax[c].set_xlabel("truth anomaly (K)")
ax[0].set_ylabel("forecast anomaly (K)")
ax[0].legend(fontsize=8)
fig.suptitle("Quantile-quantile plots of t_2m minus the domain median, per run")
fig.savefig(f"{args.out_dir}/qq_by_run.png", dpi=110)
plt.close(fig)

# --- a summary table: RMSE and quantiles of the cold tail per lead ---------------------------
rows = []
for k in kl:
    tv = np.concatenate(anom[("truth", k)])
    for n in names:
        fv = np.concatenate(anom[(n, k)])
        rmse = np.sqrt(np.mean((np.concatenate(vals[(n, k)]) - np.concatenate(vals[("truth", k)])) ** 2))
        rows.append(dict(run=labels[n], lead_min=lead_min[k], rmse_t2m=rmse,
                         anom_q001_truth=np.quantile(tv, 0.001), anom_q001=np.quantile(fv, 0.001),
                         anom_q01_truth=np.quantile(tv, 0.01), anom_q01=np.quantile(fv, 0.01),
                         anom_std_truth=tv.std(), anom_std=fv.std()))
tab = pd.DataFrame(rows)
tab.to_csv(f"{args.out_dir}/summary.csv", index=False)
print(tab.round(3).to_string(index=False))
print(f"written {args.out_dir}")
