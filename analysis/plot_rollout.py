"""
One test forecast (rollout) on an interior domain: maps of truth / predictions over lead time
for one variable, and time series at one grid point for several variables.

usage: plot_rollout.py <interior ds zarr> <out png> <map var> name=pred.zarr [name=pred.zarr ...]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

ds_path, out, mvar = sys.argv[1:4]
preds = {k: xr.open_zarr(v).state for k, v in (a.split("=", 1) for a in sys.argv[4:])}
names = list(preds)
ds = xr.open_zarr(ds_path)
state = ds.state
lon, lat = np.rad2deg(ds.clon.values), np.rad2deg(ds.clat.values)
p0 = preds[names[0]]
assert np.array_equal(p0.grid_index.values, ds.grid_index.values)
leads = p0.elapsed_forecast_duration.values
dt = leads[0]

# forecast with the most rain variability at its start
starts = p0.start_time.values
rain = state.sel(state_feature="rain_gsp_rate", time=starts).std("grid_index").compute()
t0 = pd.Timestamp(rain.time.values[int(rain.argmax())])
print("start time", t0)
times = t0 + pd.to_timedelta(leads)
truth = state.sel(time=[t0, *times]).compute()  # (time, grid, feat)
fc = {n: p.sel(start_time=t0).compute() for n, p in preds.items()}  # (lead, grid, feat)

# grid point: strongest rain at the start of the forecast
gp = int(truth.sel(state_feature="rain_gsp_rate").isel(time=0).argmax())

tsvars = ["u_10m", "t_2m", "qv_2m", "rain_gsp_rate"]
ncol = len(leads) + 1
fig = plt.figure(figsize=(2.9 * ncol, 1.75 * (len(names) + 1) + 3.2))
outer = fig.add_gridspec(2, 1, height_ratios=[1.75 * (len(names) + 1), 2.9], hspace=0.22)
gs = outer[0].subgridspec(len(names) + 1, ncol, hspace=0.08, wspace=0.04)
gts = outer[1].subgridspec(1, len(tsvars), wspace=0.28)
rows = [("truth", truth.sel(state_feature=mvar).values)]
for n in names:
    v = fc[n].sel(state_feature=mvar).values
    rows.append((n, np.concatenate([truth.sel(state_feature=mvar).values[:1], v])))
vmin, vmax = np.percentile(rows[0][1], [1, 99])
cmap = "Blues" if mvar.startswith("rain") else "viridis"
aspect = 1 / np.cos(np.deg2rad(lat.mean()))
for r, (label, arr) in enumerate(rows):
    for c in range(ncol):
        ax = fig.add_subplot(gs[r, c])
        sc = ax.scatter(lon, lat, c=arr[c], s=0.08, cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True, lw=0)
        ax.set_aspect(aspect)
        ax.set_xticks([])
        ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(label, fontsize=11)
        if r == 0:
            ax.set_title("initial state" if c == 0 else f"+{(leads[c - 1] / np.timedelta64(1, 'm')):.0f} min",
                         fontsize=11)
        if r == 0 and c == 0:
            ax.plot(lon[gp], lat[gp], "x", c="#d1495b", ms=8, mew=2)
        if label != "truth" and c > 0:
            err = np.sqrt(np.mean((arr[c] - rows[0][1][c]) ** 2))
            ax.text(0.02, 0.02, f"RMSE {err:.3g}", transform=ax.transAxes, fontsize=8,
                    bbox=dict(fc="white", alpha=0.8, lw=0))
cb = fig.colorbar(sc, ax=fig.axes[:ncol * len(rows)], shrink=0.85, pad=0.01, aspect=30)
cb.set_label(mvar)

# time series at the grid point
window = state.isel(grid_index=gp).sel(time=slice(t0 - 6 * dt, times[-1] + 6 * dt)).compute()
cols = {names[0]: "#edae49", names[-1]: "#1b998b"}
for i, v in enumerate(tsvars):
    ax = fig.add_subplot(gts[0, i])
    ax.plot(window.time, window.sel(state_feature=v), "-o", ms=3, c="k", label="truth")
    for n in names:
        y = np.concatenate([[float(truth.sel(state_feature=v).isel(time=0, grid_index=gp))],
                            fc[n].sel(state_feature=v).values[:, gp]])
        ax.plot([t0, *times], y, "-o", ms=4, c=cols.get(n), label=n)
    ax.axvline(t0, c="grey", ls=":", lw=1)
    ax.set_title(f"{v} at the red cross", fontsize=11)
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.grid(alpha=0.3)
    if i == 0:
        ax.legend(fontsize=8)
domain = ds_path.rstrip("/").split("/")[-1].replace("datastore.interior.", "").replace(".zarr", "")
fig.suptitle(f"{domain} test forecast from {t0:%Y-%m-%d %H:%M} UTC: {mvar} (maps), "
             f"time series at the red cross ({lat[gp]:.2f}°N, {lon[gp]:.2f}°E)", fontsize=13, y=0.93)
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved", out)
