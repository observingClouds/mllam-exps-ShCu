"""
Example of the truth-free warp advection (neural_lam.warp) for one +10 min forecast:
the displacement is estimated from X_{t-1} and X_t (interior + boundary band) and X_t
is moved by it. Compared with the truth X_{t+1}, persistence and the deterministic
baseline model.

Top row: X_{t-1}; X_t with the estimated displacement per tile (arrows to scale: the
distance moved in 10 min; grey = tile without own estimate, filled from neighbours);
warped X_t; truth X_{t+1}. Bottom row: baseline model forecast; errors of persistence,
model and warp (forecast - truth). Fields in standard deviations, on the 0.25 km raster;
the black line is the edge of the interior domain.

usage: uv run python analysis/plot_warp_example.py [variable] [start time]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from neural_lam.warp import DisplacementEstimator, GridRaster

VAR = sys.argv[1] if len(sys.argv) > 1 else "qv_2m"
START = np.datetime64(sys.argv[2] if len(sys.argv) > 2 else "2020-02-07T03:30")
DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
DS_B = "data/experiment/data/datastore.boundary.l7_domain23.zarr"
MODEL = "logs/l7d23_unroll/pred_l7d23-icon-ext.test10.zarr"
EST_VARS = ["qv_2m", "u_10m", "v_10m", "t_2m"]
OUT = f"docs/figures/l7d23/warp_example_{VAR}.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEAD = np.timedelta64(10, "m")

di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
allvars = list(dict.fromkeys([VAR] + EST_VARS))
mean = di.state__train__mean.sel(state_feature=allvars).values
std = di.state__train__std.sel(state_feature=allvars).values
n_int = di.sizes["grid_index"]
lon_lat = np.rad2deg(np.r_[np.c_[di.clon.values, di.clat.values],
                           np.c_[db.clon.values, db.clat.values]])
raster = GridRaster(lon_lat, n_int).to(DEVICE)
est = DisplacementEstimator(raster).to(DEVICE)


def state(t):
    a = di.state.sel(time=t, state_feature=allvars).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=allvars).transpose("grid_index", "forcing_feature").values
    return torch.tensor((np.r_[a, b] - mean) / std, dtype=torch.float32, device=DEVICE)[None]


xm1, x0, x1 = (state(t) for t in (START - LEAD, START, START + LEAD))
ch = [allvars.index(v) for v in EST_VARS]
disp = est(xm1, x0, channels=ch)
warped = raster.warp(x0, disp)  # (1, n_int, C)
tile_d, corr, ok, centres = est.tile_displacements(xm1, x0, channels=ch)
filled = est._fill_smooth(tile_d, ok)[0].permute(1, 2, 0)  # (Ly, Lx, 2)

c = allvars.index(VAR)
pred = (xr.open_zarr(MODEL).state.sel(start_time=START, state_feature=VAR)
        .isel(elapsed_forecast_duration=0).values - mean[c]) / std[c]


def to_img(values_interior=None, values_all=None):
    """Interior (n_int,) or all-node (N,) values -> raster image, NaN outside the valid area."""
    if values_all is None:
        v = torch.full((len(lon_lat),), float("nan"), device=DEVICE)
        v[:n_int] = torch.as_tensor(values_interior, dtype=torch.float32, device=DEVICE)
        values_all = v
    img = raster.to_raster(torch.nan_to_num(values_all, nan=0.0)[None, :, None])[0, 0]
    inside = raster.to_raster(torch.isfinite(values_all).float()[None, :, None])[0, 0]
    img[(raster.valid < 1) | (inside < 0.999)] = float("nan")
    return img.cpu().numpy()


fields = {
    f"$X_{{t-1}}$ ({str(START - LEAD)[11:16]})": to_img(values_all=xm1[0, :, c]),
    f"$X_t$ ({str(START)[11:16]}) + displacement": to_img(values_all=x0[0, :, c]),
    "warped $X_t$ (no training)": to_img(warped[0, :, c]),
    f"truth $X_{{t+1}}$ ({str(START + LEAD)[11:16]})": to_img(values_all=x1[0, :, c]),
    "baseline model, +10 min (colours as top row)": to_img(pred),
}
truth = x1[0, :n_int, c].cpu().numpy()
rmse = lambda f: np.sqrt(np.mean((f - truth) ** 2))  # noqa: E731
p0 = x0[0, :n_int, c].cpu().numpy()
w0 = warped[0, :, c].cpu().numpy()
errors = {
    f"persistence − truth (RMSE {rmse(p0):.2f})": to_img(p0 - truth),
    f"model − truth (RMSE {rmse(pred):.2f})": to_img(pred - truth),
    f"warp − truth (RMSE {rmse(w0):.2f})": to_img(w0 - truth),
}

ny, nx = raster.shape
x0_, y0_ = raster.origin
extent = [x0_, x0_ + raster.dx_km * (nx - 1), y0_, y0_ + raster.dx_km * (ny - 1)]
interior = to_img(np.ones(n_int))
interior = np.where(np.isnan(interior), 0.0, 1.0)

vals = np.concatenate([f[np.isfinite(f)] for f in fields.values()])
vmin, vmax = np.percentile(vals, [1, 99])
emax = np.nanpercentile(np.abs(np.concatenate([e[np.isfinite(e)] for e in errors.values()])), 99)

fig, axes = plt.subplots(2, 4, figsize=(20, 9.2), constrained_layout=True)
panels = list(fields.items()) + list(errors.items())
for ax, (title, img) in zip(axes.flat, panels):
    is_err = "truth (RMSE" in title
    im = ax.imshow(img, origin="lower", extent=extent, interpolation="nearest",
                   cmap="RdBu_r" if is_err else "viridis",
                   vmin=-emax if is_err else vmin, vmax=emax if is_err else vmax)
    ax.contour(interior, levels=[0.5], colors="k", linewidths=0.8, origin="lower", extent=extent)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)
    if ax in axes[:, 0]:
        ax.set_ylabel("km north")
    if ax in axes[1]:
        ax.set_xlabel("km east")
    if is_err and title.startswith("warp"):
        fig.colorbar(im, ax=axes[1, :], shrink=0.9, label="forecast − truth (std)")
    if title.startswith("truth"):
        fig.colorbar(im, ax=axes[0, :], shrink=0.9, label=f"{VAR} (std)")

# displacement arrows (every 2nd tile), to scale: arrow = distance moved in 10 min
ax = axes[0, 1]
cen, f, k = centres.cpu().numpy(), filled.cpu().numpy(), ok[0].cpu().numpy()
sl = (slice(None, None, 2), slice(None, None, 2))
inside_tile = raster.sample(raster.valid[None, None], centres.reshape(1, -1, 2))[0, :, 0]
inside_tile = (inside_tile.reshape(cen.shape[:2]).cpu().numpy() > 0.999)
for own, colour in ((True, "white"), (False, "0.6")):
    m = (k == own) & inside_tile
    ax.quiver(cen[..., 0][sl][m[sl]], cen[..., 1][sl][m[sl]], f[..., 0][sl][m[sl]], f[..., 1][sl][m[sl]],
              color=colour, angles="xy", scale_units="xy", scale=1, width=0.004,
              headwidth=3, edgecolor="k", linewidth=0.3)
dm = disp[0].norm(dim=1).cpu().numpy()
ax.text(0.02, 0.02, f"displacement per 10 min: median {np.median(dm):.1f} km\n"
        f"arrows to scale; grey: filled from neighbours",
        transform=ax.transAxes, fontsize=8, color="w", va="bottom",
        bbox=dict(facecolor="k", alpha=0.5, lw=0))

fig.suptitle(f"Warp advection without training, {VAR}, forecast from {str(START)[:16]} "
             f"(l7_domain23); displacement estimated from $X_{{t-1}}$ and $X_t$ only",
             fontsize=13)
fig.savefig(OUT, dpi=110)
print(f"saved {OUT}; RMSE persistence {rmse(p0):.3f}, model {rmse(pred):.3f}, warp {rmse(w0):.3f}")
