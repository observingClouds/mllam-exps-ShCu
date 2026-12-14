"""
Scale-split advection oracle at +10 min: which scales must a model move to reach the
oracle's skill?

Same tiles, grid and shift search as analysis/advection_oracle.py. The initial field is
split into a large-scale part L (Gaussian low-pass, cutoff wavelength `lam`, where the
amplitude response is 1/2) and a small-scale rest S = x0 - L. Per tile, with the
displacement d that best matches the truth (from the full field), the candidates are:

  full        a * x0(. - d)                       all scales moved (= advection_oracle.py)
  L moved     a * L(. - d) + b * S(.)             only large scales moved, small scales
                                                  stay in place (what a model can do whose
                                                  graph moves only scales > lam)
  L only      a * L(. - d)                        small scales dropped
  past d      a * x0(. - d_past)                  displacement from the match t-1 -> t,
                                                  i.e. without the truth's displacement

a, b are the MSE-optimal coefficients (from the truth: optimistic). Scores are RMSE of
the within-tile anomalies relative to the truth's anomaly std, and the std ratio.

usage: uv run python analysis/advection_oracle_scales.py [n_forecast_stride]
"""
import sys

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

DS = "data/experiment/data/datastore.interior.l7_domain23.zarr"
VARS = ["qv_2m", "t_2m", "u_10m"]
DX = 0.35  # km
TILE = 20.0  # km
MAXS = 12.0  # km, shift search radius
LAMS = [1.5, 3.0, 6.0]  # km, cutoff wavelengths: ~2x spacing of mesh levels 0, 1, 2
STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 60

ds = xr.open_zarr(DS)
lat, lon = np.rad2deg(ds.clat.values), np.rad2deg(ds.clon.values)
coslat = np.cos(np.deg2rad(lat.mean()))
x, y = (lon - lon.mean()) * 111.2 * coslat, (lat - lat.mean()) * 111.2  # km
tree = cKDTree(np.c_[x, y])
nt, ms = int(round(TILE / DX)), int(round(MAXS / DX))
xs = np.arange(np.percentile(x, 20), np.percentile(x, 80), DX)
ys = np.arange(np.percentile(y, 20), np.percentile(y, 80), DX)
X, Y = np.meshgrid(xs, ys)
dist, idx = tree.query(np.c_[X.ravel(), Y.ravel()])
assert dist.max() < 0.5, dist.max()
idx = idx.reshape(X.shape)
ny, nx = idx.shape
tiles = [(j, i) for j in range(ms, ny - nt - ms, nt) for i in range(ms, nx - nt - ms, nt)]

MODEL = "logs/l7d23_unroll/pred_l7d23-icon-ext.test10.zarr"  # deterministic baseline
pred = xr.open_zarr(MODEL).state
lead = np.timedelta64(10, "m")
starts = pred.start_time.values[::STRIDE]  # same forecasts as advection_oracle.py
print(f"grid {ny}x{nx} at {DX} km, {len(tiles)} tiles of {TILE:.0f} km, "
      f"{len(starts)} forecasts", flush=True)

# Gaussian sigma for an amplitude response of 1/2 at wavelength lam: lam = 5.34 sigma
SIG = {lam: lam / 5.34 / DX for lam in LAMS}


def best_shift(t, big):
    """Integer offset of `big` (tile + margin ms) that maximizes the correlation with t."""
    t = t - t.mean()
    num = fftconvolve(big, t[::-1, ::-1], mode="valid")
    ones = np.ones_like(t)
    s1 = fftconvolve(big, ones, mode="valid")
    s2 = fftconvolve(big ** 2, ones, mode="valid")
    var = s2 - s1 ** 2 / t.size
    corr = num / np.sqrt(np.maximum(var, 1e-30) * (t ** 2).sum())
    j, i = np.unravel_index(np.argmax(corr), corr.shape)
    return j, i


def anom(a):
    return a - a.mean()


def fit(t, cols):
    """MSE-optimal linear combination of the anomaly fields `cols` for target t."""
    A = np.stack([c.ravel() for c in cols], axis=1)
    coef, *_ = np.linalg.lstsq(A, t.ravel(), rcond=None)
    return (A @ coef).reshape(t.shape)


names = ["persistence", "baseline model", "full", "past d"]
# truth-free: displacement from t-1 -> t, one damping factor for all tiles
GLOBAL = ["past d, global a"] + [f"past d L{lam:g}, global a" for lam in LAMS]
gsum = {v: {n: np.zeros(3) for n in GLOBAL} for v in VARS}  # sum f*t, f*f, t*t
for lam in LAMS:
    names += [f"L{lam:g} moved", f"L{lam:g} only"]
sse = {v: {n: 0.0 for n in names} for v in VARS}
vp = {v: {n: 0.0 for n in names} for v in VARS}
vt = {v: 0.0 for v in VARS}
shifts = []
for k, t0 in enumerate(starts):
    sel = dict(state_feature=VARS)
    xm1, x0, x1 = (ds.state.sel(time=t, **sel).transpose("grid_index", "state_feature").values
                   for t in (t0 - lead, t0, t0 + lead))
    xp = (pred.sel(start_time=t0, state_feature=VARS).isel(elapsed_forecast_duration=0)
          .transpose("grid_index", "state_feature").values)
    for jv, v in enumerate(VARS):
        gm1, g0, g1, gp = xm1[idx, jv], x0[idx, jv], x1[idx, jv], xp[idx, jv]
        low = {lam: gaussian_filter(g0, SIG[lam], mode="nearest") for lam in LAMS}
        for (j, i) in tiles:
            sl = (slice(j, j + nt), slice(i, i + nt))
            bsl = (slice(j - ms, j + nt + ms), slice(i - ms, i + nt + ms))
            t = anom(g1[sl])
            sj, si = best_shift(g1[sl], g0[bsl])
            pj, pi = best_shift(g0[sl], gm1[bsl])  # where the tile's structure was at t-1
            # steady motion: the tile's structure at t+1 comes from the same offset at t
            qj, qi = pj, pi
            if v == "u_10m":
                shifts.append(((ms - sj) * DX, (ms - si) * DX, (ms - pj) * DX, (ms - pi) * DX))
            mv = lambda f, a, b: anom(f[bsl][a:a + nt, b:b + nt])  # noqa: E731
            free = {"past d, global a": mv(g0, qj, qi)}
            free.update({f"past d L{lam:g}, global a": mv(low[lam], qj, qi) for lam in LAMS})
            for n, f in free.items():
                gsum[v][n] += [(f * t).sum(), (f * f).sum(), (t * t).sum()]
            fields = {"persistence": anom(g0[sl]), "baseline model": anom(gp[sl]),
                      "full": fit(t, [mv(g0, sj, si)]),
                      "past d": fit(t, [mv(g0, qj, qi)])}
            for lam in LAMS:
                Lm, S = mv(low[lam], sj, si), anom((g0 - low[lam])[sl])
                fields[f"L{lam:g} moved"] = fit(t, [Lm, S])
                fields[f"L{lam:g} only"] = fit(t, [Lm])
            for n, f in fields.items():
                sse[v][n] += ((f - t) ** 2).sum()
                vp[v][n] += (f ** 2).sum()
            vt[v] += (t ** 2).sum()
    print(f"  forecast {k + 1}/{len(starts)}", flush=True)

print("\n+10 min, within-tile anomalies: relative RMSE | std ratio")
print(f"{'':16s}" + "".join(f"{v:>18s}" for v in VARS))
for n in names:
    print(f"{n:16s}" + "".join(
        f"{np.sqrt(sse[v][n] / vt[v]):10.3f} | {np.sqrt(vp[v][n] / vt[v]):4.2f}" for v in VARS))
for n in GLOBAL:
    row = f"{n:24s}"
    for v in VARS:
        ft, ff, tt = gsum[v][n]
        a = ft / ff
        row += f"{np.sqrt((tt - 2 * a * ft + a * a * ff) / tt):8.3f} | {a * np.sqrt(ff / tt):4.2f} (a={a:.2f})"
    print(row)

s = np.array(shifts)  # (n, 4): truth dy, dx, past dy, dx (km per 10 min; +x = displacement)
mag = np.hypot(s[:, 0], s[:, 1])
print("\ndisplacement per 10 min from u_10m tiles (km): "
      f"median {np.median(mag):.1f}, p90 {np.percentile(mag, 90):.1f}, "
      f"p99 {np.percentile(mag, 99):.1f}, at search limit {np.mean(mag >= MAXS - DX):.1%}")
err = np.hypot(s[:, 0] - s[:, 2], s[:, 1] - s[:, 3])
print(f"|d_truth - d_past| (km): median {np.median(err):.1f}, p90 {np.percentile(err, 90):.1f}")
