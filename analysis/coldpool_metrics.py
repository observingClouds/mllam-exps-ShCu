"""
Phase-0 metrics that can see cold pools (docs/l7d23_next_experiments.md, E0.3-E0.5), for
rollout predictions on l7_domain23 and two references made from X_t: persistence and the
warp (X_t moved by k * d, d estimated from X_{t-1} -> X_t as in score_phase2.py).

All metrics are computed on the 0.25 km raster of the interior (neural_lam.warp.GridRaster,
linear interpolation from the triangle centres; below about 1 km the interpolation
smooths truth and forecasts alike), in physical units, at leads 0 (X_t) to L.

E0.5 spectra     2-D power spectra of t_2m, qv_2m, u_10m in square windows (--win_km,
                 every win/2, all pixels inside the interior), mean removed, 2-D Hann
                 window; mean power per wavelength band. Reported as the ratio
                 forecast / truth per band (1 = right amount of variance at that scale).
E0.3 cold pools  t_2m anomaly from the 20 km moving mean below -0.5 K (and -1 K);
                 connected pixels (8-connected) of >= 1 km^2. Per lead: objects per
                 1000 km^2, mean and p90 area, mean anomaly in objects, area fraction,
                 and the pixel hit rate / false-alarm ratio against the truth's mask.
                 Births and deaths per hour per 1000 km^2: an object at step k is born
                 if it overlaps no object of step k-1, neither in place nor moved by the
                 domain-median d (the same d for truth and forecasts), with 0.5 km
                 tolerance; an object of step k-1 dies if it overlaps none of step k in
                 the same sense. Step 0 is X_t for all runs. A birth is any object
                 that appears where there was none (also by crossing the threshold);
                 splits and mergers are neither births nor deaths.
E0.4 fronts      p99 and p99.9 of |grad t_2m| (K/km) and of the 10 m convergence
                 -div v (1e-3/s), pooled over pixels and forecasts (histograms).

Pixels used: the interior raster eroded by 10 km (the 20 km moving mean needs a full
window; the same region for all metrics except the spectra).

Writes a CSV (--out) and prints the tables.

usage:
  uv run python analysis/coldpool_metrics.py logs/l7d23_phase2/pred_p2-g0.test6.zarr \\
      logs/l7d23_phase2/pred_p2-g4-ar4.test6.zarr [--stride 10]
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
import xarray as xr

from neural_lam.warp import DisplacementEstimator, GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
DS_B = "data/experiment/data/datastore.boundary.l7_domain23.zarr"
SPEC_VARS = ["t_2m", "qv_2m", "u_10m"]
EST_VARS = ["qv_2m", "u_10m", "v_10m", "t_2m"]  # as the default --advect_vars
ALLVARS = list(dict.fromkeys(SPEC_VARS + EST_VARS))
STEP_S = 600.0
BG_KM, MARGIN_KM, MIN_AREA_KM2 = 20.0, 10.0, 1.0
THRESHOLDS = [-0.5, -1.0]  # K, t_2m anomaly
WL_BANDS = [(0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 40)]  # km
GRAD_MAX, CONV_MAX, NBIN = 10.0, 20.0, 4000  # K/km, 1e-3/s, histogram bins

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("preds", nargs="+", help="prediction zarrs (pred_<run>.<tag>.zarr)")
p.add_argument("--stride", type=int, default=10, help="every n-th common start")
p.add_argument("--win_km", type=float, default=40.0, help="spectral window size")
p.add_argument("--out", default="logs/l7d23_phase2/coldpool_metrics.csv")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
dev = args.device

# --- data and grids -------------------------------------------------------------------
di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
mean = di.state__train__mean.sel(state_feature=ALLVARS).values
std = di.state__train__std.sel(state_feature=ALLVARS).values
n_int = di.sizes["grid_index"]
ll_i = np.rad2deg(np.c_[di.clon.values, di.clat.values])
ll_b = np.rad2deg(np.c_[db.clon.values, db.clat.values])
t0 = time.perf_counter()
full = GridRaster(np.r_[ll_i, ll_b], n_int).to(dev)  # warp reference: interior + band
inner = GridRaster(ll_i, n_int).to(dev)  # all metrics: interior only
est = DisplacementEstimator(full).to(dev)
est_ch = [ALLVARS.index(v) for v in EST_VARS]
print(f"rasters built in {time.perf_counter() - t0:.0f} s on {dev}", flush=True)

dx = inner.dx_km
ny, nx = inner.shape
valid = inner.valid > 0.5


def erode(mask, km):
    m = int(round(km / dx))
    return -F.max_pool2d(-mask.float()[None, None], 2 * m + 1, 1, m)[0, 0] > 0.5


region = erode(valid, MARGIN_KM)  # pixels with a full 20 km window inside the interior
region_np = region.cpu().numpy()
area_km2 = region_np.sum() * dx * dx
min_px = int(np.ceil(MIN_AREA_KM2 / dx**2))
print(f"region {area_km2:.0f} km^2 (interior eroded by {MARGIN_KM:g} km)", flush=True)

# spectral windows: squares fully inside the interior, every win/2
nw = int(round(args.win_km / dx))
inside = erode(valid, dx)  # one pixel margin
wins = [(j, i) for j in range(0, ny - nw + 1, nw // 2) for i in range(0, nx - nw + 1, nw // 2)
        if inside[j : j + nw, i : i + nw].all()]
assert wins, f"no {args.win_km:g} km window fits into the interior"
hann = torch.hann_window(nw, periodic=False, device=dev)
hann2 = hann[:, None] * hann[None]
kf = torch.fft.fftfreq(nw, d=dx, device=dev)  # cycles per km
kr = torch.sqrt(kf[:, None] ** 2 + kf[None] ** 2)
wl = torch.where(kr > 0, 1.0 / kr.clamp(min=1e-9), torch.inf)  # wavelength in km
band_of = torch.full_like(wl, -1, dtype=torch.long)
for ib, (lo, hi) in enumerate(WL_BANDS):
    band_of[(wl >= lo) & (wl < hi)] = ib
print(f"{len(wins)} spectral windows of {args.win_km:g} km", flush=True)


def spectra(r):
    """r (L, V, ny, nx) -> (L, V, nbands) mean power per wavelength band."""
    w = torch.stack([r[..., j : j + nw, i : i + nw] for j, i in wins], 2)  # (L, V, W, n, n)
    w = (w - w.mean((-1, -2), keepdim=True)) * hann2
    pw = torch.fft.fft2(w).abs() ** 2
    out = torch.stack([pw[..., band_of == b].mean(-1) for b in range(len(WL_BANDS))], -1)
    return out.mean(2)  # mean over windows


nbg = int(round(BG_KM / dx)) | 1
validf = valid.float()[None, None]


def bg_mean(r):
    """20 km moving mean over valid pixels; r (L, ny, nx)."""
    num = F.avg_pool2d((r * validf[0])[:, None], nbg, 1, nbg // 2)
    den = F.avg_pool2d(validf, nbg, 1, nbg // 2)
    return (num / den.clamp(min=1e-6))[:, 0]


def fronts(r_t, r_u, r_v):
    """|grad t| in K/km and -div v in 1e-3/s at region pixels; (L, Npix) each."""
    gy, gx = torch.gradient(r_t, spacing=dx, dim=(-2, -1))
    grad = torch.sqrt(gx**2 + gy**2)
    du = torch.gradient(r_u, spacing=dx * 1000, dim=-1)[0]
    dv = torch.gradient(r_v, spacing=dx * 1000, dim=-2)[0]
    conv = -(du + dv) * 1000
    return grad[:, region], conv[:, region]


# --- predictions and forecast starts ----------------------------------------------------
names = [re.sub(r"^pred_", "", os.path.basename(f).split(".")[0]) for f in args.preds]
preds = {n: xr.open_zarr(f).state for n, f in zip(names, args.preds)}
common = sorted(set.intersection(*(set(s.start_time.values) for s in preds.values())))
starts = np.array(common)[:: args.stride]
L = min(s.sizes["elapsed_forecast_duration"] for s in preds.values())
lead_td = np.timedelta64(int(STEP_S), "s")
RV = ["t_2m", "qv_2m", "u_10m", "v_10m"]  # raster variables of every field
print(f"{len(names)} runs, {len(starts)} forecasts (stride {args.stride}), {L} leads", flush=True)


def state_full(t):
    """(1, N_all, len(ALLVARS)) physical interior + band state at time t."""
    a = di.state.sel(time=t, state_feature=ALLVARS).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=ALLVARS).transpose("grid_index", "forcing_feature").values
    return torch.tensor(np.r_[a, b], dtype=torch.float32, device=dev)[None]


rv_full = [ALLVARS.index(v) for v in RV]


def load_pred(n, s):
    a = preds[n].sel(start_time=s, state_feature=RV).isel(elapsed_forecast_duration=slice(0, L))
    a = a.transpose("elapsed_forecast_duration", "grid_index", "state_feature").values
    return torch.tensor(a, dtype=torch.float32, device=dev)


# --- accumulation -------------------------------------------------------------------------
acc = {}  # (run, lead, key) -> float
hists = {}  # (run, lead, "grad"|"conv") -> histogram counts
struct = np.ones((3, 3), dtype=bool)
TOL_KM = 0.5  # matching tolerance of the births/deaths tracking
tol = ndi.iterate_structure(ndi.generate_binary_structure(2, 1), int(round(TOL_KM / dx)))


def add(key, val):
    acc[key] = acc.get(key, 0.0) + float(val)


def objects(anom, thr):
    """anom (ny, nx) numpy -> labels, n (objects >= MIN_AREA in the region)."""
    lab, n = ndi.label((anom < thr) & region_np, structure=struct)
    if n == 0:
        return lab, 0
    size = np.bincount(lab.ravel())
    keep = size >= min_px
    keep[0] = False
    remap = np.zeros(n + 1, dtype=np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    return remap[lab], int(keep.sum())


def n_unmatched(lab_a, n_a, other):
    """Objects of lab_a that overlap no pixel of the bool mask `other`."""
    if n_a == 0:
        return 0
    hit = np.bincount(lab_a[other].ravel(), minlength=n_a + 1)[1:]
    return int((hit == 0).sum())


def shift(mask, sy, sx):
    """mask moved by (sy, sx) whole pixels, zero-filled."""
    out = np.zeros_like(mask)
    ys, yd = (slice(0, ny - sy), slice(sy, ny)) if sy >= 0 else (slice(-sy, ny), slice(0, ny + sy))
    xs, xd = (slice(0, nx - sx), slice(sx, nx)) if sx >= 0 else (slice(-sx, nx), slice(0, nx + sx))
    out[yd, xd] = mask[ys, xs]
    return out


def score(name, f, truth_obj, d_px):
    """f (L+1, N, 4) physical fields, lead 0 = X_t; truth_obj from score() of the truth."""
    r = inner.to_raster(f)  # (L+1, 4, ny, nx)
    sp = spectra(r[:, :3])
    anom = (r[:, 0] - bg_mean(r[:, 0])).cpu().numpy()
    grad, conv = fronts(r[:, 0], r[:, 2], r[:, 3])
    objs = {}
    for k in range(L + 1):
        for j, v in enumerate(SPEC_VARS):
            for ib in range(len(WL_BANDS)):
                add((name, k, f"pow|{v}|{ib}"), sp[k, j, ib])
        for q, x in (("grad", grad[k]), ("conv", conv[k])):
            lo, hi = (0.0, GRAD_MAX) if q == "grad" else (-CONV_MAX, CONV_MAX)
            h = torch.histc(x.clamp(lo, hi), NBIN, lo, hi).cpu().numpy()
            hists[(name, k, q)] = hists.get((name, k, q), 0) + h
        for thr in THRESHOLDS:
            lab, n = objects(anom[k], thr)
            objs[(k, thr)] = (lab, n)
            tag = f"{thr:g}"
            add((name, k, f"n|{tag}"), n)
            if n:
                areas = np.bincount(lab.ravel())[1:] * dx * dx
                sums = np.bincount(lab.ravel(), weights=anom[k].ravel())[1:]
                add((name, k, f"area_sum|{tag}"), areas.sum())
                add((name, k, f"area_p90|{tag}"), np.percentile(areas, 90))
                add((name, k, f"anom_sum|{tag}"), (sums / (areas / dx / dx)).sum())
                add((name, k, f"n_p90|{tag}"), 1)
            if truth_obj is not None:  # pixel hit rate and false alarms against the truth
                m_f, m_t = lab > 0, truth_obj[(k, thr)][0] > 0
                add((name, k, f"hit|{tag}"), (m_f & m_t).sum())
                add((name, k, f"tpix|{tag}"), m_t.sum())
                add((name, k, f"fpix|{tag}"), m_f.sum())
            if k > 0:  # births and deaths between k-1 and k
                lab0, n0 = objs[(k - 1, thr)]
                m0, m1 = lab0 > 0, lab > 0
                prev = ndi.binary_dilation(m0 | shift(m0, *d_px), tol)
                add((name, k, f"births|{tag}"), n_unmatched(lab, n, prev))
                nxt = ndi.binary_dilation(m1 | shift(m1, -d_px[0], -d_px[1]), tol)
                add((name, k, f"deaths|{tag}"), n_unmatched(lab0, n0, nxt))
    add((name, 0, "n"), 1)
    return objs


t0 = time.perf_counter()
with torch.no_grad():
    for i, s in enumerate(starts):
        xs = [state_full(s + k * lead_td) for k in range(-1, L + 1)]  # t-1 ... t+L
        xm1, x0 = xs[0], xs[1]
        std_t = torch.tensor(std, device=dev, dtype=torch.float32)
        mean_t = torch.tensor(mean, device=dev, dtype=torch.float32)
        disp = est((xm1 - mean_t) / std_t, (x0 - mean_t) / std_t, channels=est_ch)
        dmed = disp[0].median(0).values.cpu().numpy()  # (x, y) km per step
        d_px = (int(round(dmed[1] / dx)), int(round(dmed[0] / dx)))  # (rows, cols)
        truth = torch.cat([x[:, :n_int, rv_full] for x in xs[1:]])  # (L+1, N, 4)
        r_raw = full.to_raster(x0[..., rv_full])
        here = x0[:, :n_int, rv_full]
        fields = {
            "persistence": here[0].expand(L + 1, -1, -1),
            "warp": torch.cat([here] + [full.warp_raster(r_raw, k * disp, here)[0]
                                        for k in range(1, L + 1)]),
        }
        tobj = score("truth", truth, None, d_px)
        for n in names:
            fields[n] = torch.cat([here, load_pred(n, s)])
        for n, f in fields.items():
            score(n, f, tobj, d_px)
        if (i + 1) % 10 == 0 or i + 1 == len(starts):
            el = time.perf_counter() - t0
            print(f"  {i + 1}/{len(starts)} forecasts, {el / (i + 1):.1f} s each", flush=True)

# --- results ------------------------------------------------------------------------------
centres = {"grad": np.linspace(0, GRAD_MAX, NBIN + 1), "conv": np.linspace(-CONV_MAX, CONV_MAX, NBIN + 1)}


def pct(h, edges, q):
    c = np.cumsum(h) / h.sum()
    return edges[1:][np.searchsorted(c, q)]


rows = []
runs = list(dict.fromkeys(k[0] for k in acc))
nf = acc[("truth", 0, "n")]
for n in runs:
    for k in range(L + 1):
        lead = k * 10
        for j, v in enumerate(SPEC_VARS):
            for ib, (lo, hi) in enumerate(WL_BANDS):
                pw, pt = acc[(n, k, f"pow|{v}|{ib}")], acc[("truth", k, f"pow|{v}|{ib}")]
                rows.append((n, lead, "spectral_ratio", v, f"{lo:g}-{hi:g} km", pw / pt))
        for q in ("grad", "conv"):
            for qq in (0.99, 0.999):
                val = pct(hists[(n, k, q)], centres[q], qq)
                ref = pct(hists[("truth", k, q)], centres[q], qq)
                rows.append((n, lead, f"{q}_p{qq * 100:g}", "", "value", val))
                rows.append((n, lead, f"{q}_p{qq * 100:g}", "", "ratio", val / ref))
        for thr in THRESHOLDS:
            tag = f"{thr:g}"
            g = lambda key: acc.get((n, k, f"{key}|{tag}"), 0.0)  # noqa: E731
            nobj = g("n")
            rows += [
                (n, lead, "objects_per_1000km2", tag, "", nobj / nf / area_km2 * 1000),
                (n, lead, "mean_area_km2", tag, "", g("area_sum") / max(nobj, 1)),
                (n, lead, "p90_area_km2", tag, "", g("area_p90") / max(g("n_p90"), 1)),
                (n, lead, "mean_anomaly_K", tag, "", g("anom_sum") / max(nobj, 1)),
                (n, lead, "area_fraction", tag, "", g("area_sum") / nf / area_km2),
            ]
            if k > 0:
                per = nf * area_km2 / 1000 * (STEP_S / 3600)  # per hour per 1000 km^2
                rows += [(n, lead, "births_per_h_1000km2", tag, "", g("births") / per),
                         (n, lead, "deaths_per_h_1000km2", tag, "", g("deaths") / per)]
            if n != "truth":
                rows += [(n, lead, "hit_rate", tag, "", g("hit") / max(g("tpix"), 1)),
                         (n, lead, "false_alarm_ratio", tag, "",
                          1 - g("hit") / max(g("fpix"), 1))]
df = pd.DataFrame(rows, columns=["run", "lead_min", "metric", "var", "sub", "value"])
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
df.to_csv(args.out, index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
order = ["truth", "persistence", "warp"] + names
show = [0, 10, 30, 60] if L >= 6 else list(range(0, 10 * L + 1, 10))
print(f"\n{len(starts)} forecasts; region {area_km2:.0f} km^2; {len(wins)} spectral windows of "
      f"{args.win_km:g} km")


def table(metric, var=None, sub=None, leads=show, title=None):
    t = df[(df.metric == metric) & df.lead_min.isin(leads)]
    if var is not None:
        t = t[t["var"] == var]
    if sub is not None:
        t = t[t["sub"] == sub]
    t = t.pivot_table(index="run", columns=["var", "sub", "lead_min"], values="value", sort=False)
    t = t.reindex([r for r in order if r in t.index])
    print(f"\n{title or metric}\n{t.round(3).to_string()}")


for v in SPEC_VARS:
    table("spectral_ratio", v, leads=[x for x in [10, 30, 60] if x in show],
          title=f"E0.5 spectral ratio forecast / truth, {v}")
for thr in THRESHOLDS:
    tag = f"{thr:g}"
    for m in ["objects_per_1000km2", "mean_area_km2", "mean_anomaly_K", "area_fraction",
              "births_per_h_1000km2", "deaths_per_h_1000km2", "hit_rate", "false_alarm_ratio"]:
        table(m, tag, title=f"E0.3 {m}, t_2m anomaly < {tag} K")
for m in ["grad_p99", "grad_p99.9", "conv_p99", "conv_p99.9"]:
    table(m, sub="ratio", title=f"E0.4 {m} forecast / truth")
print(f"\nwritten {args.out}")
