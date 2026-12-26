"""
Which fixed decoder weights leave no imprint of the level-0 mesh (docs/l7d23_next_experiments.md, 2n)?

Takes the truth u_10m tendency saved by analysis/probe_wind_gridscale.py (npz, key "truth"),
averages it onto the level-0 mesh nodes along the g2m edges, and decodes it back with fixed
weights: on the 3-corner m2g of G0 and on the 12-nearest-node m2g
(src/build_icon_graph.py --m2g_knn 12). Prints the power per wavelength band, the mesh
imprint (power at 0.9-1.1 km relative to 4-10 km; the truth's own is about 1e-5) and the
power kept at 2-4 km relative to the truth.

usage (from the repo root):
  PYTHONPATH=<neural-lam-equivariant> uv run python analysis/decoder_kernel_test.py probe.npz
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

from neural_lam.warp import GridRaster

tr = torch.tensor(np.load(sys.argv[1])["truth"]).cuda()  # (forecasts, interior cells)
N = tr.shape[1]
def load(g, f): return torch.load(f"data/graph/{g}/{f}").cuda()
G3, G12 = "icon_tree123ext_l7_domain23_hierarchical", "icon_tree123ext_m2gk12_l7_domain23_hierarchical"
g2m = load(G3, "g2m_edge_index.pt"); keep = g2m[0] < N; gs, gr = g2m[0, keep], g2m[1, keep]
M = int(g2m[1].max()) + 1
cnt = torch.zeros(M, device="cuda").index_add_(0, gr, torch.ones_like(gr, dtype=torch.float))
mesh = torch.zeros(tr.shape[0], M, device="cuda").index_add_(1, gr, tr[:, gs]) / cnt.clamp(min=1)
def decode(g, w_fn):
    ei = load(g, "m2g_edge_index.pt"); d = load(g, "m2g_features.pt")[:, 0].float() / 1000  # km
    w = w_fn(d, ei[1]); s = torch.zeros(N, device="cuda").index_add_(0, ei[1], w)
    w = w / s[ei[1]]
    return torch.zeros(tr.shape[0], N, device="cuda").index_add_(1, ei[1], w * mesh[:, ei[0]])
ei12 = load(G12, "m2g_edge_index.pt"); d12 = load(G12, "m2g_features.pt")[:, 0].float().view(N, 12) / 1000
rmin = d12[:, -1].min().item(); print(f"12th-neighbour distance: min {rmin:.3f} km, median {d12[:, -1].median():.3f}")
def wend(R): return lambda d, r: torch.clamp(1 - d / R, min=0) ** 4 * (4 * d / R + 1) + 1e-12
cases = {
    "3 corners, inverse distance^2": (G3, lambda d, r: 1 / d.clamp(min=1e-3) ** 2),
    "3 corners, uniform": (G3, lambda d, r: torch.ones_like(d)),
    "12 nn, uniform": (G12, lambda d, r: torch.ones_like(d)),
    "12 nn, gaussian sigma 0.3 km": (G12, lambda d, r: torch.exp(-d ** 2 / (2 * 0.3 ** 2))),
    "12 nn, gaussian sigma 0.35 km": (G12, lambda d, r: torch.exp(-d ** 2 / (2 * 0.35 ** 2))),
    "12 nn, gaussian sigma 0.4 km": (G12, lambda d, r: torch.exp(-d ** 2 / (2 * 0.4 ** 2))),
    "12 nn, gaussian sigma 0.45 km": (G12, lambda d, r: torch.exp(-d ** 2 / (2 * 0.45 ** 2))),
    "12 nn, gaussian sigma 0.5 km": (G12, lambda d, r: torch.exp(-d ** 2 / (2 * 0.5 ** 2))),
    f"12 nn, Wendland R={rmin:.2f} km": (G12, wend(rmin)),
    "12 nn, Wendland R=1.3 km": (G12, wend(1.3)),
}
di = xr.open_zarr("data/experiment/data/datastore.interior.l7_domain23.zarr")
R = GridRaster(np.rad2deg(np.c_[di.clon.values, di.clat.values]), N).cuda()
valid = R.valid > 0.5; ny, nx = R.shape; dx = R.dx_km; nw = int(round(40 / dx))
inside = -F.max_pool2d(-valid.float()[None, None], 3, 1, 1)[0, 0] > 0.5
wins = [(j, i) for j in range(0, ny - nw + 1, nw // 2) for i in range(0, nx - nw + 1, nw // 2) if inside[j:j + nw, i:i + nw].all()]
h2 = torch.hann_window(nw, periodic=False, device="cuda"); h2 = h2[:, None] * h2[None]
kf = torch.fft.fftfreq(nw, d=dx, device="cuda"); kr = torch.sqrt(kf[:, None] ** 2 + kf[None] ** 2)
wl = torch.where(kr > 0, 1 / kr.clamp(min=1e-9), torch.inf)
edges = [0.7, 0.9, 1.1, 1.25, 2, 4, 10]
def spec(f):
    out = []
    for k in range(f.shape[0]):
        r = R.to_raster(f[k][None, :, None].float())[0, 0]
        w = torch.stack([r[j:j + nw, i:i + nw] for j, i in wins]); w = (w - w.mean((-1, -2), keepdim=True)) * h2
        p = torch.fft.fft2(w).abs() ** 2
        out.append([p[:, (wl >= a) & (wl < b)].mean().item() for a, b in zip(edges[:-1], edges[1:])])
    return np.mean(out, 0)
st = spec(tr); ref = None
print(f"{'path':34s}" + "".join(f"{a:g}-{b:g}".rjust(10) for a, b in zip(edges[:-1], edges[1:])) + "   imprint(0.9-1.1/4-10)  2-4km/truth")
print(f"{'truth tendency':34s}" + "".join(f"{v:10.3g}" for v in st) + f"   {st[1] / st[5]:.1e}")
for name, (g, fn) in cases.items():
    s = spec(decode(g, fn))
    print(f"{name:34s}" + "".join(f"{v:10.3g}" for v in s) + f"   {s[1] / s[5]:.1e}              {s[4] / st[4]:.2f}")
