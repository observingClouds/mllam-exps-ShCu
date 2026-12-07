"""
Turn a domain_cropping boundary config into one that selects the band cells explicitly.

mllam-data-prep's domain_cropping builds (and computes training statistics on) the full
ICON grid before cropping to the band, which spills terabytes through dask. The band cells
are given here as a cell list (like the interior configs), and statistics are not computed:
they are copied afterwards from a reference boundary datastore (see copy_stats).

The band cells of l7_domain50 were taken from the grid_index of a domain_cropping build
(mllam-data-prep crops correctly but computes everything on the full grid first:
https://github.com/mllam/mllam-data-prep/issues/135).

usage:
  band_config.py make <boundary config> <grid_index source zarr> <out config>
  band_config.py copy_stats <reference boundary zarr> <target boundary zarr>
"""
import sys

import numpy as np
import xarray as xr
import yaml

cmd = sys.argv[1]
if cmd == "make":
    cfg_in, gi_zarr, cfg_out = sys.argv[2:5]
    cfg = yaml.safe_load(open(cfg_in))
    cells = [int(c) for c in np.sort(xr.open_zarr(gi_zarr).grid_index.values)]
    for name, inp in cfg["inputs"].items():
        assert "cell" in inp["dims"], name
        inp.setdefault("coord_ranges", {})["cell"] = cells
    del cfg["output"]["domain_cropping"]
    for split in cfg["output"]["splitting"]["splits"].values():
        split.pop("compute_statistics", None)
    yaml.safe_dump(cfg, open(cfg_out, "w"), sort_keys=False)
    print(f"{cfg_out}: {len(cells)} band cells, no cropping, no statistics")
elif cmd == "copy_stats":
    ref, target = sys.argv[2:4]
    r, t = xr.open_zarr(ref), xr.open_zarr(target)
    stats = [v for v in r.data_vars if "__train__" in v]
    for kind in ["forcing", "static"]:
        assert list(r[f"{kind}_feature"].values) == list(t[f"{kind}_feature"].values), kind
    t.close()
    xr.Dataset({v: r[v].load() for v in stats}).drop_vars(
        [c for c in r.coords if c not in ("forcing_feature", "static_feature")], errors="ignore"
    ).to_zarr(target, mode="a")
    print(f"copied {stats} from {ref}")
else:
    raise SystemExit(__doc__)
