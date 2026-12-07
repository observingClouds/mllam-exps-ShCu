"""Report NaNs per variable/feature and non-finite statistics of a datastore zarr; prints one NANCHECK line (OK|FAILED)."""
import sys, xarray as xr, numpy as np
ds = xr.open_zarr(sys.argv[1])
bad = {}
for v in ["state", "forcing", "static"]:
    if v in ds:
        fdim = f"{v}_feature"
        other = [d for d in ds[v].dims if d != fdim]
        n = ds[v].isnull().sum(other).compute()
        bad.update({f"{v}:{f}": int(c) for f, c in zip(ds[fdim].values, n.values) if c})
stats_ok = all(np.isfinite(ds[v].values).all() for v in ds.data_vars if "__train__" in v)
print(f"NANCHECK {sys.argv[1]}: {'OK' if not bad and stats_ok else 'FAILED'} nan={bad} stats_finite={stats_ok}")
