"""
Boundary datastores from an explicit list of band cells.

mllam-data-prep's domain_cropping builds (and computes the training statistics on) the
full ICON grid before cropping to the band around the interior domain, which spills
terabytes through dask (https://github.com/mllam/mllam-data-prep/issues/135). Here the
band cells are computed once from the coordinates alone, with mllam-data-prep's own
crop_with_convex_hull (so the same cells as with domain_cropping), and written into the
boundary config as a cell list, like the interior configs. Statistics are not computed
by the build: they are copied afterwards from a statistics file. With domain_cropping,
mllam-data-prep computes them over the full grid, so they are the same for every domain;
extract_stats saves them from such a boundary datastore.

usage:
  band_config.py make <domain_cropping boundary config> <out config> [--cells-from <zarr>]
      band cells computed from the interior config and margin of the boundary config, or
      taken from the grid_index of an existing (cropped) boundary datastore
  band_config.py extract_stats <boundary zarr> <out .nc>
  band_config.py copy_stats <statistics .nc or reference boundary zarr> <target boundary zarr>
"""
import argparse

import numpy as np
import xarray as xr
import yaml


def interior_cells(interior_config):
    """Cells of an interior datastore config (the cell list of its inputs)."""
    cfg = yaml.safe_load(open(interior_config))
    lists = [inp["coord_ranges"]["cell"] for inp in cfg["inputs"].values()
             if (inp.get("coord_ranges") or {}).get("cell")]
    assert lists and all(c == lists[0] for c in lists), "inputs select different cells"
    return np.asarray(lists[0])


def band_cells(source_zarr, interior, margin_degrees, chunk=20000):
    """
    Cells within `margin_degrees` of the convex hull of the `interior` cells and outside
    it, as selected by mllam-data-prep's domain_cropping (include_interior_points=false).

    Same steps and calls as `distance_to_convex_hull_boundary` in the mllam-data-prep
    fork (including its positional (lon, lat) arguments to `_latlon_to_unit_sphere_xyz`),
    but the distances are computed with the threaded CPU dask scheduler instead of a
    LocalCUDACluster, which hangs when the GPU is occupied.
    """
    import dask.array as da
    from mllam_data_prep.ops import cropping as cr

    src = xr.open_zarr(source_zarr)
    ds = xr.Dataset(coords={"clat": ("grid_index", src.clat.values),
                            "clon": ("grid_index", src.clon.values)})
    ds = ds.assign_coords(grid_index=np.arange(ds.sizes["grid_index"]))
    ds_ref = ds.isel(grid_index=np.asarray(interior)).rename(grid_index="grid_index_ref")

    da_ch_mask, ds_chull = cr.create_convex_hull_mask(ds=ds, ds_reference=ds_ref)
    exterior = np.setdiff1d(ds.grid_index.values, da_ch_mask.grid_index.values)
    ds_ext = ds.sel(grid_index=exterior)
    xyz = cr._latlon_to_unit_sphere_xyz(*cr._get_latlon_coords(ds_ext))
    xyz_chull = cr._latlon_to_unit_sphere_xyz(*cr._get_latlon_coords(ds_chull))
    arcs = np.stack(list(zip(xyz_chull[:-1].values, xyz_chull[1:].values))
                    + [(xyz_chull[-1].values, xyz_chull[0].values)])
    pts = da.from_array(np.asarray(xyz.values), chunks=(chunk, 3))
    dist = cr.shortest_distance_to_arc(pts, arcs[:, 0], arcs[:, 1]).min(axis=1)
    dist = dist.compute(scheduler="threads")
    return np.sort(exterior[dist < margin_degrees * np.pi / 180.0])


def make_config(boundary_config, out_config, cells_from=None):
    cfg = yaml.safe_load(open(boundary_config))
    crop = cfg["output"].pop("domain_cropping")
    if cells_from is not None:
        cells = np.sort(xr.open_zarr(cells_from).grid_index.values)
    else:
        assert crop.get("include_interior_points") is False, "only include_interior_points: false"
        source = {inp["path"] for inp in cfg["inputs"].values() if "cell" in inp["dims"]}
        source = [p for p in source if "lsm" not in p][0]
        cells = band_cells(source, interior_cells(crop["interior_dataset_config_path"]),
                           crop["margin_width_degrees"])
    cells = [int(c) for c in cells]
    for name, inp in cfg["inputs"].items():
        assert "cell" in inp["dims"], name
        inp.setdefault("coord_ranges", {})["cell"] = cells
    for split in cfg["output"]["splitting"]["splits"].values():
        split.pop("compute_statistics", None)
    yaml.safe_dump(cfg, open(out_config, "w"), sort_keys=False)
    print(f"{out_config}: {len(cells)} band cells, no cropping, no statistics")
    return cells


def _open(path):
    return xr.open_zarr(path) if path.rstrip("/").endswith(".zarr") else xr.open_dataset(path)


def extract_stats(boundary_zarr, out_nc):
    ds = xr.open_zarr(boundary_zarr)
    stats = [v for v in ds.data_vars if "__train__" in v]
    keep = ("forcing_feature", "static_feature")
    xr.Dataset({v: ds[v].load() for v in stats}).drop_vars(
        [c for c in ds.coords if c not in keep], errors="ignore").to_netcdf(out_nc)
    print(f"{out_nc}: {stats}")


def copy_stats(reference, target):
    r, t = _open(reference), xr.open_zarr(target)
    stats = [v for v in r.data_vars if "__train__" in v]
    for kind in ["forcing", "static"]:
        assert list(r[f"{kind}_feature"].values) == list(t[f"{kind}_feature"].values), kind
    t.close()
    keep = ("forcing_feature", "static_feature")
    xr.Dataset({v: r[v].load() for v in stats}).drop_vars(
        [c for c in r.coords if c not in keep], errors="ignore").to_zarr(target, mode="a")
    print(f"copied {stats} from {reference}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("boundary_config")
    p.add_argument("out_config")
    p.add_argument("--cells-from", default=None)
    p = sub.add_parser("extract_stats")
    p.add_argument("boundary_zarr")
    p.add_argument("out_nc")
    p = sub.add_parser("copy_stats")
    p.add_argument("reference")
    p.add_argument("target")
    a = parser.parse_args()
    if a.cmd == "make":
        make_config(a.boundary_config, a.out_config, a.cells_from)
    elif a.cmd == "extract_stats":
        extract_stats(a.boundary_zarr, a.out_nc)
    else:
        copy_stats(a.reference, a.target)
