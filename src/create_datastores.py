"""
Create mllam-data-prep datastores for each subdomain
"""
import argparse
import matplotlib.pylab as plt
import numpy as np
import os
import tqdm
import xarray as xr
import yaml

import importlib.util
import sys

sys.path.append("./src")
import band_config  # noqa: E402


def load_domains(path):
    """`domains` dict of a domains file (data/domains.py, data/domains.level7.py, ...)"""
    spec = importlib.util.spec_from_file_location("domains_file", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.domains


## Defining local projection
def set_projection(lats, lons):
    lat_0 = np.mean(lats)
    lon_0 = np.mean(lons)
    projection = {
        'class_name': 'LambertConformal',
        'kwargs': {
            'central_longitude': float(lon_0),
            'central_latitude': float(lat_0),
            'standard_parallels': [float(lat_0), float(lat_0)],
            'globe': {
                'semimajor_axis': 6367470.0,
                'semiminor_axis': 6367470.0,
            },
        }
    }
    return projection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create datastores for each domain")
    parser.add_argument('--domains', nargs='*', default=[], help='Domain names to process')
    parser.add_argument('--boundary-input-variables', nargs='+', default=None)
    parser.add_argument('--interior-input-variables', nargs='+', default=None)
    parser.add_argument(
        '--cell-order', choices=['index', 'canonical'], default='index',
        help="order of the interior cells in the datastores: 'index' (ICON cell index, "
             "as listed in data/domains.py) or 'canonical' (row-major lattice position in "
             "the parallelogram, see src/icon_domains.py:canonical_order; the same for all "
             "domains of the same shape, so one graph fits all of them)")
    parser.add_argument('--domains-file', default='data/domains.py',
                        help="python file defining `domains` (e.g. data/domains.level7.py from "
                             "the DVC stage find_domains)")
    parser.add_argument('--name-prefix', default='',
                        help="prefix of the output names, e.g. 'l7_' -> datastore.interior.l7_domain23.yaml "
                             "(the domain names of different domain files overlap)")
    parser.add_argument('--grid-topology', default='data/grid_topo.nc',
                        help="ICON grid topology, needed for --cell-order canonical")
    parser.add_argument(
        '--boundary-cells', choices=['cropping', 'explicit'], default='cropping',
        help="boundary configs with mllam-data-prep's domain_cropping (computes everything on "
             "the full grid before cropping, mllam/mllam-data-prep#135) or with an explicit list "
             "of the same band cells and without statistics (src/band_config.py; copy the "
             "statistics into the built datastore with `band_config.py copy_stats`)")
    parser.add_argument(
        '--stats-domain', default=None,
        help="domain (with prefix) whose interior statistics all domains are standardized with "
             "(neural-lam datastore.overload_stats_path); needed to train on several domains")
    args = parser.parse_args()
    all_domains = load_domains(args.domains_file)
    domains = {args.name_prefix + k: all_domains[k] for k in args.domains}

    ds = xr.open_zarr("/home/has/data/sources/icon/ICON312_v1.0.0.zarr", consolidated=True)

    if args.cell_order == 'canonical':
        sys.path.append("./src")
        from icon_domains import TriangleTree, canonical_order
        tree = TriangleTree(xr.open_dataset(args.grid_topology), max_level=0)

    boundary_input_variables = args.boundary_input_variables
    interior_input_variables = args.interior_input_variables

    ## Load existing datastore
    with open("./data/template/datastore.interior.yaml") as f:
        datastore = yaml.safe_load(f)

    with open("./data/template/datastore.boundary.yaml") as f:
        datastore_boundary = yaml.safe_load(f)

    with open("./data/template/config.yaml") as f:
        config = yaml.safe_load(f)

    # %%
    ## Create new datastores for each domain
    for domain_name, domain in tqdm.tqdm(domains.items(), desc="Creating datastores for domain"):
        listed_cells = np.hstack([np.arange(s.start, s.stop) for s in domain["cells"]]).tolist()
        # projection from the cells as listed in data/domains.py, so it does not
        # depend on --cell-order (another summation order changes the last digit,
        # and with it the boundary datastore configs)
        lats = np.rad2deg(ds.isel(cell=listed_cells)['clat'])
        lons = np.rad2deg(ds.isel(cell=listed_cells)['clon'])
        projection = set_projection(lats, lons)
        if args.cell_order == 'canonical':
            cells = canonical_order(tree, np.array(listed_cells)).cells.tolist()
        else:
            cells = listed_cells
        print(f"Number of cells: {len(cells)}")
        datastore_domain = datastore.copy()
        datastore_domain['inputs']['icon_merged']['coord_ranges']['cell'] = None
        datastore_domain['inputs']['icon_merged']['variables'] = interior_input_variables
        datastore_domain['inputs']['forcing_features']['coord_ranges']['cell'] = cells
        datastore_domain['inputs']['static_features']['coord_ranges']['cell'] = None
        datastore_domain['extra'] = {'projection': projection}
        string = yaml.dump(datastore_domain)
        string = string.replace("cell: null", "cell: *id001")
        string = string.replace("cell:\n      -", "cell: &id001\n      -")
        if not os.path.exists("./data/experiment/config/"):
            os.makedirs("./data/experiment/config/")
        with open(f"./data/experiment/config/datastore.interior.{domain_name}.yaml", "w") as f:
            f.write(string)
        
        with open(f"./data/experiment/config/datastore.boundary.{domain_name}.yaml", "w") as f:
            datastore_boundary_domain = datastore_boundary.copy()
            datastore_boundary_domain['inputs']['icon_merged']['variables'] = boundary_input_variables
            datastore_boundary_domain['extra'] = {'projection': projection}
            datastore_boundary_domain["output"]["domain_cropping"]['interior_dataset_config_path'] = f"/home/has/repos/mllam-exps-ShCu/data/experiment/config/datastore.interior.{domain_name}.yaml"
            yaml.dump(datastore_boundary_domain, f)
        if args.boundary_cells == 'explicit':
            fp_boundary = f"./data/experiment/config/datastore.boundary.{domain_name}.yaml"
            band_config.make_config(fp_boundary, fp_boundary)
        
        with open(f"./data/experiment/config/config.{domain_name}.yaml", "w") as f:
            config_domain = config.copy()
            config_domain['datastore']['config_path'] = f"/home/has/repos/mllam-exps-ShCu/data/experiment/config/datastore.interior.{domain_name}.yaml"
            config_domain['datastore_boundary']['config_path'] = f"/home/has/repos/mllam-exps-ShCu/data/experiment/config/datastore.boundary.{domain_name}.yaml"
            if args.stats_domain is not None:
                config_domain['datastore']['overload_stats_path'] = f"/home/has/repos/mllam-exps-ShCu/data/experiment/config/datastore.interior.{args.stats_domain}.yaml"
            yaml.dump(config_domain, f)