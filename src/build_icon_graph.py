"""
Build a hierarchical neural-lam graph whose mesh is the ICON grid itself,
coarsened along its bisection hierarchy (src/icon_domains.py:TriangleTree),
instead of a refined global icosahedron (neural_lam.build_triangular_graph).

The output has the same files and layout as neural_lam.build_triangular_graph
(--hierarchical), so neural-lam loads it unchanged:

- mesh levels are the tree levels given by --tree-levels (finest first, index 0
  in the saved lists); mesh nodes are ICON vertices, in canonical lattice order
  (row-major position in the domain parallelogram, see canonical_order), so the
  graph of one domain has the same structure and node order as that of any
  other domain of the same shape;
- m2m: every edge of the level's triangles, in both directions;
- up/down: a vertex shared with the next coarser level connects to that vertex,
  an edge midpoint to the two ends of the coarse edge it bisects;
- g2m: radius query as in neural-lam (g2m_radius / g2m_radius_boundary times the
  longest edge of the finest level), interior and boundary grid points;
- m2g: each interior cell receives the three corners of the finest-level
  triangle it lies in (its ancestor in the tree, so no point-in-triangle search),
  or with --m2g_knn K its K nearest finest-level mesh nodes.

Options for longer-range mesh edges (docs/l7d23_next_experiments.md, phase 2):

- --dilate LEVEL:S1,S2,...: on mesh level LEVEL (0 = finest), add same-level edges
  to the nodes S1, S2, ... lattice steps away in each of the 6 lattice directions.
  They are found by walking along the level's own edges (ICON bisection does not give
  straight lattice lines on the sphere, so a geometric target would miss nodes); a walk
  that leaves the mesh adds no edge.
- --flat-multimesh: save a single-level graph (for graph_lam): the nodes of the finest
  level with the same-level edges of all levels, as in GraphCast's multimesh (the
  vertices of a coarser tree level are a subset of those of the finer ones). Coarse
  edges with an end outside the finest level (rim of the boundary extension) are
  dropped. No up/down edges are saved.

Note that neural-lam scales all edge features by the longest m2m edge, so longer
edges also change the scaling of the g2m and m2g features: train such graphs from
scratch rather than fine-tune a model trained on another graph.

The interior datastore must hold the domain's cells in canonical order
(create_datastores.py --cell-order canonical); this is checked.

usage:
    uv run python src/build_icon_graph.py \
        --config_path data/experiment/config/config.l7_domain23.yaml \
        --domains-file data/domains.level7.py --domain domain23 \
        --tree-levels 1 2 3 --g2m_radius 0.8 --g2m_radius_boundary 0.8 \
        --two_dim_features --graph_name icon_tree123_l7_domain23 --save_dir data/graph
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from create_datastores import load_domains  # noqa: E402
from icon_domains import TriangleTree, canonical_order  # noqa: E402

from neural_lam import utils  # noqa: E402
from neural_lam.config import load_config_and_datastores  # noqa: E402
from neural_lam.graphs import create as gcreate  # noqa: E402
from neural_lam.graphs import graph_utils as gutils  # noqa: E402
from neural_lam.graphs import graphcast_model_utils as gc_mu  # noqa: E402
from neural_lam.graphs.icosahedral_mesh import TriangularMesh  # noqa: E402


def undirected_edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def bidirectional(und):
    """(2, 2*E) edge index with both directions, sorted by (receiver, sender)."""
    ei = np.concatenate([und, und[:, ::-1]]).T
    order = np.lexsort((ei[0], ei[1]))
    return ei[:, order]


def sort_edges(*edge_indices):
    """Union of (2, E) edge indices, without duplicates, sorted by (receiver, sender)."""
    ei = np.unique(np.concatenate(edge_indices, axis=1), axis=1)
    return ei[:, np.lexsort((ei[0], ei[1]))]


def tangent_plane(xyz):
    """Gnomonic (east, north) coordinates around the mean position, as canonical_order."""
    centre = xyz.mean(0)
    centre /= np.linalg.norm(centre)
    east = np.cross([0.0, 0.0, 1.0], centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    return np.stack([xyz @ east, xyz @ north], axis=1) / (xyz @ centre)[:, None]


def dilated_edges(xyz, und, steps, tol_deg=20.0):
    """
    Edges to the nodes `steps` lattice steps away in each of the 6 lattice directions.

    xyz: (n, 3) node positions on the unit sphere; und: (E, 2) undirected edges of the
    level's triangles. Each edge is assigned to the lattice direction (multiple of 60
    deg from the common lattice orientation) that it is closest to; the walk in
    direction k follows those edges. Returns a (2, E') edge index, sender = the node
    `s` steps away, receiver = the starting node, for every direction and s in steps.
    """
    p = tangent_plane(xyz)
    snd = np.concatenate([und[:, 0], und[:, 1]])
    rcv = np.concatenate([und[:, 1], und[:, 0]])
    v = p[rcv] - p[snd]
    ang = np.arctan2(v[:, 1], v[:, 0])
    theta0 = np.angle(np.mean(np.exp(6j * ang))) / 6  # lattice orientation mod 60 deg
    k = np.round((ang - theta0) / (np.pi / 3)).astype(np.int64)
    dev = np.abs(np.angle(np.exp(1j * (ang - theta0 - k * np.pi / 3))))
    k %= 6
    ok = dev < np.deg2rad(tol_deg)
    if not ok.all():
        print(f"  dilate: {(~ok).sum()} of {len(ok)} edges are more than {tol_deg} deg off "
              "the lattice directions and are not walked along")
    n = len(xyz)
    nbr = np.full((n + 1, 6), n, np.int64)  # row n: "outside the mesh", maps to itself
    count = np.zeros((n, 6), np.int64)
    np.add.at(count, (snd[ok], k[ok]), 1)
    assert count.max() <= 1, "two edges of one node in the same lattice direction"
    nbr[snd[ok], k[ok]] = rcv[ok]
    nodes = np.arange(n)
    out = []
    for kk in range(6):
        cur = nodes.copy()
        for step in range(1, max(steps) + 1):
            cur = nbr[cur, kk]
            if step in steps:
                inside = cur < n
                out.append(np.stack([cur[inside], nodes[inside]]))
    return np.concatenate(out, axis=1)


def parse_dilate(specs):
    """['1:2,4,6', '2:2,3'] -> {1: [2, 4, 6], 2: [2, 3]}"""
    out = {}
    for spec in specs or []:
        level, steps = spec.split(":")
        out[int(level)] = sorted({int(s) for s in steps.split(",")})
        assert min(out[int(level)]) >= 2, f"--dilate {spec}: steps must be >= 2 (1 is the mesh itself)"
    return out


def mesh_features(edge_index, lat_lon, datastore, two_dim_features):
    """node features, edge features as gcreate.create_mesh_graph_features"""
    if two_dim_features:
        node_feat = utils.project_lat_lons(lat_lon, datastore)
        edge_feat = gcreate.create_edge_features(
            edge_index, datastore, sender_coords=lat_lon, receiver_coords=lat_lon,
            two_dim_features=True)
    else:
        node_feat, edge_feat = gc_mu.get_graph_spatial_features(
            node_lat=lat_lon[:, 1], node_lon=lat_lon[:, 0],
            senders=edge_index[0], receivers=edge_index[1],
            **gcreate.GC_SPATIAL_FEATURES_KWARGS)
        edge_feat = torch.tensor(edge_feat, dtype=torch.float32)
    return torch.tensor(node_feat, dtype=torch.float32), edge_feat


def main(input_args=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config_path", required=True, help="neural-lam config of the domain")
    ap.add_argument("--domains-file", default="data/domains.level7.py")
    ap.add_argument("--domain", required=True, help="domain name in --domains-file")
    ap.add_argument("--grid-topology", default="data/grid_topo.nc")
    ap.add_argument("--tree-levels", type=int, nargs="+", default=[1, 2, 3],
                    help="TriangleTree levels of the mesh, finest first (4**k cells per triangle)")
    ap.add_argument("--g2m_radius", type=float, default=0.8)
    ap.add_argument("--g2m_radius_boundary", type=float, default=0.8)
    ap.add_argument("--two_dim_features", action="store_true")
    ap.add_argument("--extend-mesh-over-boundary", action="store_true",
                    help="cover the boundary band with mesh triangles too (every tree triangle "
                         "that contains a boundary cell), so that the boundary forcing reaches "
                         "the mesh through g2m; mesh nodes of the domain come first, in "
                         "canonical order, followed by the extension")
    ap.add_argument("--dilate", nargs="+", metavar="LEVEL:S1,S2,...",
                    help="add same-level edges to the nodes S1, S2, ... lattice steps away in "
                         "the 6 lattice directions on mesh level LEVEL (0 = finest), "
                         "e.g. --dilate 1:2,4,6 2:2,3")
    ap.add_argument("--flat-multimesh", action="store_true",
                    help="save a single-level multimesh for graph_lam: finest-level nodes with "
                         "the same-level edges of all levels")
    ap.add_argument("--m2g_knn", type=int, default=0, metavar="K",
                    help="m2g: each interior cell receives its K nearest finest-level mesh nodes "
                         "instead of the 3 corners of its triangle (a wider decoder stencil)")
    ap.add_argument("--graph_name", required=True)
    ap.add_argument("--save_dir", default="data/graph")
    args = ap.parse_args(input_args)
    levels = list(args.tree_levels)
    assert levels == sorted(levels) and len(set(levels)) == len(levels), "tree levels: finest first"
    dilate = parse_dilate(args.dilate)
    assert all(0 <= lv < len(levels) for lv in dilate), f"--dilate levels must be in 0..{len(levels) - 1}"
    if args.flat_multimesh:
        assert len(levels) > 1, "--flat-multimesh needs more than one tree level"

    t0 = time.perf_counter()
    _, datastore, datastore_boundary = load_config_and_datastores(config_path=args.config_path)
    save_dir = os.path.join(args.save_dir, args.graph_name)
    os.makedirs(save_dir, exist_ok=True)

    # --- grid, as in build_triangular_graph ---
    grid_lat_lon = utils.get_stacked_lat_lons(datastore, datastore_boundary).astype(np.float32)
    grid_lat_lon[:, 0] = (grid_lat_lon[:, 0] + 360.0) % 360.0
    num_grid = grid_lat_lon.shape[0]
    num_interior = datastore.num_grid_points
    interior_lat_lon = grid_lat_lon[:num_interior]
    boundary_lat_lon = grid_lat_lon[num_interior:]
    torch.save(torch.tensor(grid_lat_lon), os.path.join(save_dir, "grid_lat_lon.pt"))

    # --- domain, tree and canonical order ---
    dom_def = load_domains(args.domains_file)[args.domain]
    with open(args.domains_file) as f:
        dom_level = int(next(line.split("=")[1] for line in f if line.startswith("level")))
    assert max(levels) < dom_level, f"tree levels must be finer than the domain level {dom_level}"
    grid = xr.open_dataset(args.grid_topology)
    tree = TriangleTree(grid, max_level=dom_level)
    dom = tree.domain_from_slices(dom_def["cells"], dom_level)
    co = canonical_order(tree, dom)
    assert len(co.cells) == num_interior, (len(co.cells), num_interior)

    # interior datastore must list exactly these cells in this order
    clon = (np.rad2deg(grid.clon.values[co.cells]) + 360.0) % 360.0
    clat = np.rad2deg(grid.clat.values[co.cells])
    dlon = np.abs((interior_lat_lon[:, 0] - clon + 180) % 360 - 180).max()
    dlat = np.abs(interior_lat_lon[:, 1] - clat).max()
    assert dlon < 1e-4 and dlat < 1e-4, (
        f"interior grid is not the canonical cell order of {args.domain} "
        f"(max |dlon| {dlon:.2e}, |dlat| {dlat:.2e} deg); "
        "build the datastore with create_datastores.py --cell-order canonical")
    print(f"{args.domain} (level {dom_level}): {num_interior} interior cells in canonical order, "
          f"{len(boundary_lat_lon)} boundary points")

    vrank = np.full(tree.levels[0]["corners"].max() + 1, -1, np.int64)
    vrank[co.vertices] = np.arange(len(co.vertices))
    assert grid.vlon.attrs.get("units", "radian").startswith("radian")
    vlon_deg, vlat_deg = np.rad2deg(grid.vlon.values), np.rad2deg(grid.vlat.values)

    # --- mesh levels, finest first ---
    if args.extend_mesh_over_boundary:
        # ICON cells of the boundary points, in the order neural-lam stacks them
        bcells = datastore_boundary._ds.grid_index.values
        blon = (np.rad2deg(grid.clon.values[bcells]) + 360.0) % 360.0
        assert len(bcells) == len(boundary_lat_lon)
        assert np.abs((boundary_lat_lon[:, 0] - blon + 180) % 360 - 180).max() < 1e-4
        assert np.abs(boundary_lat_lon[:, 1] - np.rad2deg(grid.clat.values[bcells])).max() < 1e-4
        cover_cells = np.concatenate([co.cells, bcells])
    else:
        cover_cells = co.cells

    meshes = []  # dict(ids, faces (local), tris (tree triangles), mesh)
    for k in levels:
        # triangles of tree level k that contain a domain (or boundary) cell
        lv = tree.levels[k]
        order = np.argsort(lv["start"])
        anc = order[np.searchsorted(lv["start"][order], cover_cells, side="right") - 1]
        assert ((cover_cells >= lv["start"][anc]) & (cover_cells < lv["stop"][anc])).all(), \
            f"some cells are not in a complete tree-level-{k} triangle (too close to the LAM edge?)"
        tris = np.unique(anc)
        dom_tris = tree.domain_from_slices(dom.slices, k).triangles
        assert np.isin(dom_tris, tris).all()
        corners = lv["corners"][tris]  # ICON vertex ids
        ids = np.unique(corners)
        # domain vertices first, in canonical lattice order (identical for all
        # domains of the same shape), then the extension over the boundary band
        # by ICON vertex index
        in_dom = vrank[ids] >= 0
        if not args.extend_mesh_over_boundary:
            assert in_dom.all()
        ids = np.concatenate([ids[in_dom][np.argsort(vrank[ids[in_dom]])], ids[~in_dom]])
        local = np.full(vrank.shape, -1, np.int64)
        local[ids] = np.arange(len(ids))
        faces = local[corners]
        ll = np.stack([vlon_deg[ids], vlat_deg[ids]], axis=1)
        xyz = gutils.node_lat_lon_to_cart(ll)
        meshes.append(dict(level=k, ids=ids, faces=faces, tris=tris, local=local,
                           n_domain=int(in_dom.sum()),
                           mesh=TriangularMesh(vertices=xyz, faces=faces)))
        print(f"mesh level {len(meshes) - 1} = tree level {k}: {len(tris)} triangles "
              f"({len(dom_tris)} in the domain), {len(ids)} nodes ({in_dom.sum()} in the domain)")

    # --- m2m per level (+ dilated edges), optionally merged into one multimesh ---
    for li, m in enumerate(meshes):
        m["und"] = undirected_edges(m["faces"])
        m["ei"] = bidirectional(m["und"])
        if li in dilate:
            extra = dilated_edges(m["mesh"].vertices, m["und"], dilate[li])
            n_before = m["ei"].shape[1]
            m["ei"] = sort_edges(m["ei"], extra)
            print(f"mesh level {li}: dilated by {dilate[li]} lattice steps, m2m edges "
                  f"{n_before} -> {m['ei'].shape[1]}")
    if args.flat_multimesh:
        fine = meshes[0]
        merged = [fine["ei"]]
        for li, m in enumerate(meshes[1:], start=1):
            mapped = fine["local"][m["ids"]][m["ei"]]  # coarse local -> finest local index
            keep = (mapped >= 0).all(axis=0)
            assert (fine["ids"][mapped[:, keep]] == m["ids"][m["ei"][:, keep]]).all()
            print(f"multimesh: level {li} adds {keep.sum()} edges "
                  f"({(~keep).sum()} dropped: end outside the finest level)")
            merged.append(mapped[:, keep])
        fine["ei"] = sort_edges(*merged)
        print(f"multimesh: {len(fine['ids'])} nodes, {fine['ei'].shape[1]} m2m edges")
        out_meshes = [fine]
    else:
        out_meshes = meshes

    m2m_ei, m2m_nf, m2m_ef, mesh_ll = [], [], [], []
    for m in out_meshes:
        ei = m["ei"]
        ll = gutils.node_cart_to_lat_lon(m["mesh"].vertices)
        nf, ef = mesh_features(ei, ll, datastore, args.two_dim_features)
        m2m_ei.append(torch.tensor(ei, dtype=torch.long))
        m2m_nf.append(nf)
        m2m_ef.append(ef)
        mesh_ll.append(torch.tensor(ll, dtype=torch.float32))
    for name, obj in [("m2m_edge_index", m2m_ei), ("m2m_node_features", m2m_nf),
                      ("m2m_features", m2m_ef), ("mesh_lat_lon", mesh_ll)]:
        torch.save(obj, os.path.join(save_dir, f"{name}.pt"))

    # --- up/down between consecutive levels (topological) ---
    up_ei, down_ei, up_f, down_f = [], [], [], []
    for fine, coarse in zip(out_meshes[:-1], out_meshes[1:]):
        nf_ = len(fine["ids"])
        in_coarse = coarse["local"][fine["ids"]]  # coarse index or -1
        # midpoint (ICON vertex id) of every edge of the coarse triangles, from the
        # tree: the children at corners a and b share exactly one more vertex
        lvf, lvc = tree.levels[fine["level"]], tree.levels[coarse["level"]]
        forder = np.argsort(lvf["start"])
        fstart = lvf["start"][forder]
        mid_of = {}
        for t in coarse["tris"]:
            lo, hi = np.searchsorted(fstart, [lvc["start"][t], lvc["stop"][t]])
            children = lvf["corners"][forder[lo:hi]]
            assert len(children) == 4
            cv = lvc["corners"][t]
            corner_child = {v: set(children[(children == v).any(1)][0]) for v in cv}
            for i in range(3):
                va, vb = cv[i], cv[(i + 1) % 3]
                m = (corner_child[va] & corner_child[vb]) - {va, vb}
                assert len(m) == 1
                mid_of[m.pop()] = (va, vb)
        src, dst = [], []
        for i, v in enumerate(fine["ids"]):
            if in_coarse[i] >= 0:
                src.append(i)
                dst.append(in_coarse[i])
            else:
                for c in mid_of[v]:  # KeyError: neither coarse vertex nor coarse-edge midpoint
                    src.append(i)
                    dst.append(coarse["local"][c])
        ei = np.array([src, dst], dtype=np.int64)
        assert (ei[1] >= 0).all()
        ei = ei[:, np.lexsort((ei[1], ei[0]))]
        deg = np.bincount(ei[0], minlength=nf_)
        assert ((deg == 1) == (in_coarse >= 0)).all() and set(np.unique(deg)) <= {1, 2}
        n_coarse_no_up = len(coarse["ids"]) - len(np.unique(ei[1]))
        if n_coarse_no_up:
            print(f"  {n_coarse_no_up} nodes of tree level {coarse['level']} receive no up edge "
                  "(outer rim of the extension)")
        dn = ei[::-1].copy()
        up_ei.append(torch.tensor(ei, dtype=torch.long))
        down_ei.append(torch.tensor(dn, dtype=torch.long))
        up_f.append(gcreate.create_edge_features(ei, datastore, sender_mesh=fine["mesh"],
                                                 receiver_mesh=coarse["mesh"],
                                                 two_dim_features=args.two_dim_features))
        down_f.append(gcreate.create_edge_features(dn, datastore, sender_mesh=coarse["mesh"],
                                                   receiver_mesh=fine["mesh"],
                                                   two_dim_features=args.two_dim_features))
    if not args.flat_multimesh:
        for name, obj in [("mesh_up_edge_index", up_ei), ("mesh_down_edge_index", down_ei),
                          ("mesh_up_features", up_f), ("mesh_down_features", down_f)]:
            torch.save(obj, os.path.join(save_dir, f"{name}.pt"))

    # --- g2m: radius query, as in build_triangular_graph ---
    finest = meshes[0]
    fx = finest["mesh"].vertices
    max_edge = np.linalg.norm(fx[finest["und"][:, 0]] - fx[finest["und"][:, 1]], axis=1).max()
    print(f"longest finest-level edge: {max_edge:.3e} (~{max_edge * 6378:.2f} km)")
    g2m_int = gcreate.connect_to_mesh_radius(interior_lat_lon, finest["mesh"], args.g2m_radius * max_edge)
    g2m_bnd = gcreate.connect_to_mesh_radius(boundary_lat_lon, finest["mesh"],
                                             args.g2m_radius_boundary * max_edge)
    g2m_bnd[0] += num_interior
    g2m = torch.cat([g2m_int, g2m_bnd], dim=1)
    deg_g = np.bincount(g2m[0].numpy(), minlength=num_grid)
    deg_m = np.bincount(g2m[1].numpy(), minlength=len(finest["ids"]))
    print(f"g2m: {g2m.shape[1]} edges; grid points without edge: interior "
          f"{(deg_g[:num_interior] == 0).sum()}, boundary {(deg_g[num_interior:] == 0).sum()}; "
          f"mesh nodes without edge: {(deg_m == 0).sum()}")
    torch.save(g2m, os.path.join(save_dir, "g2m_edge_index.pt"))
    torch.save(gcreate.create_edge_features(g2m.numpy(), datastore, sender_coords=grid_lat_lon,
                                            receiver_mesh=finest["mesh"],
                                            two_dim_features=args.two_dim_features),
               os.path.join(save_dir, "g2m_features.pt"))

    # --- m2g: corners of the finest-level ancestor triangle ---
    lv = tree.levels[finest["level"]]
    starts, stops = lv["start"][finest["tris"]], lv["stop"][finest["tris"]]
    order = np.argsort(starts)
    pos = np.searchsorted(starts[order], co.cells, side="right") - 1
    face = order[pos]
    assert (co.cells >= starts[face]).all() and (co.cells < stops[face]).all(), "cell outside its triangle"
    corners = finest["faces"][face]  # (num_interior, 3), canonical mesh indices
    corners = np.sort(corners, axis=1)
    if args.m2g_knn:
        # the K nearest finest-level nodes (the 3 corners and the next rings), nearest first
        from scipy.spatial import cKDTree
        k = args.m2g_knn
        _, nn = cKDTree(fx).query(gutils.node_lat_lon_to_cart(interior_lat_lon), k=k)
        has_corners = np.array([np.isin(c, n).all() for c, n in zip(corners, nn)])
        print(f"m2g: {k} nearest mesh nodes; cells whose 3 corners are among them: "
              f"{has_corners.mean():.4f}")
        m2g = np.stack([nn.reshape(-1), np.repeat(np.arange(num_interior), k)])
    else:
        m2g = np.stack([corners.reshape(-1), np.repeat(np.arange(num_interior), 3)])
    print(f"m2g: {m2g.shape[1]} edges ({m2g.shape[1] // num_interior} per interior cell)")
    torch.save(torch.tensor(m2g, dtype=torch.long), os.path.join(save_dir, "m2g_edge_index.pt"))
    torch.save(gcreate.create_edge_features(m2g, datastore, sender_mesh=finest["mesh"],
                                            receiver_coords=interior_lat_lon,
                                            two_dim_features=args.two_dim_features),
               os.path.join(save_dir, "m2g_features.pt"))

    print(f"Created graph {save_dir}: {num_grid} grid nodes, "
          f"{' / '.join(str(len(m['ids'])) for m in meshes)} mesh nodes (finest first), "
          f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
