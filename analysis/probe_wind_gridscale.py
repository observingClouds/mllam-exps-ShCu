"""
Where does the grid-scale (< 1 km) wind variance of equi_hi_lam come from?

Runs a trained equi_hi_lam on a few test forecasts (1 step) and splits the u_10m
tendency of the decoder (m2g) into its parts:
  input    eq_out_vec(v_int): the interior input vectors, passed straight to the output
  update   eq_out_vec(dv): the m2g update of the grid vectors, dv = gate * VectorNorm(node_vec(M_v))
and, inside M_v (the sum of incoming m2g messages), the edge-frame term sum A * e_hat
against the sender term sum gate * send_vec(v_j), each mapped by eq_out_vec(node_vec(.)) for a
like-for-like scale. For each part: the variance below 1 km (raster minus its 1 km low-pass)
over the interior, against the same for the truth's u_10m tendency X_{t+1} - X_t.

usage (from the repo root, with the model's training arguments):
  PYTHONPATH=<neural-lam-equivariant> uv run python analysis/probe_wind_gridscale.py \
      <train args> --eval test --ar_steps_eval 1 --eval_start_stride 200 --num_workers 1 \
      --load saved_models/p2-ew-ar4/last.ckpt
"""


def run():
    import sys

    import numpy as np
    import torch
    import xarray as xr

    import neural_lam.equivariant as eq
    from neural_lam.equivariant import cmul, scatter_sum, _local_index, pair_invariants, sq_norm, cconj

    rec = []
    store = {}

    orig_fwd = eq.EquiInteractionNet.forward

    def fwd(self, send, rec_nodes, edge_rep, edge_index, e_hat):
        if not getattr(self, "_probe", False):
            return orig_fwd(self, send, rec_nodes, edge_rep, edge_index, e_hat)
        s_send, v_send = send
        s_rec, v_rec = rec_nodes
        send_idx, rec_idx = _local_index(edge_index)
        n = self.num_rec if self.num_rec is not None else s_rec.shape[1]
        s_j, v_j = s_send[:, send_idx], v_send[:, send_idx]
        s_i, v_i = s_rec[:, rec_idx], v_rec[:, rec_idx]
        e = e_hat.to(v_j.dtype)[None, :, None, :]
        ec = cconj(e)
        inv = torch.cat((edge_rep, s_j, s_i, cmul(v_j, ec).flatten(-2), cmul(v_i, ec).flatten(-2),
                         pair_invariants(v_i, v_j), sq_norm(v_j), sq_norm(v_i)), dim=-1)
        m_s = self.edge_mlp(inv)
        if getattr(self, "vector_mode", "full") == "interp":
            import torch_geometric as pyg
            g = store["_model"].current_graph
            length = g["m2g_features"][:, 0].float().to(m_s.device)  # (E,), relative
            with torch.autocast(device_type="cuda", enabled=False):
                logit = self.edge_logit(m_s.float())
                w = pyg.utils.softmax(logit.permute(1, 0, 2), rec_idx, num_nodes=n, dim=0).permute(1, 0, 2)
            sv = self.send_vec(v_j)

            def interp(wt):  # wt (B or 1, E, Cv or 1)
                return self.node_vec(scatter_sum(wt[..., None].to(sv.dtype) * sv, rec_idx, n))

            ones = torch.ones_like(length)
            deg = scatter_sum(ones[None, :, None], rec_idx, n)[0, :, 0]
            w_unif = (1 / deg[rec_idx])[None, :, None]
            idw = 1 / length.clamp(min=1e-3) ** 2
            w_idw = (idw / scatter_sum(idw[None, :, None], rec_idx, n)[0, rec_idx, 0])[None, :, None]
            agg_v = scatter_sum(w[..., None].to(sv.dtype) * sv, rec_idx, n)
            agg_s = scatter_sum(m_s, rec_idx, n)
            ds = self.node_mlp(torch.cat((s_rec, agg_s, pair_invariants(v_rec, agg_v), sq_norm(agg_v)), -1))
            dv = self.node_vec(agg_v)
            neff = 1 / scatter_sum(w.float() ** 2, rec_idx, n)  # (B, N, Cv)
            wmax = torch.zeros_like(neff).scatter_reduce(1, rec_idx[None, :, None].expand_as(w), w.float(), "amax")
            store.update(v_in=v_rec, dv=dv, unif=interp(w_unif), idw=interp(w_idw),
                         neff=neff.mean(-1), wmax=wmax.mean(-1), deg=deg[None],
                         w_learn=w.float().mean(-1)[0], w_idw=w_idw[0, :, 0], w_unif=w_unif[0, :, 0],
                         m2g_send=send_idx, m2g_rec=rec_idx)
            return (s_rec + ds, v_rec + dv)
        a = self.edge_vec(m_s)
        a_frame = a[..., : 2 * self.vdim].unflatten(-1, (self.vdim, 2))
        gate = torch.sigmoid(a[..., 2 * self.vdim :])
        frame = scatter_sum(cmul(a_frame, e), rec_idx, n)
        sendt = scatter_sum(gate[..., None] * self.send_vec(v_j), rec_idx, n)
        agg_v = frame + sendt
        agg_s = scatter_sum(m_s, rec_idx, n)
        ds = self.node_mlp(torch.cat((s_rec, agg_s, pair_invariants(v_rec, agg_v), sq_norm(agg_v)), -1))
        pre = self.node_vec(agg_v)
        dv = torch.sigmoid(self.node_gate(ds))[..., None] * self.vnorm(pre)
        store.update(v_in=v_rec, dv=dv, frame=self.node_vec(frame), send=self.node_vec(sendt),
                     rms=torch.sqrt(sq_norm(pre).mean(-1)))
        return (s_rec + ds, v_rec + dv)

    eq.EquiInteractionNet.forward = fwd

    import pytorch_lightning as pl
    from neural_lam import train_model

    def to_dev(x):
        if isinstance(x, torch.Tensor):
            return x.cuda()
        if isinstance(x, (list, tuple)):
            return type(x)(to_dev(v) for v in x)
        if isinstance(x, dict):
            return {k: to_dev(v) for k, v in x.items()}
        return x

    def direct_test(self, model=None, datamodule=None, **kw):
        datamodule.setup("test")
        model = model.cuda().eval()
        model.eq_m2g._probe = True
        store["_model"] = model
        interp_mode = getattr(model.eq_m2g, "vector_mode", "full") == "interp"
        orig_adv = model.advect_state

        def adv(*a, **k):
            b, d = orig_adv(*a, **k)
            store["base"] = b
            return b, d

        model.advect_state = adv
        u_idx = model.vec_state_idx[0, 0].item()
        std_u = model.state_std[u_idx].item()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, batch in enumerate(datamodule.test_dataloader()):
                batch = to_dev(batch)
                model.common_step(batch)
                dt = model.eq_out_vec.re.weight.dtype

                def out(v):  # east component of the first vector pair, m/s per step
                    return (model.eq_out_vec(v.to(dt)).float() * model.vec_diff_scale[:, None])[..., 0, 0]

                init, target = batch["init_states"], batch["target_states"]
                vk = ("v_in", "dv", "unif", "idw") if interp_mode else ("v_in", "dv", "frame", "send")
                parts = {k: out(store[k]) for k in vk}
                parts["total"] = parts["v_in"] + parts["dv"]
                parts["truth"] = (target[:, 0, :, u_idx] - init[:, 1, :, u_idx]).float() * std_u
                xt = init[:, 1, :, u_idx].float() * std_u
                parts["warp"] = store["base"][..., u_idx].float() * std_u - xt
                parts["fc_state"] = xt + parts["warp"] + parts["total"]
                parts["truth_state"] = target[:, 0, :, u_idx].float() * std_u
                if interp_mode:
                    for k in ("neff", "wmax", "deg"):
                        parts[k] = store[k].float()
                    # the truth tendency through the decoder's sampling: g2m mean onto the
                    # level-0 mesh nodes, then back with the m2g weights
                    from neural_lam.equivariant import mesh_displacements
                    g = model.current_graph
                    tr = parts["truth"][..., None]  # (B, N, 1)
                    mesh0 = mesh_displacements(tr, model.num_interior_nodes, g["g2m_edge_index"],
                                               model.graph_sizes.mesh_level_sizes[:1], [])[0]
                    snd, rcv = store["m2g_send"], store["m2g_rec"]
                    for name in ("learn", "idw", "unif"):
                        wt = store["w_" + name]
                        parts["tr_" + name] = scatter_sum((wt[:, None] * mesh0[0, snd])[None], rcv,
                                                          tr.shape[1])[..., 0]
                else:
                    parts["rms"] = store["rms"].float()
                rec.append({k: v[0].cpu().numpy() for k, v in parts.items()})
                print("batch", i, flush=True)
                if i >= 7:
                    break
        return []

    pl.Trainer.test = direct_test
    try:
        train_model.main(sys.argv[1:])
    except SystemExit:
        pass

    import os
    out = os.environ.get("PROBE_OUT", "probe_wind_gridscale.npz")
    np.savez(out, **{k: np.stack([r[k] for r in rec]) for k in rec[0]})
    print("saved", out, flush=True)

    from neural_lam.warp import GridRaster
    import torch.nn.functional as F
    di = xr.open_zarr("data/experiment/data/datastore.interior.l7_domain23.zarr")
    ll = np.rad2deg(np.c_[di.clon.values, di.clat.values])
    R = GridRaster(ll, len(ll)).cuda()
    valid = R.valid > 0.5
    ny, nx = R.shape
    dx = R.dx_km
    nw = int(round(40 / dx))
    inside = -F.max_pool2d(-valid.float()[None, None], 3, 1, 1)[0, 0] > 0.5
    wins = [(j, i) for j in range(0, ny - nw + 1, nw // 2) for i in range(0, nx - nw + 1, nw // 2)
            if inside[j:j + nw, i:i + nw].all()]
    hann = torch.hann_window(nw, periodic=False, device="cuda")
    h2 = hann[:, None] * hann[None]
    kf = torch.fft.fftfreq(nw, d=dx, device="cuda")
    kr = torch.sqrt(kf[:, None] ** 2 + kf[None] ** 2)
    wl = torch.where(kr > 0, 1 / kr.clamp(min=1e-9), torch.inf)
    edges = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0, 4.0, 10.0]

    def spec(f):
        r = R.to_raster(torch.tensor(f, device="cuda", dtype=torch.float32)[None, :, None])[0, 0]
        w = torch.stack([r[j:j + nw, i:i + nw] for j, i in wins])
        w = (w - w.mean((-1, -2), keepdim=True)) * h2
        p = torch.fft.fft2(w).abs() ** 2
        return np.array([p[:, (wl >= a) & (wl < b)].mean().item() for a, b in zip(edges[:-1], edges[1:])])

    keys = [k for k in ["truth_state", "fc_state", "truth", "total", "warp", "v_in", "dv", "frame", "send",
                        "unif", "idw", "tr_learn", "tr_idw", "tr_unif", "rms", "neff", "wmax"] if k in rec[0]]
    S = {k: np.mean([spec(r[k]) for r in rec], 0) for k in keys}
    print("\npower of the u_10m tendency parts per wavelength band (km); in brackets: share of the part's power")
    print("             " + " ".join(f"{a:g}-{b:g}".rjust(16) for a, b in zip(edges[:-1], edges[1:])))
    for k in keys:
        tot = S[k].sum()
        print(f"  {k:11s}" + " ".join(f"{v:9.2e} ({v / tot:4.2f})" for v in S[k]))
    if "neff" in rec[0]:
        for k in ("neff", "wmax", "deg"):
            a = np.concatenate([r[k].ravel() for r in rec])
            print(f"  {k}: mean {a.mean():.3f}  p10 {np.percentile(a, 10):.3f}  p50 {np.median(a):.3f}  p90 {np.percentile(a, 90):.3f}")


if __name__ == "__main__":
    run()
