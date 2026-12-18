"""Record the departure displacements of the transport blocks of t0-et next to d."""
def run():
    import sys, torch, numpy as np
    import neural_lam.equivariant as eq
    import neural_lam.models.equi_hi_lam as m
    global rec, cur
    rec, cur = [], {}
    orig_pred = m.EquiHiLAM.predict_step
    def pred(self, prev, pp, forcing, bf, disp=None):
        cur["d"] = (forcing[..., -2:].float() * 5.0).mean(1)  # (B, 2) km
        cur["call"] = 0
        return orig_pred(self, prev, pp, forcing, bf, disp)
    m.EquiHiLAM.predict_step = pred
    orig_fwd = eq.TransportBlock.forward
    def fwd(self, node, ei, evec, disp_km=None):
        D = self.displacement_km(node[1].float()).detach().float()  # (B, N, H, 2)
        d = cur["d"]
        for h in range(D.shape[2]):
            Dh = D[:, :, h]
            mean = Dh.mean(1)
            rec.append(dict(call=cur["call"], head=h, d=d[0].cpu().numpy(), Dmean=mean[0].cpu().numpy(),
                            Drms=Dh.pow(2).sum(-1).mean().sqrt().item(),
                            corr_along=(Dh[0] @ d[0] / d[0].norm()).mean().item()))
        cur["call"] += 1
        return orig_fwd(self, node, ei, evec, disp_km=disp_km)
    eq.TransportBlock.forward = fwd
    from neural_lam import train_model
    import pytorch_lightning as pl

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
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, batch in enumerate(datamodule.test_dataloader()):
                model.common_step(to_dev(batch))
                print("batch", i, flush=True)
                if i >= 14:
                    break
        return []
    pl.Trainer.test = direct_test
    try:
        train_model.main(sys.argv[1:])
    except SystemExit:
        pass
    import pandas as pd
    df = pd.DataFrame(rec)
    df["|d|"] = df.d.apply(np.linalg.norm)
    df["along/|d|"] = df.corr_along / df["|d|"]
    df["across"] = [ (np.cross(dd, D) / np.linalg.norm(dd)) for dd, D in zip(df.d, df.Dmean)]
    blocks = ["L0 lvl1", "L0 lvl2", "L1 lvl1", "L1 lvl2"]
    df["block"] = [blocks[c % 4] for c in df.call]
    print(df.groupby(["block", "head"])[["|d|", "Drms", "along/|d|", "across"]].mean().round(3).to_string())


if __name__ == '__main__':
    run()
