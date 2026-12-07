"""
Train one neural-lam model on several level-7 domains at once.

The domains are `l7-train-domains` of params.yaml (each with its config
data/experiment/config/config.l7_<domain>.yaml and its graph
icon_tree123ext_l7_<domain>_hierarchical from the DVC stages create_l7_*), the
hyperparameters are `baseline-defaults`. Further arguments are passed on to
neural_lam.train_model after these and override them (argparse keeps the last
occurrence), e.g.

  uv run python src/train_l7.py --epochs 10 --logger_run_name l7-multi
  uv run python src/train_l7.py --load saved_models/l7d23-icon-ext/last.ckpt
  uv run python src/train_l7.py --dry-run   # print the command only

All domains must share the standardization statistics (params.yaml
l7-datastores.stats-domain); neural_lam.train_model checks this.
"""
import shlex
import sys
from pathlib import Path

import yaml


def render(params):
    """Arguments from a params dict, as DVC's dict unpacking renders them."""
    argv = []
    for key, value in params.items():
        if isinstance(value, bool):
            if value:
                argv.append(f"--{key}")
        elif isinstance(value, list):
            argv += [f"--{key}", *map(str, value)]
        elif isinstance(value, str):
            argv += [f"--{key}", *shlex.split(value)]
        else:
            argv += [f"--{key}", str(value)]
    return argv


def main():
    params = yaml.safe_load(open("params.yaml"))
    # untracked settings (the logger) are `vars` of dvc.yaml
    dvc_vars = {k: v for d in yaml.safe_load(open("dvc.yaml"))["vars"] for k, v in d.items()}
    prefix = params["l7-datastores"]["name-prefix"]
    domains = [prefix + d for d in params["l7-train-domains"]]
    missing = set(params["l7-train-domains"]) - set(params["l7-datastores"]["domains"])
    if missing:
        raise SystemExit(f"l7-train-domains not in l7-datastores.domains: {sorted(missing)}")
    configs = [f"data/experiment/config/config.{d}.yaml" for d in domains]
    graphs = [f"icon_tree123ext_{d}_hierarchical" for d in domains]
    for path in configs + [f"data/graph/{g}" for g in graphs]:
        if not Path(path).exists():
            raise SystemExit(f"{path} is missing: dvc repro the create_l7_* stages")

    extra = sys.argv[1:]
    dry_run = "--dry-run" in extra
    extra = [a for a in extra if a != "--dry-run"]
    argv = (["--config_paths", *configs, "--graph_names", *graphs, "--graph_dir", "data/graph"]
            + ["--logger", dvc_vars["logger"], "--logger-project", params["logger-project"]]
            + render(params["baseline-defaults"]) + extra)
    print("python -m neural_lam.train_model " + shlex.join(argv), flush=True)
    if dry_run:
        return
    from neural_lam import train_model

    train_model.main(argv)


if __name__ == "__main__":
    main()
