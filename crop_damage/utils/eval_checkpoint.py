"""
Run the holdout evals (test / ood_holdout) on an already-trained run's best
checkpoint, without retraining. Useful for sweep trials, which train with
eval_loaders disabled.

    python3 -m crop_damage.utils.eval_checkpoint <run_dir> <config with eval_loaders>

eval_cfg_path is required, not optional -- there is no hazard-correct default
(a Burnt or Prithvi run would otherwise silently get evaluated against the
wrong hazard's eval_loaders, and for Prithvi-burnt the wrong patch_size too).

Writes {run_dir}/{eval_name}/metrics.{txt,json}, same as a normal run.
"""
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from crop_damage.Evaluator import Evaluator
from crop_damage.logger import init_logger
from crop_damage.main import build_holdout_loaders


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(
            "Usage: python3 -m crop_damage.utils.eval_checkpoint <run_dir> <config with eval_loaders>\n"
            "eval_cfg_path is required -- pass the segmentation config matching this run's "
            "hazard/model (e.g. segmentation/terramind_burnt.yaml), not a default."
        )
    run_dir = Path(sys.argv[1]).resolve()
    eval_cfg_path = Path(sys.argv[2])

    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    cfg.eval_loaders = OmegaConf.load(eval_cfg_path).eval_loaders
    # main.py fills encoder.build_kwargs.modality_channels at runtime for the
    # U-Net encoder, after .hydra/config.yaml is written; the config saved next
    # to the checkpoint has it.
    best_configs = sorted((run_dir / "checkpoints").glob("best_config_*.yaml"))
    if best_configs:
        cfg.encoder = OmegaConf.load(best_configs[-1]).encoder
    cfg.use_wandb = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = init_logger(run_dir / "eval.log", rank=0)
    logger.info("Evaluating %s with eval_loaders from %s on %s", run_dir, eval_cfg_path, device)

    for eval_name, loader in build_holdout_loaders(cfg).items():
        # The run's own .hydra/config.yaml may have no eval_loaders; keep the
        # one used here so reconstruct_tiff_to_png can rebuild ground truth.
        (run_dir / eval_name).mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg.eval_loaders[eval_name], run_dir / eval_name / "eval_loader.yaml")
        Evaluator(
            cfg=cfg,
            exp_dir=run_dir,
            ckpt_dir=run_dir / "checkpoints",
            device=device,
            dataloader=loader,
            logger=logger,
            use_wandb=False,
            eval_name=eval_name,
        ).evaluate(checkpoint_prefix="best")


if __name__ == "__main__":
    main()
