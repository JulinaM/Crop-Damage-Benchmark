import os
import pathlib
from pathlib import Path

import hydra
import torch
import torch.optim as optim
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import DataLoader

from crop_damage.Evaluator import Evaluator
from crop_damage.Trainer import Trainer
from crop_damage.datasets.AgDamageShardDataset import AgDamageShardDataset
from crop_damage.logger import init_logger
from crop_damage.models.change_fusion import build_change_fusion
from crop_damage.models.decoders import build_decoder
from crop_damage.models.encoders import build_encoder
from crop_damage.utils.losses import build_criterion
from crop_damage.models.utils import set_seeds

REPO_DIR = pathlib.Path(__file__).parent.parent
WORK_DIR = REPO_DIR / "data/input"
EXPERIMENT_DIR = REPO_DIR / "data/experiments"
CONFIG_DIR = REPO_DIR / "configs/"


def init_wandb_run(cfg: DictConfig, exp_dir: Path, exp_name: str):
    import wandb

    # Hydra multirun can execute multiple jobs in a single local process.
    # Close any previous active run so each sweep member gets its own W&B run.
    if wandb.run is not None:
        wandb.finish()

    wandb_cfg = OmegaConf.to_container(cfg, resolve=True)
    wandb_settings = {
        "project": cfg.wandb.project,
        "dir": str(exp_dir),
        "config": wandb_cfg,
        "name": cfg.wandb.name or exp_name,
        "mode": getattr(cfg.wandb, "mode", "online"),
        "reinit": True,
    }

    run = wandb.init(**wandb_settings)
    wandb.define_metric("train/global_step")
    wandb.define_metric("train/*", step_metric="train/global_step")
    wandb.define_metric("val/epoch")
    wandb.define_metric("val/*",   step_metric="val/epoch")
    wandb.define_metric("best/*",  step_metric="val/epoch")
    return run


# Maps main.py's train/val split naming onto the manifest.parquet `split`
# column values ("train"/"val"/"test") used by AgDamageShardDataset.
_AGDAMAGE_SPLIT_MAP = {"train": "train", "validation": "val"}


def _agdamage_modalities(loader_cfg: DictConfig) -> list[str]:
    if getattr(loader_cfg, "modalities", None):
        return list(loader_cfg.modalities.keys())
    return ["S2L2A", "S1GRD"]


def _agdamage_class_remap(loader_cfg: DictConfig) -> dict | None:
    remap = getattr(loader_cfg, "class_remap", None)
    if not remap:
        return None
    return {int(k): int(v) for k, v in OmegaConf.to_container(remap).items()}


def build_agdamage_dataset(loader_cfg: DictConfig, split: str, mode: str) -> AgDamageShardDataset:
    return AgDamageShardDataset(
        data_root=loader_cfg.data_root,
        hazards=list(loader_cfg.hazards),
        split=split,
        modalities=_agdamage_modalities(loader_cfg),
        label_band=getattr(loader_cfg, "label_band", 1),
        label_nodata=getattr(loader_cfg, "label_nodata", 255),
        ignore_index=getattr(loader_cfg, "ignore_index", 0),
        class_remap=_agdamage_class_remap(loader_cfg),
        patch_size=loader_cfg.patch_size,
        stride=getattr(loader_cfg, "stride", loader_cfg.patch_size),
        num_augmentations=getattr(loader_cfg, "num_augmentations", 0),
        preload=getattr(loader_cfg, "preload", False),
        max_chips=getattr(loader_cfg, "max_chips", None),
        mode=mode,
        alphaearth_root=getattr(loader_cfg, "alphaearth_root", None),
    )


def build_loader(loader_cfg: DictConfig, split: str) -> DataLoader:
    dataset = build_agdamage_dataset(loader_cfg, _AGDAMAGE_SPLIT_MAP.get(split, split), mode="train_val")
    return DataLoader(
        dataset,
        batch_size=loader_cfg.batch_size,
        shuffle=loader_cfg.shuffle,
        num_workers=getattr(loader_cfg, "num_workers", 0),
    )


def build_holdout_loader(loader_cfg: DictConfig | None) -> DataLoader | None:
    if loader_cfg is None:
        return None

    dataset = build_agdamage_dataset(loader_cfg, getattr(loader_cfg, "split", "test"), mode="test")
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=getattr(loader_cfg, "num_workers", 0),
    )


def build_holdout_loaders(cfg: DictConfig) -> dict[str, DataLoader]:
    holdout_loaders = {}

    eval_loaders_cfg = cfg.get("eval_loaders")
    if eval_loaders_cfg:
        for eval_name, loader_cfg in eval_loaders_cfg.items():
            loader = build_holdout_loader(loader_cfg)
            if loader is not None:
                holdout_loaders[eval_name] = loader
        return holdout_loaders


def build_model_components(cfg: DictConfig, device: torch.device, train_loader: DataLoader):
    criterion = build_criterion(
        criterion_cfg=cfg.criterion,
        num_classes=cfg.model.num_classes,
        ignore_index=cfg.model.ignore_index,
        train_loader=train_loader,
        device=device,
    )

    encoder_name = str(getattr(cfg.encoder, "name", "Terramind")).strip().lower()
    if encoder_name == "unet":
        single_input = next(iter(train_loader))[0]
        modality_channels = {name: int(value.shape[1]) for name, value in single_input['before'].items()}
        print('modality_channels: ', modality_channels)
        with open_dict(cfg.encoder):
            cfg.encoder.build_kwargs = dict(getattr(cfg.encoder, "build_kwargs", {}) or {})
            cfg.encoder.build_kwargs["modality_channels"] = modality_channels

    encoder = build_encoder(cfg.encoder)
    change_fusion = build_change_fusion(cfg.change, encoder)
    decoder = build_decoder(cfg.decoder, change_fusion, num_classes=cfg.model.num_classes)
    encoder.to(device)
    change_fusion.to(device)
    decoder.to(device)

    optimized_params = list(change_fusion.parameters()) + list(decoder.parameters())
    if encoder_name == "unet" or bool(getattr(cfg.encoder, "finetune", False)):
        optimizer = optim.Adam(list(encoder.parameters()) + optimized_params, lr=cfg.model.learning_rate)
    else:
        optimizer = optim.Adam(optimized_params, lr=cfg.model.learning_rate)

    return encoder, change_fusion, decoder, criterion, optimizer


@hydra.main(version_base="1.2", config_path=str(CONFIG_DIR), config_name="segmentation/terramind_flood")
def main(cfg: DictConfig):
    set_seeds(cfg.model.seed)

    distributed = bool(getattr(cfg, "distributed", False))

    if distributed:
        torch.distributed.init_process_group(backend="nccl")
    else:
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    hc = HydraConfig.get()
    # exp_dir = Path(os.path.join(hc["sweep"]["dir"], hc["sweep"]["subdir"])) if "sweep" in hc else Path(hc.runtime.output_dir)
    exp_dir = Path(hc.runtime.output_dir)
    exp_name = exp_dir.name
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger_path = exp_dir / "out.log"

    wandb_run = None
    if cfg.use_wandb and rank == 0:
        wandb_run = init_wandb_run(cfg, exp_dir, exp_name)
    logger = init_logger(logger_path, rank=rank)
    logger.info("Experiment name: %s", exp_name)
    logger.info("Device name: %s", device)
    logger.info("The experiment is stored in %s", exp_dir)

    train_loader = build_loader(cfg.train_loader, "train")
    val_loader   = build_loader(cfg.validation_loader, "validation")
    holdout_loaders = build_holdout_loaders(cfg)
    encoder, change_fusion, decoder, criterion, optimizer = build_model_components(cfg, device, train_loader)

    encoder_total = sum(p.numel() for p in encoder.parameters())
    encoder_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    change_total = sum(p.numel() for p in change_fusion.parameters())
    change_trainable = sum(p.numel() for p in change_fusion.parameters() if p.requires_grad)
    decoder_total = sum(p.numel() for p in decoder.parameters())
    decoder_trainable= sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    
    logger.info("Built {}.".format(encoder.__class__.__module__))
    logger.info("Encoder params: total=%d | trainable=%d", encoder_total, encoder_trainable)
    logger.info("Built {}.".format(change_fusion.__class__.__module__))
    logger.info("Change fusion params: total=%d | trainable=%d", change_total, change_trainable)
    logger.info("Built {}.".format(decoder.__class__.__module__))
    logger.info("Decoder params: total=%d | trainable=%d", decoder_total, decoder_trainable)

    trainer = Trainer(
        cfg=cfg,
        exp_dir=exp_dir,
        ckpt_dir=ckpt_dir,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        encoder=encoder,
        change_fusion=change_fusion,
        decoder=decoder,
        criterion=criterion,
        optimizer=optimizer,
        logger=logger,
        use_wandb=cfg.use_wandb,
    )
    best_val_iou = trainer.train()
    if holdout_loaders:
        for eval_name, holdout_loader in holdout_loaders.items():
            evaluator = Evaluator(
                cfg=cfg,
                exp_dir=exp_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                dataloader=holdout_loader,
                logger=logger,
                use_wandb=cfg.use_wandb,
                eval_name=eval_name,
            )
            evaluator.evaluate(checkpoint_prefix="best")
    else:
        logger.info("Holdout evaluator skipped: no holdout dataloaders were configured.")

    if distributed:
        torch.distributed.destroy_process_group()

    if wandb_run is not None:
        wandb_run.finish()

    return best_val_iou


if __name__ == "__main__":
    main()
