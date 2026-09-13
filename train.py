import argparse
from pathlib import Path
import torch

from src.models.system import build_system
from src.dataset.dataset import build_dataloader
from src.training.curriculum import CurriculumConfig
from src.training.trainer_curriculum import CurriculumTrainer, CurriculumTrainerConfig, build_scheduler
from src.utils import load_config, resolve_device, set_seed


def count_trainable_params(model: torch.nn.Module) -> int:
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()
    return total


def parse_args() -> Path:
    parser = argparse.ArgumentParser(description="Train watermark model")

    parser.add_argument(
        "config",
        type=str,
        help="Path to config YAML file",
    )

    args = parser.parse_args()

    return Path(args.config)

def main() -> None:
    config_path = parse_args()
    config = load_config(str(config_path))
    config["__config_path__"] = str(config_path)
    print("[config] ----------------------------------------")
    print(f"[config] path: {config_path}")

    seed = config["seed"]
    set_seed(seed)

    device = resolve_device()
    sample_rate = config["data"]["sample_rate"]
    clip_seconds = float(config["data"]["clip_seconds"])
    num_samples = int(round(sample_rate * clip_seconds))

    print("[setup] ----------------------------------------")
    print(f"[setup] experiment: {config['experiment']['name']}")
    print(f"[setup] seed: {seed}")
    print(f"[setup] device: {device}")
    print(f"[setup] sample_rate: {sample_rate}")
    print(f"[setup] clip_seconds: {clip_seconds}")
    print(f"[setup] samples per clip: {num_samples}")

    print("[data] -----------------------------------------")
    print(f"[data] packed root: {config['data']['packed_root']}")

    train_loader = build_dataloader(config, "train")
    val_loader = build_dataloader(config, "val")

    print(f"[data] train samples: {len(train_loader.dataset)}")
    print(f"[data] val samples:   {len(val_loader.dataset)}")
    print(f"[data] batch_size:    {config['data']['batch_size']}")
    print(f"[data] num_workers:   {config['data']['num_workers']}")

    audio_sample = train_loader.dataset[0]  # [1, T]
    print(f"[data] sample shape:   {tuple(audio_sample.shape)}")
    print(f"[data] sample dtype:   {audio_sample.dtype}")
    print(f"[data] sample min/max: {float(audio_sample.min()):.4f} / {float(audio_sample.max()):.4f}")

    system = build_system(config=config, device=device)
    latent_c, _latent_l = system.latent_shape

    print("[codec] ----------------------------------------")
    print(f"[codec] latent channels: {latent_c}")
    print(f"[codec] latent length: {_latent_l}")
    print(f"[codec] expected samples per clip: {num_samples}")

    params = list(system.embedder.parameters()) + list(system.extractor.parameters())

    optimizer = torch.optim.AdamW(
        params,
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    scheduler = build_scheduler(optimizer)

    print("[model] ----------------------------------------")
    print(f"[model] n_bits: {config['model']['n_bits']}")
    embedder_params = count_trainable_params(system.embedder)
    extractor_params = count_trainable_params(system.extractor)
    print(f"[model] trainable parameters, embedder: {embedder_params}")
    print(f"[model] trainable parameters, extractor: {extractor_params}")
    print(f"[model] trainable parameters, total: {embedder_params + extractor_params}")
    print("[optim] ----------------------------------------")
    print(f"[optim] optimizer: AdamW")
    print(f"[optim] lr: {config['train']['lr']}")
    print(f"[optim] weight_decay: {config['train']['weight_decay']}")
    print(f"[optim] epochs: {config['train']['epochs']}")
    print(f"[optim] save_every: {config['train']['save_every']}")

    curriculum_config = CurriculumConfig.from_config(config)
    
    trainer = CurriculumTrainer(
        system=system,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=config,
        trainer_config=CurriculumTrainerConfig(
            epochs=int(config["train"]["epochs"]),
            save_every=int(config["train"]["save_every"]),
            per_attack_val_every=int(config["train"]["per_attack_val_every"]),
        ),
        curriculum_config=curriculum_config,
        scheduler=scheduler,
    )

    print("[train] ----------------------------------------")
    print("[train] starting training")
    trainer.train()
    print("[train] finished training")


if __name__ == "__main__":
    main()
