#!/usr/bin/env python3
"""Train the fixed MLP watermark-presence detector on a frozen watermark model."""

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.attacks.attack import IdentityAttack, RandomAttack
from src.dataset.dataset import build_dataloader
from src.models.detector import WatermarkDetector
from src.models.system import WatermarkPipeline, build_system
from src.utils import load_config, resolve_device, set_seed


def parse_args() -> tuple[Path, dict[str, Any]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    cli = parser.parse_args()
    return cli.config, load_config(str(cli.config))


def build_system_from_checkpoint(
    checkpoint_path: Path,
    attack_config: dict[str, Any],
    device: torch.device,
) -> tuple[WatermarkPipeline, dict[str, Any], dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = copy.deepcopy(checkpoint["config"])
    config["attack"] = copy.deepcopy(attack_config)

    system = build_system(config=config, device=device)
    system.embedder.load_state_dict(checkpoint["embedder"])
    system.extractor.load_state_dict(checkpoint["extractor"])
    system.requires_grad_(False)
    system.eval()
    return system, config, checkpoint


def build_loaders(
    config: dict[str, Any],
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    config = copy.deepcopy(config)
    config["data"]["batch_size"] = batch_size
    config["data"]["num_workers"] = num_workers
    return build_dataloader(config, "train"), build_dataloader(config, "val")


def assert_frozen(system: WatermarkPipeline) -> None:
    trainable = [name for name, parameter in system.named_parameters() if parameter.requires_grad]
    if trainable:
        raise RuntimeError(f"Watermark model must remain frozen: {trainable}")

    with_grad = [name for name, parameter in system.named_parameters() if parameter.grad is not None]
    if with_grad:
        raise RuntimeError(f"Frozen watermark parameters received gradients: {with_grad}")


def sample_bits(batch_size: int, n_bits: int, device: torch.device) -> torch.Tensor:
    return torch.randint(0, 2, (batch_size, n_bits), device=device).float()


def match_length(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    length = min(a.size(-1), b.size(-1))
    return a[..., :length], b[..., :length]


@torch.no_grad()
def apply_attack_pair(
    attack: torch.nn.Module,
    clean: torch.Tensor,
    watermarked: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = clean.size(0)
    attacked = attack(torch.cat([clean, watermarked], dim=0))
    clean_attacked, watermarked_attacked = attacked.split(batch_size, dim=0)
    return match_length(clean_attacked, watermarked_attacked)


@torch.no_grad()
def apply_random_attack_pair(
    attack: RandomAttack,
    clean: torch.Tensor,
    watermarked: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = clean.size(0)
    clean_out = clean
    watermarked_out = watermarked
    weights = torch.tensor(attack.get_weights(), device=clean.device)

    for _ in range(attack.chain_k):
        sampled = torch.multinomial(weights, batch_size, replacement=True)
        next_clean = torch.empty_like(clean_out)
        next_watermarked = torch.empty_like(watermarked_out)

        for index, (_, module) in enumerate(attack.named_attacks):
            mask = sampled == index
            if mask.any():
                clean_part, watermarked_part = apply_attack_pair(
                    module,
                    clean_out[mask],
                    watermarked_out[mask],
                )
                next_clean[mask] = clean_part
                next_watermarked[mask] = watermarked_part

        clean_out = next_clean
        watermarked_out = next_watermarked

    return clean_out, watermarked_out


def append_pair(
    audio_parts: list[torch.Tensor],
    label_parts: list[torch.Tensor],
    conditions: list[str],
    clean: torch.Tensor,
    watermarked: torch.Tensor,
    name: str,
) -> None:
    batch_size = clean.size(0)
    audio_parts.extend([watermarked, clean])
    label_parts.extend([
        torch.ones(batch_size, device=clean.device),
        torch.zeros(batch_size, device=clean.device),
    ])
    conditions.extend([name] * (2 * batch_size))


@torch.no_grad()
def make_train_batch(
    system: WatermarkPipeline,
    audio: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    watermarked = system(
        audio=audio,
        message_bits=bits,
        attack_enabled=False,
    )["audio_watermarked"]
    clean, watermarked = match_length(audio, watermarked)
    clean, watermarked = apply_random_attack_pair(system.attack, clean, watermarked)

    detector_audio = torch.cat([watermarked, clean], dim=0)
    labels = torch.cat([
        torch.ones(audio.size(0), device=audio.device),
        torch.zeros(audio.size(0), device=audio.device),
    ])
    return detector_audio, labels


@torch.no_grad()
def make_validation_batch(
    system: WatermarkPipeline,
    audio: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    watermarked = system(
        audio=audio,
        message_bits=bits,
        attack_enabled=False,
    )["audio_watermarked"]
    clean, watermarked = match_length(audio, watermarked)

    audio_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    conditions: list[str] = []
    append_pair(audio_parts, label_parts, conditions, clean, watermarked, "clean")

    for name, attack in system.attack.named_attacks:
        if isinstance(attack, IdentityAttack):
            continue
        clean_attacked, watermarked_attacked = apply_attack_pair(
            attack,
            clean,
            watermarked,
        )
        append_pair(
            audio_parts,
            label_parts,
            conditions,
            clean_attacked,
            watermarked_attacked,
            name,
        )

    return torch.cat(audio_parts), torch.cat(label_parts), conditions


def binary_auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    labels = labels.bool().cpu()
    scores = scores.double().cpu()
    order = torch.argsort(scores)
    sorted_scores = scores[order]
    ranks = torch.empty_like(scores)

    start = 0
    while start < scores.numel():
        end = start + 1
        while end < scores.numel() and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end

    n_positive = int(labels.sum())
    n_negative = int((~labels).sum())
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)


def metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    threshold: float | None = None,
) -> dict[str, float]:
    logits = logits.float().cpu()
    labels = labels.float().cpu()
    probabilities = torch.sigmoid(logits)

    output = {
        "loss": float(F.binary_cross_entropy_with_logits(logits, labels)),
        "accuracy": float(((probabilities >= 0.5) == labels.bool()).float().mean()),
        "auroc": binary_auc(labels, probabilities),
    }
    if threshold is not None:
        predictions = probabilities > threshold
        positives = labels.bool()
        output["tpr"] = float(predictions[positives].float().mean())
        output["fpr"] = float(predictions[~positives].float().mean())
    return output


def metrics_by_condition(
    logits: torch.Tensor,
    labels: torch.Tensor,
    conditions: list[str],
    threshold: float,
) -> dict[str, dict[str, float]]:
    output = {}
    for condition in sorted(set(conditions)):
        mask = torch.tensor([name == condition for name in conditions])
        output[condition] = metrics(logits[mask], labels[mask], threshold)
    return output


def weighted_threshold(
    labels: torch.Tensor,
    logits: torch.Tensor,
    conditions: list[str],
    attack: RandomAttack,
    target_fpr: float,
) -> tuple[float, float, float]:
    labels = labels.bool().cpu()
    probabilities = torch.sigmoid(logits).double().cpu()
    weights = dict(zip(attack.names, attack.get_weights()))

    masks = {
        name: torch.tensor([condition == name for condition in conditions]) & ~labels
        for name in attack.names
        if name in conditions
    }
    total_weight = sum(weights[name] for name in masks)
    negative_scores = torch.cat([probabilities[mask] for mask in masks.values()])
    candidates = torch.unique(negative_scores).tolist()
    candidates.append(float(torch.nextafter(
        negative_scores.min(),
        torch.tensor(float("-inf"), dtype=negative_scores.dtype),
    )))

    best_threshold = candidates[0]
    best_weighted_fpr = 1.0
    best_tpr = 0.0
    best_key = (float("inf"), True, 0.0)

    for threshold in candidates:
        weighted_fpr = sum(
            weights[name] * float((probabilities[mask] > threshold).double().mean())
            for name, mask in masks.items()
        ) / total_weight
        tpr = float((probabilities[labels] > threshold).double().mean())
        key = (abs(weighted_fpr - target_fpr), weighted_fpr > target_fpr, -tpr)
        if key < best_key:
            best_key = key
            best_threshold = threshold
            best_weighted_fpr = weighted_fpr
            best_tpr = tpr

    return float(best_threshold), best_weighted_fpr, best_tpr


def update_attack_weights(
    attack: RandomAttack,
    per_condition: dict[str, dict[str, float]],
    adaptive: dict[str, Any],
) -> None:
    old_weights = attack.get_weights()
    difficulties = []

    for name, module in attack.named_attacks:
        if isinstance(module, IdentityAttack):
            difficulties.append(0.0)
            continue
        condition = per_condition[name]
        balanced_accuracy = 0.5 * (condition["tpr"] + 1.0 - condition["fpr"])
        difficulties.append(
            (1.0 - balanced_accuracy + float(adaptive["eps"]))
            ** float(adaptive["temperature"])
        )

    total = math.fsum(difficulties)
    target_weights = [difficulty / total for difficulty in difficulties]
    ema = float(adaptive["ema"])
    attack.set_weights([
        ema * old + (1.0 - ema) * target
        for old, target in zip(old_weights, target_weights)
    ])



def train_epoch(
    system: WatermarkPipeline,
    detector: WatermarkDetector,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    detector.train()
    all_logits = []
    all_labels = []

    for audio in loader:
        audio = audio.to(device, non_blocking=True)
        bits = sample_bits(audio.size(0), system.n_bits, device)
        detector_audio, labels = make_train_batch(system, audio, bits)

        optimizer.zero_grad(set_to_none=True)
        logits = detector(detector_audio)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        assert_frozen(system)
        optimizer.step()

        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    return metrics(torch.cat(all_logits), torch.cat(all_labels))


@torch.no_grad()
def validate(
    system: WatermarkPipeline,
    detector: WatermarkDetector,
    loader: DataLoader,
    device: torch.device,
    target_fpr: float,
) -> tuple[dict[str, Any], float]:
    detector.eval()
    all_logits = []
    all_labels = []
    all_conditions: list[str] = []

    for audio in loader:
        audio = audio.to(device, non_blocking=True)
        bits = sample_bits(audio.size(0), system.n_bits, device)
        detector_audio, labels, conditions = make_validation_batch(system, audio, bits)
        all_logits.append(detector(detector_audio).cpu())
        all_labels.append(labels.cpu())
        all_conditions.extend(conditions)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    threshold, weighted_fpr, tpr = weighted_threshold(
        labels,
        logits,
        all_conditions,
        system.attack,
        target_fpr,
    )
    output = metrics(logits, labels, threshold)
    output["threshold"] = threshold
    output["weighted_fpr"] = weighted_fpr
    output["tpr_at_target_fpr"] = tpr
    output["per_condition"] = metrics_by_condition(
        logits,
        labels,
        all_conditions,
        threshold,
    )
    return output, threshold


def save_detector(
    path: Path,
    detector: WatermarkDetector,
    source_checkpoint: Path,
    epoch: int,
    validation: dict[str, Any],
    threshold: float,
) -> None:
    torch.save(
        {
            "detector_head": {
                key: value.detach().cpu()
                for key, value in detector.head.state_dict().items()
            },
            "original_watermark_checkpoint": str(source_checkpoint),
            "validation_threshold": threshold,
            "epoch": epoch,
            "validation_metrics": validation,
        },
        path,
    )


def main() -> None:
    config_path, config = parse_args()
    checkpoint_path = Path(config["checkpoint"])
    output_dir = Path(config["output_dir"])
    device = torch.device(config["device"]) if config["device"] is not None else resolve_device()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    seed = int(checkpoint["config"]["seed"] if config["seed"] is None else config["seed"])
    set_seed(seed)

    system, system_config, _ = build_system_from_checkpoint(
        checkpoint_path,
        config["attack"],
        device,
    )
    detector = WatermarkDetector(system.extractor).to(device)
    assert_frozen(system)

    train_loader, val_loader = build_loaders(
        system_config,
        int(config["train"]["batch_size"]),
        int(config["train"]["num_workers"]),
    )
    optimizer = torch.optim.AdamW(
        detector.head.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(config["train"]["epochs"])
    if epochs <= 0:
        raise ValueError("train.epochs must be positive")

    print(f"checkpoint: {checkpoint_path}")
    print(f"config:     {config_path}")
    print(f"device:     {device}")
    print(f"train:      {len(train_loader.dataset)} clips")
    print(f"validation: {len(val_loader.dataset)} clips")

    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch(system, detector, train_loader, optimizer, device)
        validation, threshold = validate(
            system,
            detector,
            val_loader,
            device,
            float(config["train"]["fpr_target"]),
        )
        update_attack_weights(
            system.attack,
            validation["per_condition"],
            config["attack"]["adaptive"],
        )
        assert_frozen(system)

        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.5f} | "
            f"val loss {validation['loss']:.5f} | "
            f"AUROC {validation['auroc']:.4f} | "
            f"TPR {validation['tpr_at_target_fpr']:.4f} | "
            f"weighted FPR {validation['weighted_fpr']:.4f} | "
            f"threshold {threshold:.6f}"
        )

    detector_path = output_dir / "detector_last.pt"
    save_detector(
        detector_path,
        detector,
        checkpoint_path,
        epochs,
        validation,
        threshold,
    )
    print(f"saved:      {detector_path}")


if __name__ == "__main__":
    main()
