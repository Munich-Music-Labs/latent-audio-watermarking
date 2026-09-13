from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset.dataset import build_dataloader
from src.models.system import EncodecWrapper, build_system, sample_random_bits
from src.utils import load_config, resolve_device, set_seed


DIRECTIONS = ["learned", "time_shuffle", "channel_shuffle", "gaussian"]


def parse_args() -> Path:
    parser = argparse.ArgumentParser(
        description="Reproduce the paper's latent-direction preservation table."
    )
    parser.add_argument("config", type=Path)
    return parser.parse_args().config


def flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), -1).float()


def projection_ratio(
    recovered: torch.Tensor,
    original: torch.Tensor,
) -> torch.Tensor:
    recovered = flatten(recovered)
    original = flatten(original)
    return (recovered * original).sum(dim=1) / original.square().sum(
        dim=1
    ).clamp_min(1e-12)


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(flatten(x), dim=1)


def align_audio(audio: torch.Tensor, length: int) -> torch.Tensor:
    if audio.size(-1) > length:
        return audio[..., :length]
    return F.pad(audio, (0, length - audio.size(-1)))


def make_controls(
    learned: torch.Tensor,
    control_types: list[str],
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    controls = {"learned": learned}
    batch_size, channels, frames = learned.shape
    learned_norm = l2_norm(learned)

    for control_type in control_types:
        if control_type == "gaussian":
            direction = torch.randn(
                learned.shape,
                dtype=learned.dtype,
                device=learned.device,
                generator=generator,
            )
            scale = (learned_norm / l2_norm(direction).clamp_min(1e-12)).view(
                batch_size, 1, 1
            )
            controls[control_type] = direction * scale

        elif control_type == "time_shuffle":
            permutations = torch.stack(
                [
                    torch.randperm(
                        frames,
                        device=learned.device,
                        generator=generator,
                    )
                    for _ in range(batch_size)
                ]
            )
            indices = permutations[:, None, :].expand(-1, channels, -1)
            controls[control_type] = torch.gather(learned, 2, indices)

        elif control_type == "channel_shuffle":
            permutations = torch.stack(
                [
                    torch.randperm(
                        channels,
                        device=learned.device,
                        generator=generator,
                    )
                    for _ in range(batch_size)
                ]
            )
            indices = permutations[:, :, None].expand(-1, -1, frames)
            controls[control_type] = torch.gather(learned, 1, indices)

    return controls


def recover_direction(
    codec: EncodecWrapper,
    latent: torch.Tensor,
    direction: torch.Tensor,
    bandwidth: float | None,
) -> torch.Tensor:
    clean = codec.decode(latent)
    marked = codec.decode(latent + direction)
    length = min(clean.size(-1), marked.size(-1))
    pair = torch.cat([clean[..., :length], marked[..., :length]])

    if bandwidth is not None:
        codec.model.set_target_bandwidth(float(bandwidth))
        pair = align_audio(codec.roundtrip(pair), length)

    encoded = codec.encode(pair)
    batch_size = latent.size(0)
    return encoded[batch_size:] - encoded[:batch_size]


def main() -> None:
    cfg = load_config(str(parse_args()))
    device = resolve_device()

    checkpoint = torch.load(
        Path(cfg["checkpoint"]),
        map_location=device,
        weights_only=True,
    )
    train_cfg = copy.deepcopy(checkpoint["config"])
    seed = int(train_cfg["seed"])
    set_seed(seed)

    train_cfg["data"]["packed_root"] = str(cfg["packed_root"])
    train_cfg["data"]["batch_size"] = int(cfg["batch_size"])
    train_cfg["data"]["num_workers"] = int(cfg["num_workers"])
    split = str(cfg["split"])
    loader = build_dataloader(train_cfg, split)

    system = build_system(
        config=train_cfg,
        device=device,
        attack_config={"type": "identity"},
    )
    codec = system.codec
    embedder = system.embedder
    embedder.load_state_dict(checkpoint["embedder"])
    embedder.requires_grad_(False)
    embedder.eval()

    max_samples = (
        None if cfg["max_samples"] is None else int(cfg["max_samples"])
    )
    control_types = cfg["direction_control"]["types"]
    bandwidths = [float(value) for value in cfg["direction_control"]["bandwidths"]]
    control_generator = torch.Generator(device=device)
    control_generator.manual_seed(seed)

    conditions = ["no_rvq", *[f"encodec_{bandwidth:g}kbps" for bandwidth in bandwidths]]
    values = {
        direction: {condition: [] for condition in conditions}
        for direction in DIRECTIONS
    }

    print(f"Device:      {device}")
    print(f"Split:       {split}")
    sample_count = max_samples if max_samples is not None else "all"
    print(f"Samples:     {sample_count}\n")

    seen = 0
    with torch.inference_mode():
        for batch in loader:
            if max_samples is not None and seen >= max_samples:
                break

            if max_samples is not None:
                batch = batch[: max_samples - seen]
            audio = batch.to(device, non_blocking=True)
            bits = sample_random_bits(
                audio.size(0),
                int(train_cfg["model"]["n_bits"]),
                device,
            )
            latent = codec.encode(audio)
            learned = embedder(
                message_bits=bits,
                latent_length=latent.size(-1),
            )
            controls = make_controls(learned, control_types, control_generator)

            for direction_name, direction in controls.items():
                recovered = recover_direction(codec, latent, direction, None)
                values[direction_name]["no_rvq"].extend(
                    projection_ratio(recovered, direction).cpu().tolist()
                )

                for bandwidth in bandwidths:
                    recovered = recover_direction(
                        codec, latent, direction, bandwidth
                    )
                    condition = f"encodec_{bandwidth:g}kbps"
                    values[direction_name][condition].extend(
                        projection_ratio(recovered, direction).cpu().tolist()
                    )

            seen += audio.size(0)
            print(f"\rEvaluated {seen} clips", end="", flush=True)

    rows = []
    for direction in DIRECTIONS:
        row = {"direction": direction}
        for condition in conditions:
            row[condition] = float(
                torch.tensor(values[direction][condition], dtype=torch.float64).mean()
            )
        rows.append(row)

    print(
        f"\n\n{'Direction':<18} {'No RVQ':>10} "
        f"{'EnCodec 24':>12} {'EnCodec 6':>12}"
    )
    print("-" * 56)
    display_names = {
        "learned": "Learned",
        "time_shuffle": "Time shuffle",
        "channel_shuffle": "Channel shuffle",
        "gaussian": "Gaussian",
    }
    for row in rows:
        print(
            f"{display_names[row['direction']]:<18} "
            f"{row['no_rvq']:>10.3f} "
            f"{row['encodec_24kbps']:>12.3f} "
            f"{row['encodec_6kbps']:>12.3f}"
        )

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "m3_direction_summary.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["direction", *conditions])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
