from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import AudioSealBaseline, WavMarkBaseline
from src.dataset.dataset import build_dataloader
from src.metrics import (
    RunningStats,
    pesq_scores_per_sample,
    si_snr_db_per_sample,
    stoi_scores_per_sample,
)
from src.models.system import build_system, sample_random_bits
from src.utils import load_config, resolve_device, set_seed


N_BITS = 16


def parse_args() -> Path:
    parser = argparse.ArgumentParser(
        description="Evaluate the paper's objective audio-quality metrics."
    )
    parser.add_argument("config", type=Path)
    return parser.parse_args().config


def quality_metrics(
    reference: torch.Tensor,
    degraded: torch.Tensor,
    sample_rate: int,
) -> dict[str, torch.Tensor]:
    length = min(reference.size(-1), degraded.size(-1))
    reference = reference[..., :length].float()
    degraded = degraded[..., :length].float()
    return {
        "si_snr": si_snr_db_per_sample(reference, degraded),
        "pesq": pesq_scores_per_sample(reference, degraded, sample_rate),
        "stoi": stoi_scores_per_sample(reference, degraded, sample_rate),
    }


def main() -> None:
    cfg = load_config(str(parse_args()))
    device = resolve_device()

    checkpoint = torch.load(
        Path(cfg["checkpoint"]),
        map_location=device,
        weights_only=True,
    )
    train_cfg = copy.deepcopy(checkpoint["config"])
    set_seed(int(train_cfg["seed"]))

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
    system.embedder.load_state_dict(checkpoint["embedder"])
    system.extractor.load_state_dict(checkpoint["extractor"])
    system.requires_grad_(False)
    system.eval()

    sample_rate = int(train_cfg["data"]["sample_rate"])
    max_samples = (
        None if cfg["max_samples"] is None else int(cfg["max_samples"])
    )
    baselines = {}
    if cfg["baselines"]["audioseal"]:
        baselines["audioseal"] = AudioSealBaseline(sample_rate, device)
    if cfg["baselines"]["wavmark"]:
        baselines["wavmark"] = WavMarkBaseline(sample_rate, device)

    method_names = [
        "latent",
        "encodec_no_rvq",
        *baselines,
        "latent_vs_encodec_no_rvq",
    ]
    trackers = {
        method: {
            "si_snr": RunningStats(),
            "pesq": RunningStats(),
            "stoi": RunningStats(),
        }
        for method in method_names
    }

    print(f"Device:     {device}")
    print(f"Split:      {split}")
    print(f"Samples:    {max_samples if max_samples is not None else 'all'}")
    print(f"Methods:    {', '.join(method_names)}\n")

    seen = 0
    with torch.inference_mode():
        for batch in loader:
            if max_samples is not None and seen >= max_samples:
                break

            if max_samples is not None:
                batch = batch[: max_samples - seen]
            audio = batch.to(device, non_blocking=True)
            batch_size = audio.size(0)
            outputs = system(audio=audio, message_bits=None, attack_enabled=False)
            reference = outputs["audio_in"]

            method_audio = {
                "latent": outputs["audio_watermarked"],
                "encodec_no_rvq": system.codec.continuous_roundtrip(reference),
            }
            for name, baseline in baselines.items():
                bits = sample_random_bits(batch_size, N_BITS, device)
                method_audio[name] = baseline.embed(reference, bits)

            for method, degraded in method_audio.items():
                metrics = quality_metrics(reference, degraded, sample_rate)
                for metric, values in metrics.items():
                    trackers[method][metric].update(values)

            metrics = quality_metrics(
                method_audio["encodec_no_rvq"],
                method_audio["latent"],
                sample_rate,
            )
            for metric, values in metrics.items():
                trackers["latent_vs_encodec_no_rvq"][metric].update(values)

            seen += batch_size
            print(f"\rEvaluated {seen} clips", end="", flush=True)

    rows = []
    for method in method_names:
        row = {"method": method, "n": seen}
        for metric, tracker in trackers[method].items():
            row[metric] = tracker.mean_std()[0]
        rows.append(row)

    display_names = {
        "latent": "Latent",
        "encodec_no_rvq": "EnCodec (no RVQ)",
        "latent_vs_encodec_no_rvq": "Latent vs EnCodec (no RVQ)",
        "audioseal": "AudioSeal",
        "wavmark": "WavMark",
    }
    print(f"\n\n{'Method':<20} {'SI-SNR':>10} {'PESQ':>10} {'STOI':>10}")
    print("-" * 53)
    for row in rows:
        print(
            f"{display_names[row['method']]:<20} "
            f"{row['si_snr']:>10.2f} "
            f"{row['pesq']:>10.2f} "
            f"{row['stoi']:>10.3f}"
        )

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "audio_quality.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "n", "si_snr", "pesq", "stoi"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
