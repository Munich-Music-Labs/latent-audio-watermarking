#!/usr/bin/env python3
"""Run the ViSQOL quality evaluation reported in the paper."""

from __future__ import annotations

import argparse
import copy
import csv
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import torchaudio
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import AudioSealBaseline, WavMarkBaseline
from src.dataset.dataset import build_dataloader
from src.models.system import EncodecWrapper, build_system, sample_random_bits
from src.utils import load_config, resolve_device, set_seed


VISQOL_SR = 48_000
N_BITS = 16


def parse_args() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    return parser.parse_args().config


def save_wav(path: Path, audio: torch.Tensor, sample_rate: int) -> None:
    audio = audio.detach().cpu().float()
    if sample_rate != VISQOL_SR:
        audio = torchaudio.functional.resample(audio, sample_rate, VISQOL_SR)
    torchaudio.save(
        str(path),
        audio,
        VISQOL_SR,
        encoding="PCM_S",
        bits_per_sample=16,
    )


def make_system(checkpoint: dict, codec: EncodecWrapper, device: torch.device):
    system = build_system(
        config=checkpoint["config"],
        device=device,
        codec=codec,
        attack=torch.nn.Identity(),
    )
    system.embedder.load_state_dict(checkpoint["embedder"])
    system.extractor.load_state_dict(checkpoint["extractor"])
    system.requires_grad_(False)
    system.eval()
    return system


def watermark(system, latent: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    delta = system.embedder(message_bits=bits, latent_length=latent.size(-1))
    return system.codec.decode(latent + delta)


def make_eval_loader(loader: DataLoader) -> DataLoader:
    workers = loader.num_workers
    return DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        persistent_workers=workers > 0,
        drop_last=False,
    )


def write_pairs(
    path: Path,
    reference_dir: Path,
    degraded_dir: Path,
    sample_ids: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reference", "degraded"])
        writer.writerows(
            [
                (reference_dir / f"{sample_id}.wav").resolve(),
                (degraded_dir / f"{sample_id}.wav").resolve(),
            ]
            for sample_id in sample_ids
        )


def run_visqol(
    binary: Path,
    model: Path,
    pairs_csv: Path,
    results_csv: Path,
) -> tuple[float, float, int]:
    results_csv.unlink(missing_ok=True)
    subprocess.run(
        [
            str(binary.resolve()),
            "--similarity_to_quality_model",
            str(model.resolve()),
            "--batch_input_csv",
            str(pairs_csv.resolve()),
            "--results_csv",
            str(results_csv.resolve()),
        ],
        check=True,
    )

    with results_csv.open(newline="", encoding="utf-8") as handle:
        scores = [float(row["moslqo"]) for row in csv.DictReader(handle)]
    return statistics.mean(scores), statistics.pstdev(scores), len(scores)


def main() -> None:
    cfg = load_config(str(parse_args()))
    device = resolve_device()
    set_seed(int(cfg["seed"]))

    binary = Path(cfg["visqol_binary"])
    visqol_model = Path(cfg["visqol_model"])
    checkpoints = {
        name: torch.load(Path(path), map_location=device, weights_only=True)
        for name, path in cfg["models"].items()
    }

    data_cfg = copy.deepcopy(next(iter(checkpoints.values()))["config"])
    data_cfg["data"]["packed_root"] = str(cfg["packed_root"])
    data_cfg["data"]["batch_size"] = int(cfg["batch_size"])
    data_cfg["data"]["num_workers"] = int(cfg["num_workers"])
    split = str(cfg["split"])
    loader = make_eval_loader(build_dataloader(data_cfg, split))

    sample_rate = int(data_cfg["data"]["sample_rate"])
    codec = EncodecWrapper(sample_rate=sample_rate, device=device)
    systems = {
        name: make_system(checkpoint, codec, device)
        for name, checkpoint in checkpoints.items()
    }
    n_bits = {
        name: int(checkpoint["config"]["model"]["n_bits"])
        for name, checkpoint in checkpoints.items()
    }

    baselines = {}
    if cfg["baselines"]["audioseal"]:
        baselines["audioseal"] = AudioSealBaseline(sample_rate, device)
    if cfg["baselines"]["wavmark"]:
        baselines["wavmark"] = WavMarkBaseline(sample_rate, device)

    output_dir = Path(cfg["output_dir"]) / "visqol"
    audio_dir = output_dir / "audio"
    pairs_dir = output_dir / "pairs"
    results_dir = output_dir / "results"
    for path in (audio_dir, pairs_dir, results_dir):
        path.mkdir(parents=True, exist_ok=True)

    methods = ["original", "encodec_no_rvq", *systems, *baselines]
    for method in methods:
        (audio_dir / method).mkdir(parents=True, exist_ok=True)

    max_samples = (
        None if cfg["max_samples"] is None else int(cfg["max_samples"])
    )
    payload_bits = max(max(n_bits.values()), N_BITS)
    sample_ids = []
    seen = 0

    print(f"Device:  {device}")
    print(f"Split:   {split}")
    print(f"Samples: {max_samples if max_samples is not None else 'all'}")

    with torch.inference_mode():
        for batch in loader:
            if max_samples is not None and seen >= max_samples:
                break

            if max_samples is not None:
                batch = batch[: max_samples - seen]
            audio = batch.to(device, non_blocking=True)
            bits = sample_random_bits(audio.size(0), payload_bits, device)
            latent = codec.encode(audio)
            outputs = {
                "original": audio,
                "encodec_no_rvq": codec.decode(latent),
            }

            for name, system in systems.items():
                outputs[name] = watermark(system, latent, bits[:, : n_bits[name]])
            for name, baseline in baselines.items():
                outputs[name] = baseline.embed(audio, bits[:, :N_BITS])

            for i in range(audio.size(0)):
                sample_id = f"sample_{seen + i:06d}"
                sample_ids.append(sample_id)
                for method, method_audio in outputs.items():
                    save_wav(
                        audio_dir / method / f"{sample_id}.wav",
                        method_audio[i],
                        sample_rate,
                    )

            seen += audio.size(0)
            print(f"\rExported {seen} clips", end="", flush=True)

    print()
    comparisons = [
        ("original", method) for method in methods if method != "original"
    ]
    comparisons.extend(("encodec_no_rvq", name) for name in systems)

    summary = []
    for reference, degraded in comparisons:
        stem = f"{reference}_vs_{degraded}"
        pairs_csv = pairs_dir / f"{stem}.csv"
        results_csv = results_dir / f"{stem}.csv"
        write_pairs(
            pairs_csv,
            audio_dir / reference,
            audio_dir / degraded,
            sample_ids,
        )

        print(f"ViSQOL: {reference} -> {degraded}")
        mean, std, n = run_visqol(
            binary, visqol_model, pairs_csv, results_csv
        )
        summary.append(
            {
                "reference": reference,
                "degraded": degraded,
                "visqol": mean,
                "std": std,
                "n": n,
            }
        )

    summary_path = output_dir / "visqol_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["reference", "degraded", "visqol", "std", "n"],
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nViSQOL summary")
    for row in summary:
        print(
            f"{row['reference']:<18} -> {row['degraded']:<18} "
            f"{row['visqol']:.3f}"
        )
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
