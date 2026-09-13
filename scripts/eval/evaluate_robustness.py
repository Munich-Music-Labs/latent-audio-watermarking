from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.attacks.attack import attack_builder
from src.baselines import AudioSealBaseline, DetectionDecodeResult, WavMarkBaseline
from src.dataset.dataset import build_dataloader
from src.models.detector import WatermarkDetector
from src.models.system import build_system, sample_random_bits
from src.utils import load_config, resolve_device, set_seed


N_BITS = 16
NATIVE_ATTACKS = {"ticodec_roundtrip"}


@dataclass
class Metrics:
    n_positive: int = 0
    n_negative: int = 0
    true_positive: int = 0
    false_positive: int = 0
    full_message_correct: int = 0

    def update_positive(
        self,
        result: DetectionDecodeResult,
        target_bits: torch.Tensor,
    ) -> None:
        detected = result.detected.bool()
        self.n_positive += detected.numel()
        self.true_positive += int(detected.sum())
        correct = result.predicted_bits[detected].eq(target_bits[detected])
        self.full_message_correct += int(correct.all(dim=1).sum())

    def update_negative(self, result: DetectionDecodeResult) -> None:
        detected = result.detected.bool()
        self.n_negative += detected.numel()
        self.false_positive += int(detected.sum())

    def summary(self) -> dict[str, float]:
        return {
            "tpr": self.true_positive / self.n_positive,
            "fpr": self.false_positive / self.n_negative,
            "fma_e2e": self.full_message_correct / self.n_positive,
        }


def parse_args() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    return parser.parse_args().config


def align_length(audio: torch.Tensor, length: int) -> torch.Tensor:
    if audio.size(-1) > length:
        return audio[..., :length]
    return F.pad(audio, (0, length - audio.size(-1)))


def split_result(
    result: DetectionDecodeResult,
    batch_size: int,
) -> tuple[DetectionDecodeResult, DetectionDecodeResult]:
    def take(start: int, end: int) -> DetectionDecodeResult:
        score = result.detection_score
        return DetectionDecodeResult(
            detected=result.detected[start:end],
            detection_score=None if score is None else score[start:end],
            predicted_bits=result.predicted_bits[start:end],
            payload_available=result.payload_available[start:end],
        )

    return take(0, batch_size), take(batch_size, 2 * batch_size)


def build_conditions(cfg: dict, sample_rate: int, codec, device: torch.device):
    attack_cfg = copy.deepcopy(cfg["attack"])
    container = attack_builder(
        {"attack": attack_cfg, "data": {"sample_rate": sample_rate}},
        codec,
    ).to(device)
    container.eval()
    return [
        (entry["name"], attack, entry["type"] in NATIVE_ATTACKS)
        for entry, (_, attack) in zip(
            attack_cfg["attacks"], container.named_attacks
        )
    ]


def apply_shared_condition(
    attack: torch.nn.Module,
    clean: torch.Tensor,
    watermarked: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    names = list(watermarked)
    signals = [clean, *[watermarked[name] for name in names]]
    batch_size = clean.size(0)
    length = min(signal.size(-1) for signal in signals)
    combined = torch.cat([align_length(signal, length) for signal in signals])
    chunks = align_length(attack(combined), length).split(batch_size)
    return chunks[0], dict(zip(names, chunks[1:]))


def decode_latent(
    detector: WatermarkDetector,
    extractor: torch.nn.Module,
    positive: torch.Tensor,
    negative: torch.Tensor,
) -> tuple[DetectionDecodeResult, DetectionDecodeResult]:
    batch_size = positive.size(0)
    combined = torch.cat([positive, negative])
    result = DetectionDecodeResult(
        detected=detector.detect(combined),
        detection_score=detector.score(combined),
        predicted_bits=torch.cat(
            [
                (extractor(positive) > 0).float(),
                torch.full(
                    (batch_size, N_BITS),
                    float("nan"),
                    device=combined.device,
                ),
            ]
        ),
        payload_available=torch.cat(
            [
                torch.ones(batch_size, dtype=torch.bool, device=combined.device),
                torch.zeros(batch_size, dtype=torch.bool, device=combined.device),
            ]
        ),
    )
    return split_result(result, batch_size)


def decode_baseline(
    baseline: AudioSealBaseline | WavMarkBaseline,
    positive: torch.Tensor,
    negative: torch.Tensor,
    native: bool,
) -> tuple[DetectionDecodeResult, DetectionDecodeResult]:
    combined = torch.cat([positive, negative])
    if native:
        result = baseline.decode_with_detection_native(combined)
    else:
        result = baseline.decode_with_detection(combined)
    return split_result(result, positive.size(0))


def write_results(output_dir: Path, rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "m1_detection_summary.csv"
    json_path = output_dir / "m1_detection_summary.json"
    fields = ["method", "condition", "tpr", "fpr", "fma_e2e"]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


def main() -> None:
    cfg = load_config(str(parse_args()))
    device = torch.device(cfg["device"]) if cfg["device"] else resolve_device()
    max_samples = (
        None if cfg["max_samples"] is None else int(cfg["max_samples"])
    )
    set_seed(int(cfg["seed"]))

    checkpoint = torch.load(
        Path(cfg["watermark_checkpoint"]),
        map_location=device,
        weights_only=True,
    )
    train_cfg = copy.deepcopy(checkpoint["config"])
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

    detector = WatermarkDetector.from_checkpoint(
        extractor=system.extractor,
        checkpoint_path=Path(cfg["detector_checkpoint"]),
        map_location=device,
    )
    detector.requires_grad_(False)
    detector.eval()

    sample_rate = int(train_cfg["data"]["sample_rate"])
    baselines = {}
    if cfg["methods"]["audioseal"]:
        baseline = AudioSealBaseline(sample_rate, device)
        baselines["audioseal"] = (baseline, baseline.audioseal_sample_rate)
    if cfg["methods"]["wavmark"]:
        baseline = WavMarkBaseline(sample_rate, device)
        baselines["wavmark"] = (baseline, baseline.wavmark_sample_rate)

    method_names = ["Latent", *baselines]
    conditions = build_conditions(cfg, sample_rate, system.codec, device)
    metrics = {
        (method, condition): Metrics()
        for method in method_names
        for condition, _, _ in conditions
    }
    needs_native_baselines = any(native for _, _, native in conditions)

    print(f"Device:       {device}")
    print(f"Split:        {split}")
    print(f"Samples:      {max_samples if max_samples is not None else 'all'}")
    print(f"Methods:      {', '.join(method_names)}")
    print(f"Conditions:   {len(conditions)}")
    print(f"Threshold:    {detector.threshold:.8g}")

    seen = 0
    with torch.inference_mode():
        for batch in loader:
            if max_samples is not None and seen >= max_samples:
                break

            if max_samples is not None:
                batch = batch[: max_samples - seen]
            audio = batch.to(device, non_blocking=True)
            batch_size = audio.size(0)
            bits = sample_random_bits(batch_size, N_BITS, device)
            latent_output = system(
                audio=audio,
                message_bits=bits,
                attack_enabled=False,
            )
            watermarked = {"Latent": latent_output["audio_watermarked"]}
            native_watermarked = {}

            for name, (baseline, native_rate) in baselines.items():
                if needs_native_baselines:
                    native = baseline.embed_native(audio, bits)
                    native_watermarked[name] = native
                    shared = torchaudio.functional.resample(
                        native, native_rate, sample_rate
                    )
                    watermarked[name] = align_length(
                        shared, audio.size(-1)
                    ).clamp(-1, 1)
                else:
                    watermarked[name] = baseline.embed(audio, bits)

            length = min(
                audio.size(-1),
                *[signal.size(-1) for signal in watermarked.values()],
            )
            clean = align_length(audio, length)
            watermarked = {
                name: align_length(signal, length)
                for name, signal in watermarked.items()
            }

            for condition_name, attack, native_condition in conditions:
                attacked_methods = (
                    {"Latent": watermarked["Latent"]}
                    if native_condition
                    else watermarked
                )
                negative, attacked = apply_shared_condition(
                    attack, clean, attacked_methods
                )

                positive, negative_result = decode_latent(
                    detector,
                    system.extractor,
                    attacked["Latent"],
                    negative,
                )
                metric = metrics[("Latent", condition_name)]
                metric.update_positive(positive, bits)
                metric.update_negative(negative_result)

                for name, (baseline, native_rate) in baselines.items():
                    if native_condition:
                        positive_audio = native_watermarked[name]
                        negative_audio = torchaudio.functional.resample(
                            clean, sample_rate, native_rate
                        )
                        negative_audio = align_length(
                            negative_audio, positive_audio.size(-1)
                        )
                        attacked_native = attack.forward_at_sample_rate(
                            torch.cat([negative_audio, positive_audio]),
                            native_rate,
                        )
                        negative_audio, positive_audio = align_length(
                            attacked_native, positive_audio.size(-1)
                        ).split(batch_size)
                    else:
                        positive_audio = attacked[name]
                        negative_audio = negative

                    positive, negative_result = decode_baseline(
                        baseline,
                        positive_audio,
                        negative_audio,
                        native_condition,
                    )
                    metric = metrics[(name, condition_name)]
                    metric.update_positive(positive, bits)
                    metric.update_negative(negative_result)

            seen += batch_size
            print(f"\rEvaluated {seen} clips", end="", flush=True)

    rows = [
        {
            "method": method,
            "condition": condition,
            **metrics[(method, condition)].summary(),
        }
        for method in method_names
        for condition, _, _ in conditions
    ]

    print(f"\n{'method':<11} {'condition':<28} {'TPR':>8} {'FPR':>8} {'FMA':>8}")
    print("-" * 67)
    for row in rows:
        print(
            f"{row['method']:<11} {row['condition']:<28} "
            f"{row['tpr']:>8.4f} {row['fpr']:>8.4f} {row['fma_e2e']:>8.4f}"
        )

    write_results(Path(cfg["output_dir"]), rows)


if __name__ == "__main__":
    main()
