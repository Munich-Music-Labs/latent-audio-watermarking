import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


SAMPLE_RATE = 24_000
CLIP_SECONDS = 3.0
NUM_SAMPLES = 72_000
PEAK_MAX = 0.95
SEED = 42

N_TRAIN = 16_000
N_VAL = 2_000
N_TEST = 2_000


@dataclass(frozen=True)
class ClipDescriptor:
    audio_path: str
    speaker_id: int
    chapter_id: int
    utterance_id: str
    segment_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the LibriSpeech train-clean-100 and test-clean packs."
    )
    parser.add_argument("--train-root", type=str, required=True)
    parser.add_argument("--test-root", type=str, required=True)
    parser.add_argument("--output-root", type=str, required=True)
    return parser.parse_args()


def find_flac_files(raw_root: str) -> list[str]:
    flac_files = [str(path) for path in Path(raw_root).rglob("*.flac")]
    flac_files.sort()
    return flac_files


def parse_librispeech_ids(audio_path: str) -> tuple[int, int, str]:
    utterance_id = Path(audio_path).stem
    parts = utterance_id.split("-")
    assert len(parts) == 3, f"Unexpected LibriSpeech filename: {audio_path}"
    return int(parts[0]), int(parts[1]), utterance_id


def resampled_num_frames(
    num_frames: int,
    original_sample_rate: int,
) -> int:
    if original_sample_rate == SAMPLE_RATE:
        return num_frames
    return (
        num_frames * SAMPLE_RATE + original_sample_rate - 1
    ) // original_sample_rate


def build_clip_descriptors(
    raw_root: str,
    stop_after: int | None = None,
) -> list[ClipDescriptor]:
    flac_files = find_flac_files(raw_root)
    assert flac_files, f"No .flac files found under: {raw_root}"

    descriptors: list[ClipDescriptor] = []
    for file_index, audio_path in enumerate(flac_files):
        info = sf.info(audio_path)
        num_frames = resampled_num_frames(info.frames, info.samplerate)
        num_segments = num_frames // NUM_SAMPLES
        speaker_id, chapter_id, utterance_id = parse_librispeech_ids(audio_path)

        for segment_index in range(num_segments):
            descriptors.append(
                ClipDescriptor(
                    audio_path=audio_path,
                    speaker_id=speaker_id,
                    chapter_id=chapter_id,
                    utterance_id=utterance_id,
                    segment_index=segment_index,
                )
            )

        if stop_after is not None and len(descriptors) >= stop_after:
            descriptors = descriptors[:stop_after]
            print(f"[index] selected first {len(descriptors)} clips under {raw_root}")
            return descriptors

        if (file_index + 1) % 5_000 == 0:
            print(
                f"[index] {file_index + 1}/{len(flac_files)} files, "
                f"{len(descriptors)} clips"
            )

    print(f"[index] found {len(descriptors)} clips under {raw_root}")
    return descriptors


def shuffled_descriptors(raw_root: str) -> list[ClipDescriptor]:
    descriptors = build_clip_descriptors(raw_root)
    random.Random(SEED).shuffle(descriptors)
    return descriptors


def load_and_preprocess(audio_path: str) -> torch.Tensor:
    data, original_sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )
    waveform = torch.from_numpy(data).transpose(0, 1).contiguous()
    assert waveform.ndim == 2

    if waveform.size(0) != 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if original_sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=original_sample_rate,
            new_freq=SAMPLE_RATE,
        )

    peak = waveform.abs().max()
    if float(peak) != 0.0:
        waveform = waveform / peak * PEAK_MAX

    return waveform.to(dtype=torch.float32)


def manifest_item(index: int, descriptor: ClipDescriptor) -> dict:
    return {
        "index": index,
        "utterance_id": descriptor.utterance_id,
        "segment_index": descriptor.segment_index,
        "speaker_id": descriptor.speaker_id,
        "chapter_id": descriptor.chapter_id,
    }


def write_manifest(path: Path, descriptors: list[ClipDescriptor]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for index, descriptor in enumerate(descriptors):
            file.write(json.dumps(manifest_item(index, descriptor)) + "\n")


def write_metadata(
    path: Path,
    source: str,
    split: str,
    n_samples: int,
    selection: str,
    shuffle_seed: int | None,
) -> None:
    metadata = {
        "source": source,
        "split": split,
        "n_samples": n_samples,
        "channels": 1,
        "sample_rate": SAMPLE_RATE,
        "clip_seconds": CLIP_SECONDS,
        "num_samples": NUM_SAMPLES,
        "peak_normalization": PEAK_MAX,
        "segmentation": "non_overlapping_drop_tail",
        "selection": selection,
        "dtype": "float32",
        "mmap_shape": [n_samples, 1, NUM_SAMPLES],
    }
    if shuffle_seed is not None:
        metadata["shuffle_seed"] = shuffle_seed
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")


def write_packed_splits(
    output_dirs: dict[str, Path],
    split_descriptors: dict[str, list[ClipDescriptor]],
    source: str,
    selection: str,
    shuffle_seed: int | None,
) -> None:
    mmaps: dict[str, np.ndarray] = {}
    selected_by_path: dict[str, list[tuple[str, int, int]]] = {}

    for split, output_dir in output_dirs.items():
        output_dir.mkdir(parents=True, exist_ok=False)
        descriptors = split_descriptors[split]
        mmaps[split] = np.lib.format.open_memmap(
            output_dir / "audio.mmap",
            mode="w+",
            dtype=np.float32,
            shape=(len(descriptors), 1, NUM_SAMPLES),
        )
        for output_index, descriptor in enumerate(descriptors):
            if descriptor.audio_path not in selected_by_path:
                selected_by_path[descriptor.audio_path] = []
            selected_by_path[descriptor.audio_path].append(
                (split, output_index, descriptor.segment_index)
            )

    num_source_files = len(selected_by_path)
    for file_index, audio_path in enumerate(sorted(selected_by_path)):
        waveform = load_and_preprocess(audio_path)
        actual_num_segments = waveform.size(1) // NUM_SAMPLES

        for split, output_index, segment_index in selected_by_path[audio_path]:
            assert segment_index < actual_num_segments, (
                f"Indexed segment {segment_index} is missing after preprocessing "
                f"{audio_path}"
            )
            start = segment_index * NUM_SAMPLES
            segment = waveform[:, start:start + NUM_SAMPLES].contiguous()
            assert segment.shape == (1, NUM_SAMPLES)
            assert segment.dtype == torch.float32
            mmaps[split][output_index] = segment.numpy()

        if (file_index + 1) % 1_000 == 0:
            print(f"[pack] {file_index + 1}/{num_source_files} source files")

    for split, output_dir in output_dirs.items():
        mmaps[split].flush()
        del mmaps[split]
        descriptors = split_descriptors[split]
        write_metadata(
            output_dir / "metadata.json",
            source=source,
            split=split,
            n_samples=len(descriptors),
            selection=selection,
            shuffle_seed=shuffle_seed,
        )
        write_manifest(output_dir / "manifest.jsonl", descriptors)
        print(f"[pack] wrote {len(descriptors)} clips to {output_dir}")


def main() -> None:
    args = parse_args()
    # Small utterance resamples are much faster without a large per-file thread pool.
    torch.set_num_threads(1)
    output_root = Path(args.output_root)
    train_set_root = output_root / "train_set"
    test_set_root = output_root / "test_set"

    assert not train_set_root.exists(), f"Output already exists: {train_set_root}"
    assert not test_set_root.exists(), f"Output already exists: {test_set_root}"
    
    train_pool = build_clip_descriptors(
        args.train_root,
        stop_after=N_TRAIN + N_VAL,
    )
    assert len(train_pool) >= N_TRAIN + N_VAL, (
        f"Need at least {N_TRAIN + N_VAL} training clips, found {len(train_pool)}"
    )
    train_descriptors = train_pool[:N_TRAIN]
    val_descriptors = train_pool[N_TRAIN:N_TRAIN + N_VAL]

    write_packed_splits(
        output_dirs={
            "train": train_set_root / "train",
            "val": train_set_root / "val",
        },
        split_descriptors={
            "train": train_descriptors,
            "val": val_descriptors,
        },
        source="LibriSpeech train-clean-100",
        selection="first_18000_clips_in_source_order",
        shuffle_seed=None,
    )

    test_pool = shuffled_descriptors(args.test_root)
    assert len(test_pool) >= N_TEST, (
        f"Need at least {N_TEST} test clips, found {len(test_pool)}"
    )
    test_descriptors = test_pool[:N_TEST]

    write_packed_splits(
        output_dirs={"test": test_set_root / "test"},
        split_descriptors={"test": test_descriptors},
        source="LibriSpeech test-clean",
        selection="seeded_shuffle_then_first_2000",
        shuffle_seed=SEED,
    )


if __name__ == "__main__":
    main()
