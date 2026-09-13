import json
import os
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

class MmapAudioDataset(Dataset):
    """Memmap-backed clips; ``__getitem__`` -> [1, T] float32."""
 
    def __init__(self, packed_dir: str) -> None:
        metadata_path = os.path.join(packed_dir, "metadata.json")
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata: dict = json.load(f)
 
        n_samples: int = metadata["n_samples"]
        channels: int = metadata["channels"]
        num_samples: int = metadata["num_samples"]
 
        self._packed_dir = packed_dir
        self._mmap_path = os.path.join(packed_dir, "audio.mmap")
        self._n_samples = n_samples
        self._channels = channels      # C = 1
        self._num_samples = num_samples   # T
        self._shape = (n_samples, channels, num_samples)  # [N, C, T]
 
        assert os.path.isfile(self._mmap_path), (
            f"audio.mmap not found: {self._mmap_path}"
        )
 
        # None until _open_mmap() is called inside the worker process.
        self._mmap: np.ndarray | None = None
 
    def _open_mmap(self) -> None:
        # worker-local open on first read
        self._mmap = np.lib.format.open_memmap(
            self._mmap_path,
            mode="r",
            dtype=np.float32,
            shape=self._shape,  # [N, C, T]
        )
 
    def __len__(self) -> int:
        return self._n_samples
 
    def __getitem__(self, idx: int) -> torch.Tensor:
        assert 0 <= idx < self._n_samples, (
            f"Index {idx} out of range [0, {self._n_samples})"
        )
 
        if self._mmap is None:
            self._open_mmap()

        row: np.ndarray = np.array(self._mmap[idx])  # [C, T]  float32
        sample: torch.Tensor = torch.from_numpy(row)      # [1, T]  float32
        return sample
 
 
def build_dataloader(
    config: dict,
    split: Literal["train", "val", "test"],
) -> DataLoader:
    """Build one packed LibriSpeech split loader."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")

    data_cfg = config["data"]
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    packed_root = str(data_cfg["packed_root"])
    dataset = MmapAudioDataset(os.path.join(packed_root, split))
    is_train = split == "train"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        drop_last=is_train,
    )
