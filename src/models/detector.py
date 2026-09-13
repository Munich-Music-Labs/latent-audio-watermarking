from pathlib import Path

import torch
import torch.nn as nn

from src.models.system import Extractor


class WatermarkDetector(nn.Module):
    """Fixed MLP detector on frozen extractor features."""

    def __init__(
        self,
        extractor: Extractor,
        threshold: float | None = None,
    ) -> None:
        super().__init__()
        self.extractor = extractor
        self.extractor.requires_grad_(False)
        self.extractor.eval()

        feature_dim = int(extractor.feature_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.03),
            nn.Linear(128, 1),
        )
        self.threshold = threshold

    def train(self, mode: bool = True) -> "WatermarkDetector":
        super().train(mode)
        self.extractor.eval()
        return self

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.extractor.forward_features(audio)
        return self.head(features).squeeze(-1)

    def score(self, audio: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(audio))

    def detect(self, audio: torch.Tensor) -> torch.Tensor:
        if self.threshold is None:
            raise RuntimeError("Detector threshold has not been calibrated")
        return self.score(audio) > self.threshold

    @classmethod
    def from_checkpoint(
        cls,
        extractor: Extractor,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> "WatermarkDetector":
        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=True,
        )
        detector = cls(
            extractor=extractor,
            threshold=float(checkpoint["validation_threshold"]),
        )
        detector.head.load_state_dict(checkpoint["detector_head"])
        detector.to(map_location)
        detector.eval()
        return detector
