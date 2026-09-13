import torch
import torch.nn as nn
import torch.nn.functional as F


class EncodecWrapper(nn.Module):
    """Frozen codec: audio [B,1,T] <-> latent [B,C,L] (continuous pre-RVQ)."""

    def __init__(self, sample_rate: int, device: torch.device) -> None:
        super().__init__()
        assert isinstance(sample_rate, int)
        assert isinstance(device, torch.device)

        from encodec import EncodecModel

        if sample_rate == 24000:
            model = EncodecModel.encodec_model_24khz()
        elif sample_rate == 48000:
            raise ValueError("48000 Hz + mono not verified for this wrapper")
        else:
            raise ValueError(
                f"Unsupported sample_rate={sample_rate}. Expected 24000 or 48000."
            )

        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False

        self.sample_rate = sample_rate
        self.model = model.to(device)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        # No grad through encoder; decoder path carries grad to embedder.
        with torch.no_grad():
            return self.model.encoder(audio)  # [B, C, L]

    def decode(self, z_cont: torch.Tensor) -> torch.Tensor:
        return self.model.decoder(z_cont)  # [B, 1, T_out]

    def roundtrip(self, audio: torch.Tensor) -> torch.Tensor:
        # Full quantized encode -> decode attack path.
        with torch.no_grad():
            encoded_frames = self.model.encode(audio)
            return self.model.decode(encoded_frames)  # [B, 1, T_out]

    def continuous_roundtrip(self, audio: torch.Tensor) -> torch.Tensor:
        z_cont = self.model.encoder(audio)
        return self.model.decoder(z_cont)

    def get_latent_shape(self, num_audio_samples: int) -> tuple[int, int]:
        device = next(self.model.parameters()).device
        dummy = torch.zeros(1, 1, num_audio_samples, device=device)
        with torch.no_grad():
            z = self.encode(dummy)
        return int(z.size(1)), int(z.size(2))


class Embedder(nn.Module):
    """Predict a coarse temporal latent perturbation and resize it as needed."""

    def __init__(
        self,
        n_bits: int,
        latent_channels: int,
        hidden_dim: int,
        base_length: int,
    ) -> None:
        super().__init__()
        assert isinstance(hidden_dim, int) and hidden_dim > 0
        assert isinstance(base_length, int) and base_length > 0

        self.n_bits = n_bits
        self.latent_channels = latent_channels
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.hidden_dim = hidden_dim
        self.base_length = base_length
        self.backbone = nn.Sequential(
            nn.Linear(n_bits, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_channels * base_length),
        )

    def forward(self, message_bits: torch.Tensor, latent_length: int) -> torch.Tensor:
        assert message_bits.ndim == 2
        assert message_bits.size(1) == self.n_bits
        assert latent_length > 0

        batch_size = int(message_bits.size(0))
        delta = self.backbone(message_bits)
        delta = delta.view(batch_size, self.latent_channels, self.base_length)

        if self.base_length != latent_length:
            delta = F.interpolate(
                delta,
                size=latent_length,
                mode="linear",
                align_corners=False,
            )

        return self.alpha * delta


class ResidualBlock1d(nn.Module):
    """A basic residual block for 1D audio features."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric padding"

        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        residual = self.skip(x)
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + residual)


class Extractor(nn.Module):
    """Residual waveform extractor with global average pooling."""

    def __init__(
        self,
        n_bits: int,
        channels: list[int],
        blocks_per_stage: int = 2,
        stem_kernel_size: int = 7,
        block_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        assert len(channels) > 0
        assert blocks_per_stage > 0
        assert stem_kernel_size % 2 == 1
        assert block_kernel_size % 2 == 1

        self.n_bits = n_bits
        stem_out = channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(
                1,
                stem_out,
                kernel_size=stem_kernel_size,
                stride=2,
                padding=stem_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(stem_out),
            nn.ReLU(inplace=True),
        )

        stages: list[nn.Module] = []
        in_channels = stem_out
        for stage_index, out_channels in enumerate(channels):
            stride = 1 if stage_index == 0 else 2
            blocks: list[nn.Module] = [
                ResidualBlock1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    stride=stride,
                    kernel_size=block_kernel_size,
                )
            ]
            blocks.extend(
                ResidualBlock1d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=block_kernel_size,
                )
                for _ in range(blocks_per_stage - 1)
            )
            stages.append(nn.Sequential(*blocks))
            in_channels = out_channels

        self.backbone = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(in_channels, n_bits)

    @property
    def feature_dim(self) -> int:
        return int(self.head.in_features)

    def forward_features(self, audio: torch.Tensor) -> torch.Tensor:
        assert audio.ndim == 3
        assert audio.size(1) == 1

        features = self.stem(audio)
        features = self.backbone(features)
        return self.pool(features).squeeze(-1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(audio))


def sample_random_bits(batch_size: int, n_bits: int, device: torch.device) -> torch.Tensor:
    # Bits in {0,1} as float for BCEWithLogitsLoss.
    bits = torch.randint(0, 2, (batch_size, n_bits), device=device)
    return bits.to(dtype=torch.float32)


class WatermarkPipeline(nn.Module):
    """Embed -> decode -> optional attack -> extract."""

    def __init__(
        self,
        codec: nn.Module,
        embedder: nn.Module,
        extractor: nn.Module,
        attack: nn.Module,
        n_bits: int,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.embedder = embedder
        self.extractor = extractor
        self.attack = attack
        self.n_bits = n_bits
        self.latent_shape: tuple[int, int] | None = None

    def forward(
        self,
        audio: torch.Tensor,
        message_bits: torch.Tensor | None = None,
        attack_enabled: bool = True,
    ) -> dict:
        batch_size = int(audio.size(0))
        if message_bits is None:
            bits = sample_random_bits(batch_size, self.n_bits, audio.device)
        else:
            bits = message_bits

        latent = self.codec.encode(audio)
        delta = self.embedder(message_bits=bits, latent_length=latent.size(-1))
        watermarked_latent = latent + delta
        watermarked_audio = self.codec.decode(watermarked_latent)

        if attack_enabled:
            attacked_audio = self.attack(watermarked_audio)
        else:
            attacked_audio = watermarked_audio

        logits = self.extractor(attacked_audio)
        return {
            "audio_in": audio,
            "message_bits": bits,
            "latent": latent,
            "delta_full": delta,
            "latent_watermarked": watermarked_latent,
            "audio_watermarked": watermarked_audio,
            "audio_attacked": attacked_audio,
            "logits": logits,
        }


def build_system(
    config: dict,
    device: torch.device,
    *,
    attack_config: dict | None = None,
    codec: EncodecWrapper | None = None,
    attack: nn.Module | None = None,
) -> WatermarkPipeline:
    """Build the complete watermark pipeline from one configuration."""
    if attack_config is not None and attack is not None:
        raise ValueError("Specify either attack_config or attack, not both")

    data_cfg = config["data"]
    sample_rate = int(data_cfg["sample_rate"])
    num_audio_samples = int(round(sample_rate * float(data_cfg["clip_seconds"])))

    if codec is None:
        codec = EncodecWrapper(sample_rate=sample_rate, device=device)
    elif codec.sample_rate != sample_rate:
        raise ValueError(
            f"Codec sample rate is {codec.sample_rate}, but config requires {sample_rate}"
        )

    latent_channels, latent_length = codec.get_latent_shape(num_audio_samples)
    model_cfg = config["model"]

    embedder_cfg = model_cfg["embedder"]
    # Paper checkpoints store these same parameters under the former model name.
    embedder_cfg = embedder_cfg.get("temporal_grid", embedder_cfg)
    embedder = Embedder(
        n_bits=model_cfg["n_bits"],
        latent_channels=latent_channels,
        hidden_dim=embedder_cfg["hidden_dim"],
        base_length=embedder_cfg["base_length"],
    )

    extractor_cfg = model_cfg["extractor"]
    # Paper checkpoints store these same parameters under the former model name.
    extractor_cfg = extractor_cfg.get("resnet1d", extractor_cfg)
    extractor = Extractor(
        n_bits=model_cfg["n_bits"],
        channels=extractor_cfg["channels"],
        blocks_per_stage=extractor_cfg["blocks_per_stage"],
        stem_kernel_size=extractor_cfg["stem_kernel_size"],
        block_kernel_size=extractor_cfg["block_kernel_size"],
    )

    if attack is None:
        from src.attacks.attack import attack_builder

        if attack_config is None:
            attack = attack_builder(config=config, codec_wrapper=codec)
        else:
            attack = attack_builder(
                {
                    "attack": attack_config,
                    "data": {"sample_rate": sample_rate},
                },
                codec,
            )

    system = WatermarkPipeline(
        codec=codec,
        embedder=embedder,
        extractor=extractor,
        attack=attack,
        n_bits=int(model_cfg["n_bits"]),
    )
    system.latent_shape = (latent_channels, latent_length)
    return system.to(device)
