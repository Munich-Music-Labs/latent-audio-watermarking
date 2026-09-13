import math
from functools import lru_cache

import julius
import torch
import torch.nn.functional as F
import torchaudio
from torchaudio.functional.filtering import highpass_biquad, treble_biquad


def crop_to_common_length(audio_a: torch.Tensor, audio_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t_min = min(int(audio_a.size(-1)), int(audio_b.size(-1)))
    return audio_a[..., :t_min], audio_b[..., :t_min]


def basic_loudness(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if waveform.size(-2) > 5:
        raise ValueError("Only up to 5 channels are supported.")

    eps = torch.finfo(torch.float32).eps
    gate_duration = 0.4
    overlap = 0.75
    gate_samples = int(round(gate_duration * sample_rate))
    step = int(round(gate_samples * (1 - overlap)))

    waveform = treble_biquad(waveform, sample_rate, 4.0, 1500.0, 1 / math.sqrt(2))
    waveform = highpass_biquad(waveform, sample_rate, 38.0, 0.5)

    energy = torch.square(waveform).unfold(-1, gate_samples, step)
    energy = torch.mean(energy, dim=-1)

    g = torch.tensor([1.0, 1.0, 1.0, 1.41, 1.41], dtype=waveform.dtype, device=waveform.device)
    g = g[: energy.size(-2)]
    energy_weighted = torch.sum(g.unsqueeze(-1) * energy, dim=-2)

    return -0.691 + 10 * torch.log10(energy_weighted + eps)


def _unfold(a: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    *shape, length = a.shape
    n_frames = math.ceil(length / stride)
    target_length = (n_frames - 1) * stride + kernel_size
    a = F.pad(a, (0, target_length - length))

    strides = list(a.stride())
    assert strides[-1] == 1, "data should be contiguous"
    strides = strides[:-1] + [stride, 1]
    return a.as_strided([*shape, n_frames, kernel_size], strides)


class TFLoudnessRatio(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int,
        segment: float = 0.5,
        overlap: float = 0.5,
        n_bands: int = 16,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.segment = segment
        self.overlap = overlap
        self.n_bands = n_bands
        self.temperature = temperature
        self.filter = julius.SplitBands(sample_rate=sample_rate, n_bands=n_bands)

    def forward(self, out_sig: torch.Tensor, ref_sig: torch.Tensor) -> torch.Tensor:
        B, C, T = ref_sig.shape
        assert ref_sig.shape == out_sig.shape
        assert C == 1

        bands_ref = self.filter(ref_sig).view(B * self.n_bands, 1, -1)
        bands_out = self.filter(out_sig).view(B * self.n_bands, 1, -1)

        frame = int(self.segment * self.sample_rate)
        stride = int(frame * (1 - self.overlap))

        gt = _unfold(bands_ref, frame, stride).squeeze(1).contiguous().view(-1, 1, frame)
        est = _unfold(bands_out, frame, stride).squeeze(1).contiguous().view(-1, 1, frame)

        l_noise = basic_loudness(est - gt, sample_rate=self.sample_rate)
        l_ref = basic_loudness(gt, sample_rate=self.sample_rate)

        l_ratio = (l_noise - l_ref).view(-1, B)
        weights = torch.nn.functional.softmax(l_ratio / self.temperature, dim=0)
        loss = weights * l_ratio
        return loss.mean()


def stft_mag(x: torch.Tensor, n_fft: int, hop_length: int, win_length: int) -> torch.Tensor:
    if x.dim() != 2:
        raise ValueError(f"stft_mag expects [B, T], got shape {tuple(x.shape)}")

    window = torch.hann_window(win_length, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    return spec.abs()


@lru_cache(maxsize=None)
def build_tf_loudness_ratio(
    sample_rate: int,
    segment: float,
    overlap: float,
    n_bands: int,
    temperature: float,
) -> TFLoudnessRatio:
    return TFLoudnessRatio(
        sample_rate=sample_rate,
        segment=segment,
        overlap=overlap,
        n_bands=n_bands,
        temperature=temperature,
    )


@lru_cache(maxsize=None)
def build_mel_transform(
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    f_min: float,
    f_max: float | None,
) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        power=1.0,
        center=True,
        normalized=False,
    )


def log_mel_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    f_min: float,
    f_max: float | None,
    eps: float = 1e-8,
) -> torch.Tensor:
    mel_transform = build_mel_transform(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
    ).to(device=x.device, dtype=x.dtype)

    x_mel = mel_transform(x)
    y_mel = mel_transform(y)

    return F.l1_loss(
        torch.log(y_mel.clamp_min(eps)),
        torch.log(x_mel.clamp_min(eps)),
    )


def masking_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    fft_sizes: list[int],
    hop_sizes: list[int],
    win_lengths: list[int],
    eps: float = 1e-5,
    compression: float = 0.3,
) -> torch.Tensor:
    """
    Relative residual masking loss.

    x: clean waveform [B, T]
    y: watermarked waveform [B, T]

    Penalizes residual energy relative to local clean-signal energy:
        loss ~ |STFT(y - x)| / (|STFT(x)|^compression + eps)
    """
    if not (len(fft_sizes) == len(hop_sizes) == len(win_lengths)):
        raise ValueError("fft_sizes, hop_sizes, and win_lengths must have the same length")

    residual = y - x
    losses = []

    for n_fft, hop, win in zip(fft_sizes, hop_sizes, win_lengths):
        x_mag = stft_mag(x, n_fft=n_fft, hop_length=hop, win_length=win)
        r_mag = stft_mag(residual, n_fft=n_fft, hop_length=hop, win_length=win)

        mask = x_mag.clamp_min(eps).pow(compression)
        losses.append((r_mag / (mask + eps)).mean())

    return torch.stack(losses).mean()


def message_bce_loss(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, bits)


def audio_mel_loss(x_wave: torch.Tensor, y_wave: torch.Tensor, sample_rate: int, audio_loss_cfg: dict) -> torch.Tensor:
    return log_mel_loss(
        x=x_wave,
        y=y_wave,
        sample_rate=sample_rate,
        n_fft=int(audio_loss_cfg["mel_n_fft"]),
        hop_length=int(audio_loss_cfg["mel_hop_length"]),
        win_length=int(audio_loss_cfg["mel_win_length"]),
        n_mels=int(audio_loss_cfg["mel_n_mels"]),
        f_min=float(audio_loss_cfg["mel_f_min"]),
        f_max=None if audio_loss_cfg["mel_f_max"] is None else float(audio_loss_cfg["mel_f_max"]),
    )


def audio_mask_loss(x_wave: torch.Tensor, y_wave: torch.Tensor, audio_loss_cfg: dict) -> torch.Tensor:
    return masking_loss(
        x=x_wave,
        y=y_wave,
        fft_sizes=list(audio_loss_cfg["mask_fft_sizes"]),
        hop_sizes=list(audio_loss_cfg["mask_hop_sizes"]),
        win_lengths=list(audio_loss_cfg["mask_win_lengths"]),
        compression=float(audio_loss_cfg["mask_compression"]),
    )


def audio_tf_loudness_loss(
    x_wave: torch.Tensor,
    y_wave: torch.Tensor,
    sample_rate: int,
    audio_loss_cfg: dict,
) -> torch.Tensor:
    if x_wave.dim() != 2:
        raise ValueError(f"audio_tf_loudness_loss expects x_wave [B, T], got shape {tuple(x_wave.shape)}")
    if y_wave.dim() != 2:
        raise ValueError(f"audio_tf_loudness_loss expects y_wave [B, T], got shape {tuple(y_wave.shape)}")

    loss = build_tf_loudness_ratio(
        sample_rate=sample_rate,
        segment=float(audio_loss_cfg["tf_loudness_segment"]),
        overlap=float(audio_loss_cfg["tf_loudness_overlap"]),
        n_bands=int(audio_loss_cfg["tf_loudness_n_bands"]),
        temperature=float(audio_loss_cfg["tf_loudness_temperature"]),
    ).to(device=x_wave.device, dtype=x_wave.dtype)

    return loss(out_sig=y_wave.unsqueeze(1), ref_sig=x_wave.unsqueeze(1))


def delta_l2_loss(delta: torch.Tensor) -> torch.Tensor:
    return delta.pow(2).mean()
