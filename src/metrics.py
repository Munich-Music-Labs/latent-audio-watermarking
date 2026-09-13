import math
import warnings

import torch
import torchaudio
from pesq import pesq as _pesq_fn
from pesq.cypesq import NoUtterancesError
from pystoi import stoi as _stoi_fn


def _to_2d(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        return x.squeeze(1)
    if x.dim() == 2:
        return x
    raise ValueError(f"Expected 2-D or 3-D tensor, got shape {tuple(x.shape)}")


def _crop_to_common_length(
    audio_ref: torch.Tensor,
    audio_deg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_min = min(int(audio_ref.size(-1)), int(audio_deg.size(-1)))
    return audio_ref[..., :t_min], audio_deg[..., :t_min]


def _resample(x: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return x
    resampler = torchaudio.transforms.Resample(
        orig_freq=orig_sr,
        new_freq=target_sr,
    ).to(device=x.device, dtype=x.dtype)
    return resampler(x)


class RunningStats:
    __slots__ = ("_sum", "_sum_sq", "_n")

    def __init__(self) -> None:
        self._sum: float = 0.0
        self._sum_sq: float = 0.0
        self._n: int = 0

    def update(self, values) -> None:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().tolist()
        elif isinstance(values, float):
            values = [values]
        for v in values:
            v = float(v)
            if not math.isfinite(v):
                continue
            self._sum += v
            self._sum_sq += v * v
            self._n += 1

    def mean_std(self) -> tuple[float, float]:
        if self._n == 0:
            raise RuntimeError("RunningStats: no samples")
        mean = self._sum / self._n
        variance = max(self._sum_sq / self._n - mean * mean, 0.0)
        return mean, math.sqrt(variance)

    @property
    def n(self) -> int:
        return self._n


def _pred_bits_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return (logits >= 0.0).to(dtype=torch.float32)


def bit_accuracy_per_sample(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    preds = _pred_bits_from_logits(logits)
    return (preds == bits).to(dtype=torch.float32).mean(dim=1)


def full_message_accuracy_per_sample(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    acc_per_sample = bit_accuracy_per_sample(logits, bits)
    return (acc_per_sample == 1.0).to(dtype=torch.float32)


def delta_norm_per_sample(delta_full: torch.Tensor) -> torch.Tensor:
    flat = delta_full.reshape(delta_full.size(0), -1)
    return flat.pow(2).mean(dim=1).sqrt()


def bit_accuracy_from_logits(logits: torch.Tensor, bits: torch.Tensor) -> float:
    return float(bit_accuracy_per_sample(logits, bits).mean().item())


def bit_error_rate_from_logits(logits: torch.Tensor, bits: torch.Tensor) -> float:
    return 1.0 - bit_accuracy_from_logits(logits, bits)


def full_message_accuracy_from_logits(logits: torch.Tensor, bits: torch.Tensor) -> float:
    return float(full_message_accuracy_per_sample(logits, bits).mean().item())


def delta_norm(delta_full: torch.Tensor) -> float:
    return float(delta_norm_per_sample(delta_full).mean().item())


def snr_db_per_sample(
    audio_ref: torch.Tensor,
    audio_deg: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    ref = _to_2d(audio_ref)
    deg = _to_2d(audio_deg)
    ref, deg = _crop_to_common_length(ref, deg)
    signal_power = ref.pow(2).mean(dim=-1)
    noise_power = (ref - deg).pow(2).mean(dim=-1)
    return 10.0 * torch.log10(signal_power / (noise_power + eps))


def si_snr_db_per_sample(
    audio_ref: torch.Tensor,
    audio_deg: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    ref = _to_2d(audio_ref)
    deg = _to_2d(audio_deg)
    ref, deg = _crop_to_common_length(ref, deg)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    deg = deg - deg.mean(dim=-1, keepdim=True)
    dot = (deg * ref).sum(dim=-1, keepdim=True)
    ref_energy = ref.pow(2).sum(dim=-1, keepdim=True) + eps
    s_target = (dot / ref_energy) * ref
    e_noise = deg - s_target
    return 10.0 * torch.log10(
        s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + eps)
    )


def snr_db(audio_ref: torch.Tensor, audio_deg: torch.Tensor, eps: float = 1e-8) -> float:
    return float(snr_db_per_sample(audio_ref, audio_deg, eps).mean().item())


_PESQ_SR = 16_000
_STOI_SR = 10_000

_MIN_PESQ_DURATION_SEC = 0.25
_MIN_PESQ_RMS = 1e-4
_MIN_STOI_DURATION_SEC = 0.25
_MIN_STOI_RMS = 1e-4


def _is_valid_for_pesq(ref_1d, deg_1d) -> bool:
    min_len = int(_PESQ_SR * _MIN_PESQ_DURATION_SEC)

    if len(ref_1d) < min_len or len(deg_1d) < min_len:
        return False

    ref_rms = float((ref_1d ** 2).mean() ** 0.5)
    deg_rms = float((deg_1d ** 2).mean() ** 0.5)

    if ref_rms < _MIN_PESQ_RMS or deg_rms < _MIN_PESQ_RMS:
        return False

    return True


def _is_valid_for_stoi(ref_1d, deg_1d) -> bool:
    min_len = int(_STOI_SR * _MIN_STOI_DURATION_SEC)

    if len(ref_1d) < min_len or len(deg_1d) < min_len:
        return False

    ref_rms = float((ref_1d ** 2).mean() ** 0.5)
    deg_rms = float((deg_1d ** 2).mean() ** 0.5)

    if ref_rms < _MIN_STOI_RMS or deg_rms < _MIN_STOI_RMS:
        return False

    return True


def pesq_scores_per_sample(
    audio_ref: torch.Tensor,
    audio_deg: torch.Tensor,
    sample_rate: int,
    log_prefix: str = "pesq",
) -> list[float]:
    ref = _to_2d(audio_ref).float()
    deg = _to_2d(audio_deg).float()
    ref, deg = _crop_to_common_length(ref, deg)

    ref_rs = _resample(ref, sample_rate, _PESQ_SR).detach().cpu().numpy()
    deg_rs = _resample(deg, sample_rate, _PESQ_SR).detach().cpu().numpy()

    scores: list[float] = []
    skipped_invalid = 0
    skipped_exception = 0

    for i in range(ref_rs.shape[0]):
        ref_i = ref_rs[i]
        deg_i = deg_rs[i]

        if not _is_valid_for_pesq(ref_i, deg_i):
            skipped_invalid += 1
            continue

        try:
            scores.append(float(_pesq_fn(_PESQ_SR, ref_i, deg_i, "wb")))
        except NoUtterancesError:
            skipped_exception += 1
            continue
        except Exception as e:
            skipped_exception += 1
            print(f"[{log_prefix}] PESQ failed on sample {i}: {e}")
            continue

    total_skipped = skipped_invalid + skipped_exception
    if total_skipped > 0:
        print(
            f"[{log_prefix}] PESQ skipped {total_skipped}/{ref_rs.shape[0]} samples "
            f"({skipped_invalid} invalid before call, {skipped_exception} failed inside PESQ)"
        )

    return scores


def stoi_scores_per_sample(
    audio_ref: torch.Tensor,
    audio_deg: torch.Tensor,
    sample_rate: int,
    log_prefix: str = "stoi",
) -> list[float]:
    ref = _to_2d(audio_ref).float()
    deg = _to_2d(audio_deg).float()
    ref, deg = _crop_to_common_length(ref, deg)

    ref_rs = _resample(ref, sample_rate, _STOI_SR).detach().cpu().numpy()
    deg_rs = _resample(deg, sample_rate, _STOI_SR).detach().cpu().numpy()

    scores: list[float] = []
    skipped_invalid = 0
    skipped_warning = 0
    skipped_exception = 0

    for i in range(ref_rs.shape[0]):
        ref_i = ref_rs[i]
        deg_i = deg_rs[i]

        if not _is_valid_for_stoi(ref_i, deg_i):
            skipped_invalid += 1
            continue

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                score = float(_stoi_fn(ref_i, deg_i, _STOI_SR, extended=False))

            has_bad_warning = any(
                "Not enough STFT frames" in str(w.message)
                for w in caught
            )

            if has_bad_warning:
                skipped_warning += 1
                continue

            scores.append(score)

        except Exception as e:
            skipped_exception += 1
            print(f"[{log_prefix}] STOI failed on sample {i}: {e}")
            continue

    total_skipped = skipped_invalid + skipped_warning + skipped_exception
    if total_skipped > 0:
        print(
            f"[{log_prefix}] STOI skipped {total_skipped}/{ref_rs.shape[0]} samples "
            f"({skipped_invalid} invalid before call, {skipped_warning} warning-based skips, "
            f"{skipped_exception} exceptions)"
        )

    return scores
