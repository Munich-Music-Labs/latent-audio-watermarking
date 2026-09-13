from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torchaudio


def _match_length(audio: torch.Tensor, target_length: int) -> torch.Tensor:
    if audio.size(-1) > target_length:
        return audio[..., :target_length]
    if audio.size(-1) < target_length:
        pad = target_length - audio.size(-1)
        return F.pad(audio, (0, pad))
    return audio


@dataclass
class DetectionDecodeResult:
    """Detection-aware output shared by the baseline evaluators.

    ``predicted_bits`` is always shaped [B, 16]. Rows for which
    ``payload_available`` is false contain NaNs and must stay masked out of
    payload metrics. This is how WavMark detection failures remain missing
    payloads rather than being fabricated as zero-valued messages.
    """

    detected: torch.Tensor
    detection_score: torch.Tensor | None
    predicted_bits: torch.Tensor
    payload_available: torch.Tensor


class AudioSealBaseline:
    # AudioSeal's high-level decoder first thresholds frame probabilities at
    # 0.5, then returns the fraction of positive frames as its clip score. A
    # majority-positive clip (score > 0.5) is the documented native decision.
    frame_detection_threshold = 0.5
    detection_threshold = 0.5
    message_threshold = 0.5

    def __init__(self, sample_rate: int, device: torch.device) -> None:
        try:
            from audioseal import AudioSeal
        except ImportError as e:
            raise ImportError(
                "AudioSeal baseline requires the audioseal package. "
                "Install it with: pip install audioseal"
            ) from e

        self.sample_rate = int(sample_rate)
        self.audioseal_sample_rate = 16_000
        self.generator = AudioSeal.load_generator("audioseal_wm_16bits", device=device)
        self.detector = AudioSeal.load_detector("audioseal_detector_16bits", device=device)
        self.generator.eval()
        self.detector.eval()

    def embed_native(
        self,
        audio: torch.Tensor,
        message_bits: torch.Tensor,
    ) -> torch.Tensor:
        audio_16k = torchaudio.functional.resample(
            audio,
            self.sample_rate,
            self.audioseal_sample_rate,
        )
        message_bits = message_bits.to(device=audio.device, dtype=torch.long)
        watermark = self.generator.get_watermark(
            audio_16k,
            message=message_bits,
        )
        return _match_length(
            audio_16k + watermark,
            int(audio_16k.size(-1)),
        ).clamp(-1.0, 1.0)

    def embed(self, audio: torch.Tensor, message_bits: torch.Tensor) -> torch.Tensor:
        target_length = int(audio.size(-1))
        watermarked_16k = self.embed_native(audio, message_bits)
        watermarked = torchaudio.functional.resample(
            watermarked_16k,
            self.audioseal_sample_rate,
            self.sample_rate,
        )
        return _match_length(watermarked, target_length).clamp(-1.0, 1.0)

    @torch.no_grad()
    def decode_with_detection(self, audio: torch.Tensor) -> DetectionDecodeResult:
        """Return AudioSeal's native detection score and decoded 16-bit message."""
        audio_16k = torchaudio.functional.resample(
            audio,
            self.sample_rate,
            self.audioseal_sample_rate,
        )
        return self.decode_with_detection_native(audio_16k)

    @torch.no_grad()
    def decode_with_detection_native(
        self,
        audio_16k: torch.Tensor,
    ) -> DetectionDecodeResult:
        score, message = self.detector.detect_watermark(
            audio_16k,
            message_threshold=self.message_threshold,
            detection_threshold=self.frame_detection_threshold,
        )
        score = torch.as_tensor(
            score,
            device=audio_16k.device,
            dtype=torch.float32,
        ).reshape(-1)
        if score.numel() != audio_16k.size(0):
            raise RuntimeError(
                "AudioSeal returned detection scores with shape "
                f"{tuple(score.shape)} for batch size {audio_16k.size(0)}"
            )

        message = torch.as_tensor(message, device=audio_16k.device)
        if message.dim() > 2:
            message = message.mean(dim=-1)
        if tuple(message.shape) != (audio_16k.size(0), 16):
            raise RuntimeError(
                "AudioSeal returned messages with shape "
                f"{tuple(message.shape)}, expected {(audio_16k.size(0), 16)}"
            )
        if message.is_floating_point():
            if bool((message >= 0.0).all()) and bool((message <= 1.0).all()):
                predicted_bits = message >= self.message_threshold
            else:
                predicted_bits = message > 0.0
        else:
            predicted_bits = message.bool()

        return DetectionDecodeResult(
            detected=score > self.detection_threshold,
            detection_score=score,
            predicted_bits=predicted_bits.to(dtype=torch.float32),
            payload_available=torch.ones(
                audio_16k.size(0),
                device=audio_16k.device,
                dtype=torch.bool,
            ),
        )


class WavMarkBaseline:
    def __init__(self, sample_rate: int, device: torch.device) -> None:
        try:
            import numpy as np
            import wavmark
        except ImportError as e:
            raise ImportError(
                "WavMark baseline requires the wavmark package. "
                "Install it with: pip install wavmark"
            ) from e

        self.sample_rate = int(sample_rate)
        self.wavmark_sample_rate = 16_000
        self.np = np
        self.wavmark = wavmark
        self.model = wavmark.load_model().to(device)
        self.model.eval()

    def embed_native(
        self,
        audio: torch.Tensor,
        message_bits: torch.Tensor,
    ) -> torch.Tensor:
        audio_16k = torchaudio.functional.resample(
            audio,
            self.sample_rate,
            self.wavmark_sample_rate,
        )

        chunks = []
        for i in range(audio_16k.size(0)):
            signal = audio_16k[i, 0].detach().cpu().float().numpy()
            payload = message_bits[i].detach().cpu().int().numpy()
            watermarked_signal, _ = self.wavmark.encode_watermark(
                self.model,
                signal,
                payload,
                show_progress=False,
            )
            watermarked = torch.from_numpy(
                self.np.asarray(watermarked_signal)
            ).to(device=audio.device, dtype=audio.dtype)
            chunks.append(_match_length(watermarked, int(audio_16k.size(-1))))

        return torch.stack(chunks, dim=0).unsqueeze(1)

    def embed(self, audio: torch.Tensor, message_bits: torch.Tensor) -> torch.Tensor:
        target_length = int(audio.size(-1))
        watermarked_16k = self.embed_native(audio, message_bits)
        watermarked = torchaudio.functional.resample(
            watermarked_16k,
            self.wavmark_sample_rate,
            self.sample_rate,
        )
        return _match_length(watermarked, target_length).clamp(-1.0, 1.0)

    @torch.no_grad()
    def decode_with_detection(self, audio: torch.Tensor) -> DetectionDecodeResult:
        """Use WavMark's official decoder without inventing failed payloads."""
        audio_16k = torchaudio.functional.resample(
            audio,
            self.sample_rate,
            self.wavmark_sample_rate,
        )
        return self.decode_with_detection_native(audio_16k)

    @torch.no_grad()
    def decode_with_detection_native(
        self,
        audio_16k: torch.Tensor,
    ) -> DetectionDecodeResult:

        batch_size = int(audio_16k.size(0))
        predicted_bits = torch.full(
            (batch_size, 16),
            float("nan"),
            device=audio_16k.device,
            dtype=torch.float32,
        )
        detected = torch.zeros(batch_size, device=audio_16k.device, dtype=torch.bool)

        for i in range(batch_size):
            signal = audio_16k[i, 0].detach().cpu().float().numpy()
            payload, _ = self.wavmark.decode_watermark(
                self.model,
                signal,
                show_progress=False,
            )
            if payload is None:
                continue

            decoded = torch.as_tensor(
                payload,
                device=audio_16k.device,
                dtype=torch.float32,
            ).reshape(-1)
            if decoded.numel() != 16:
                raise RuntimeError(
                    "WavMark returned a payload with "
                    f"{decoded.numel()} bits, expected 16"
                )
            if bool((decoded >= 0.0).all()) and bool((decoded <= 1.0).all()):
                decoded = (decoded >= 0.5).to(dtype=torch.float32)
            else:
                decoded = (decoded > 0.0).to(dtype=torch.float32)
            predicted_bits[i] = decoded
            detected[i] = True

        return DetectionDecodeResult(
            detected=detected,
            detection_score=None,
            predicted_bits=predicted_bits,
            payload_available=detected.clone(),
        )
