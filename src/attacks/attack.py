from collections import defaultdict

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torchaudio.io import AudioEffector, CodecConfig


class BaseAttack(nn.Module):
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class IdentityAttack(BaseAttack):
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return audio

class NoiseAttack(BaseAttack):
    """Add Gaussian noise at a target SNR in dB."""

    def __init__(self, snr_db: float | list[float]) -> None:
        super().__init__()
        if isinstance(snr_db, (list, tuple)):
            assert len(snr_db) == 2 and snr_db[0] <= snr_db[1]
            self.snr_min = float(snr_db[0])
            self.snr_max = float(snr_db[1])
            self.fixed = False
        else:
            self.snr_min = self.snr_max = float(snr_db)
            self.fixed = True

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed:
            snr_db = self.snr_min
        else:
            snr_db = self.snr_min + torch.rand(1, device=audio.device).item() * (
                self.snr_max - self.snr_min
            )

        signal_power = audio.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        noise_std = noise_power.sqrt()

        noise = torch.randn_like(audio) * noise_std
        return audio + noise

class PinkNoiseAttack(BaseAttack):
    """Pink noise at SNR fixed or uniform in [min, max]."""

    def __init__(self, snr_db: float | list[float]) -> None:
        super().__init__()
        if isinstance(snr_db, (list, tuple)):
            assert len(snr_db) == 2 and snr_db[0] <= snr_db[1]
            self.snr_min = float(snr_db[0])
            self.snr_max = float(snr_db[1])
            self.fixed = False
        else:
            self.snr_min = self.snr_max = float(snr_db)
            self.fixed = True
        assert 0.0 < self.snr_min <= self.snr_max

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed:
            snr_db = self.snr_min
        else:
            snr_db = self.snr_min + torch.rand(1).item() * (self.snr_max - self.snr_min)

        T = audio.size(-1)
        spectrum = torch.fft.rfft(torch.randn_like(audio), dim=-1)
        weights = torch.ones(T // 2 + 1, device=audio.device, dtype=audio.dtype)
        weights[0] = 0.0
        weights[1:] = torch.arange(1, weights.numel(), device=audio.device, dtype=audio.dtype).rsqrt()
        noise = torch.fft.irfft(spectrum * weights, n=T, dim=-1)

        noise = noise - noise.mean(dim=-1, keepdim=True)
        noise_rms = torch.sqrt(noise.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
        audio_rms = torch.sqrt(audio.detach().pow(2).mean(dim=-1, keepdim=True) + 1e-8)
        target_rms = audio_rms / (10.0 ** (snr_db / 20.0))
        noise = noise / noise_rms * target_rms

        return (audio + noise).clamp(-1.0, 1.0)

class GainJitterAttack(BaseAttack):
    """Gain in [gain_min, gain_max] per forward."""

    def __init__(self, gain_min: float, gain_max: float) -> None:
        super().__init__()
        assert 0.0 < gain_min <= gain_max
        self.gain_min = gain_min
        self.gain_max = gain_max

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        gain = self.gain_min + torch.rand(1).item() * (self.gain_max - self.gain_min)
        return (audio * gain).clamp(-1.0, 1.0)

class LowpassAttack(BaseAttack):
    """Biquad lowpass; cutoff fixed or uniform in [min, max]."""

    def __init__(self, sample_rate: int, cutoff_hz: float | list[float], Q: float = 0.707) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.Q = Q
        if isinstance(cutoff_hz, (list, tuple)):
            assert len(cutoff_hz) == 2 and cutoff_hz[0] <= cutoff_hz[1]
            self.cutoff_min = float(cutoff_hz[0])
            self.cutoff_max = float(cutoff_hz[1])
            self.fixed = False
        else:
            self.cutoff_min = self.cutoff_max = float(cutoff_hz)
            self.fixed = True

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed:
            cutoff = self.cutoff_min
        else:
            cutoff = self.cutoff_min + torch.rand(1).item() * (self.cutoff_max - self.cutoff_min)
        return torchaudio.functional.lowpass_biquad(audio, self.sample_rate, cutoff, self.Q)

class HighpassAttack(BaseAttack):
    """Biquad highpass; cutoff fixed or uniform in [min, max]."""

    def __init__(self, sample_rate: int, cutoff_hz: float | list[float], Q: float = 0.707) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.Q = Q
        if isinstance(cutoff_hz, (list, tuple)):
            assert len(cutoff_hz) == 2 and cutoff_hz[0] <= cutoff_hz[1]
            self.cutoff_min = float(cutoff_hz[0])
            self.cutoff_max = float(cutoff_hz[1])
            self.fixed = False
        else:
            self.cutoff_min = self.cutoff_max = float(cutoff_hz)
            self.fixed = True
        assert 0.0 < self.cutoff_min <= self.cutoff_max < sample_rate / 2

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed:
            cutoff = self.cutoff_min
        else:
            cutoff = self.cutoff_min + torch.rand(1).item() * (self.cutoff_max - self.cutoff_min)
        return torchaudio.functional.highpass_biquad(audio, self.sample_rate, cutoff, self.Q)

class ResampleAttack(BaseAttack):
    """Upsample to higher SR, then downsample back"""

    def __init__(self, sample_rate: int, target_sr: int) -> None:
        super().__init__()
        assert target_sr > sample_rate, "target_sr must be higher than sample_rate"
        self.sample_rate = sample_rate
        self.target_sr = target_sr

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        upsampled = torchaudio.functional.resample(audio, self.sample_rate, self.target_sr)
        return torchaudio.functional.resample(upsampled, self.target_sr, self.sample_rate)

class ClippingAttack(BaseAttack):
    """Clamp to [-t, t]; t fixed or uniform in [min, max]."""

    def __init__(self, threshold: float | list[float]) -> None:
        super().__init__()
        if isinstance(threshold, (list, tuple)):
            assert len(threshold) == 2 and threshold[0] <= threshold[1]
            self.threshold_min = float(threshold[0])
            self.threshold_max = float(threshold[1])
            self.fixed = False
        else:
            self.threshold_min = self.threshold_max = float(threshold)
            self.fixed = True

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed:
            t = self.threshold_min
        else:
            t = self.threshold_min + torch.rand(1).item() * (self.threshold_max - self.threshold_min)
        return audio.clamp(-t, t)

class DropoutAttack(BaseAttack):
    """Zero random temporal spans; fraction and length fixed or uniform."""

    def __init__(self, drop_fraction: float | list[float], drop_length: int | list[int]) -> None:
        super().__init__()
        if isinstance(drop_fraction, (list, tuple)):
            assert len(drop_fraction) == 2 and drop_fraction[0] <= drop_fraction[1]
            self.drop_fraction_min = float(drop_fraction[0])
            self.drop_fraction_max = float(drop_fraction[1])
            self.fixed_fraction = False
        else:
            self.drop_fraction_min = self.drop_fraction_max = float(drop_fraction)
            self.fixed_fraction = True
        assert 0.0 <= self.drop_fraction_min <= self.drop_fraction_max <= 1.0

        if isinstance(drop_length, (list, tuple)):
            assert len(drop_length) == 2 and drop_length[0] <= drop_length[1]
            assert int(drop_length[0]) == drop_length[0] and int(drop_length[1]) == drop_length[1]
            self.drop_length_min = int(drop_length[0])
            self.drop_length_max = int(drop_length[1])
            self.fixed_length = False
        else:
            assert int(drop_length) == drop_length
            self.drop_length_min = self.drop_length_max = int(drop_length)
            self.fixed_length = True
        assert 1 <= self.drop_length_min <= self.drop_length_max

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed_fraction:
            drop_fraction = self.drop_fraction_min
        else:
            drop_fraction = self.drop_fraction_min + torch.rand(1).item() * (self.drop_fraction_max - self.drop_fraction_min)

        if self.fixed_length:
            drop_length = self.drop_length_min
        else:
            drop_length = int(torch.randint(self.drop_length_min, self.drop_length_max + 1, (1,)).item())

        if drop_fraction == 0.0:
            return audio

        B, _, T = audio.shape
        num_spans = max(1, int(round(T * drop_fraction / drop_length)))
        starts = torch.zeros(B, 1, T, device=audio.device, dtype=torch.float32)
        start_idx = torch.randint(0, T, (B, num_spans), device=audio.device)
        starts.scatter_(2, start_idx.unsqueeze(1), 1.0)

        if drop_length == 1:
            drop_mask = starts > 0
        else:
            padded = F.pad(starts, (drop_length - 1, 0))
            drop_mask = F.max_pool1d(padded, kernel_size=drop_length, stride=1) > 0

        return audio.masked_fill(drop_mask, 0.0)

class SmoothingAttack(BaseAttack):
    """Moving average smoothing; kernel_size fixed or uniform in [min, max]."""

    def __init__(self, kernel_size: int | list[int]) -> None:
        super().__init__()
        if isinstance(kernel_size, (list, tuple)):
            assert len(kernel_size) == 2 and kernel_size[0] <= kernel_size[1]
            assert int(kernel_size[0]) == kernel_size[0] and int(kernel_size[1]) == kernel_size[1]
            self.kernel_min = int(kernel_size[0])
            self.kernel_max = int(kernel_size[1])
            self.fixed = False
        else:
            assert int(kernel_size) == kernel_size
            self.kernel_min = self.kernel_max = int(kernel_size)
            self.fixed = True
        assert 1 <= self.kernel_min <= self.kernel_max

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed:
            kernel_size = self.kernel_min
        else:
            kernel_size = int(torch.randint(self.kernel_min, self.kernel_max + 1, (1,)).item())

        if kernel_size == 1:
            return audio

        pad_left = (kernel_size - 1) // 2
        pad_right = kernel_size // 2
        padded = F.pad(audio, (pad_left, pad_right), mode="replicate")
        return F.avg_pool1d(padded, kernel_size=kernel_size, stride=1)

class EchoAttack(BaseAttack):
    """Delayed additive echo; delay and gain fixed or uniform."""

    def __init__(self, delay: int | list[int], gain: float | list[float]) -> None:
        super().__init__()
        if isinstance(delay, (list, tuple)):
            assert len(delay) == 2 and delay[0] <= delay[1]
            assert int(delay[0]) == delay[0] and int(delay[1]) == delay[1]
            self.delay_min = int(delay[0])
            self.delay_max = int(delay[1])
            self.fixed_delay = False
        else:
            assert int(delay) == delay
            self.delay_min = self.delay_max = int(delay)
            self.fixed_delay = True
        assert 1 <= self.delay_min <= self.delay_max

        if isinstance(gain, (list, tuple)):
            assert len(gain) == 2 and gain[0] <= gain[1]
            self.gain_min = float(gain[0])
            self.gain_max = float(gain[1])
            self.fixed_gain = False
        else:
            self.gain_min = self.gain_max = float(gain)
            self.fixed_gain = True
        assert 0.0 <= self.gain_min <= self.gain_max

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if self.fixed_delay:
            delay = self.delay_min
        else:
            delay = int(torch.randint(self.delay_min, self.delay_max + 1, (1,)).item())

        if self.fixed_gain:
            gain = self.gain_min
        else:
            gain = self.gain_min + torch.rand(1).item() * (self.gain_max - self.gain_min)

        if delay >= audio.size(-1):
            raise ValueError(f"delay must be smaller than audio length, got delay={delay}, T={audio.size(-1)}")

        out = audio.clone()
        out[..., delay:] = out[..., delay:] + gain * audio[..., :-delay]
        return out.clamp(-1.0, 1.0)
# ---------------------------------------------------------
class EncodecRoundTripAttack(BaseAttack):
    def __init__(self, sample_rate: int, device: torch.device, bandwidth: float) -> None:
        super().__init__()

        from encodec import EncodecModel

        if sample_rate == 24000:
            model = EncodecModel.encodec_model_24khz()
        elif sample_rate == 48000:
            raise ValueError("48000 Hz EnCodec attack not verified")
        else:
            raise ValueError(f"Unsupported EnCodec sample_rate={sample_rate}")

        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        model.set_target_bandwidth(bandwidth)

        self.sample_rate = sample_rate
        self.bandwidth = bandwidth
        self.model = model.to(device)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            encoded_frames = self.model.encode(audio)
            audio_rt = self.model.decode(encoded_frames)

        if audio_rt.size(-1) > audio.size(-1):
            audio_rt = audio_rt[..., :audio.size(-1)]
        elif audio_rt.size(-1) < audio.size(-1):
            pad = audio.size(-1) - audio_rt.size(-1)
            audio_rt = F.pad(audio_rt, (0, pad))

        return audio_rt.clamp(-1.0, 1.0)

class CodecRoundTripAttack(BaseAttack):
    def __init__(self, codec_wrapper: nn.Module) -> None:
        super().__init__()
        self.codec = codec_wrapper

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.codec.roundtrip(audio)


class EnCodecMultiPassAttack(BaseAttack):
    def __init__(
        self,
        codec_wrapper: nn.Module,
        num_passes: int,
        *,
        bandwidth: float | None = None,
        sample_rate: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        assert int(num_passes) == num_passes
        self.codec = codec_wrapper
        self.num_passes = int(num_passes)
        assert self.num_passes >= 1
        self.bandwidth = None if bandwidth is None else float(bandwidth)
        self.encodec_attack = None
        if self.bandwidth is not None:
            if sample_rate is None or device is None:
                raise ValueError(
                    "sample_rate and device are required when bandwidth is set"
                )
            self.encodec_attack = EncodecRoundTripAttack(
                sample_rate=sample_rate,
                device=device,
                bandwidth=self.bandwidth,
            )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            audio_rt = audio
            for _ in range(self.num_passes):
                if self.encodec_attack is None:
                    audio_rt = self.codec.roundtrip(audio_rt)
                else:
                    audio_rt = self.encodec_attack(audio_rt)

                if audio_rt.size(-1) > audio.size(-1):
                    audio_rt = audio_rt[..., :audio.size(-1)]
                elif audio_rt.size(-1) < audio.size(-1):
                    pad = audio.size(-1) - audio_rt.size(-1)
                    audio_rt = F.pad(audio_rt, (0, pad))

        return audio_rt


class CodecRoundTripAttackNoQuantization(BaseAttack):
    def __init__(self, codec_wrapper: nn.Module) -> None:
        super().__init__()
        self.codec = codec_wrapper

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.codec.continuous_roundtrip(audio)


class DAC44kHzRoundTripAttack(BaseAttack):
    """RAW-Bench-style resampling through the 44.1 kHz DAC checkpoint."""

    dac_sample_rate = 44_100
    uses_native_method_rate = True

    def __init__(
        self,
        sample_rate: int,
        device: torch.device,
        n_quantizers: int,
    ) -> None:
        super().__init__()

        import dac

        if int(n_quantizers) != n_quantizers or int(n_quantizers) not in {7, 8, 9}:
            raise ValueError("DAC-44.1k n_quantizers must be one of 7, 8, or 9")

        model_path = dac.utils.download(model_type="44khz")
        model = dac.DAC.load(model_path)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        self.sample_rate = int(sample_rate)
        self.n_quantizers = int(n_quantizers)
        self.model = model.to(device)

    @staticmethod
    def _match_length(audio: torch.Tensor, target_length: int) -> torch.Tensor:
        if audio.size(-1) > target_length:
            return audio[..., :target_length]
        if audio.size(-1) < target_length:
            return F.pad(audio, (0, target_length - audio.size(-1)))
        return audio

    def forward_at_sample_rate(
        self,
        audio: torch.Tensor,
        sample_rate: int,
    ) -> torch.Tensor:
        """Apply input rate -> 44.1 kHz -> DAC -> input rate."""
        sample_rate = int(sample_rate)
        input_length = int(audio.size(-1))
        audio_44k = torchaudio.functional.resample(
            audio,
            sample_rate,
            self.dac_sample_rate,
        )
        length_44k = int(audio_44k.size(-1))

        with torch.no_grad():
            x = self.model.preprocess(audio_44k, self.dac_sample_rate)
            z, _, _, _, _ = self.model.encode(
                x,
                n_quantizers=self.n_quantizers,
            )
            audio_rt = self.model.decode(z)

        audio_rt = self._match_length(audio_rt, length_44k)
        audio_rt = torchaudio.functional.resample(
            audio_rt,
            self.dac_sample_rate,
            sample_rate,
        )
        return self._match_length(audio_rt, input_length).clamp(-1.0, 1.0)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.forward_at_sample_rate(audio, self.sample_rate)

class TiCodecRoundTripAttack(BaseAttack):
    """Official pretrained 24 kHz TiCodec reconstruction."""

    ticodec_sample_rate = 24_000
    uses_native_method_rate = True
    checkpoint_repo = "y-ren16/TiCodec"
    checkpoint_filenames = {
        1: "logs_conv_only/logs_convonly_Lib_1g1r_cos_from_head/g_00300000",
        2: "logs_conv_only/logs_convonly_Lib_1g2r_cos_from_head/g_00250000",
        4: "logs_conv_only/logs_convonly_Lib_1g4r_cos_from_head/g_00250000",
    }

    def __init__(
        self,
        sample_rate: int,
        device: torch.device,
        residual_layers: int = 4,
    ) -> None:
        super().__init__()

        from huggingface_hub import hf_hub_download

        from src.vendor.ticodec.academicodec.models.ticodec.env import AttrDict
        from src.vendor.ticodec.academicodec.models.ticodec.models import (
            Encoder,
            Generator,
            Quantizer,
        )

        residual_layers = int(residual_layers)
        if residual_layers not in self.checkpoint_filenames:
            raise ValueError("TiCodec residual_layers must be one of 1, 2, or 4")

        config_path = (
            Path(__file__).resolve().parents[1]
            / "vendor/ticodec/config_24k_320d_conv_1g4r_8g3k1s.json"
        )
        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        config["residul_layer"] = residual_layers
        h = AttrDict(config)

        encoder = Encoder(h)
        quantizer = Quantizer(h)
        generator = Generator(h)
        checkpoint_filename = self.checkpoint_filenames[residual_layers]
        checkpoint_path = hf_hub_download(
            repo_id=self.checkpoint_repo,
            filename=checkpoint_filename,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        encoder.load_state_dict(checkpoint["encoder"])
        quantizer.load_state_dict(checkpoint["quantizer"])
        generator.load_state_dict(checkpoint["generator"])
        # This matches the official VqvaeTester inference setup.
        encoder.remove_weight_norm()
        generator.remove_weight_norm()
        for module in (encoder, quantizer, generator):
            module.eval()
            module.requires_grad_(False)

        self.sample_rate = int(sample_rate)
        self.residual_layers = residual_layers
        self.checkpoint_filename = checkpoint_filename
        self.hop_length = 1
        for ratio in h.upsample_rates:
            self.hop_length *= int(ratio)
        self.encoder = encoder.to(device)
        self.quantizer = quantizer.to(device)
        self.generator = generator.to(device)

    @staticmethod
    def _match_length(audio: torch.Tensor, target_length: int) -> torch.Tensor:
        if audio.size(-1) > target_length:
            return audio[..., :target_length]
        if audio.size(-1) < target_length:
            return F.pad(audio, (0, target_length - audio.size(-1)))
        return audio

    @torch.no_grad()
    def forward_at_sample_rate(
        self,
        audio: torch.Tensor,
        sample_rate: int,
    ) -> torch.Tensor:
        """Apply input rate -> 24 kHz -> TiCodec -> input rate."""
        if audio.ndim != 3 or audio.size(1) != 1:
            raise ValueError(f"TiCodec expects mono [B, 1, T] audio, got {audio.shape}")
        sample_rate = int(sample_rate)
        input_length = int(audio.size(-1))
        audio_24k = torchaudio.functional.resample(
            audio, sample_rate, self.ticodec_sample_rate,
        )
        length_24k = int(audio_24k.size(-1))
        audio_24k = F.pad(audio_24k, (0, -length_24k % self.hop_length))

        batch_size = audio_24k.size(0)
        encoded, global_features = self.encoder(audio_24k)
        _, _, local_tokens, _, global_tokens = self.quantizer(
            encoded, global_features,
        )
        local_tokens = [token.reshape(batch_size, -1) for token in local_tokens]
        local_tokens = torch.stack(local_tokens, dim=-1)
        global_tokens = torch.stack(global_tokens, dim=-1).unsqueeze(1)
        quantized = self.quantizer.embed(local_tokens)
        global_quantized = self.quantizer.embed_gst(global_tokens).squeeze(-1)
        audio_rt = self.generator(quantized, global_quantized)

        audio_rt = self._match_length(audio_rt, length_24k)
        audio_rt = torchaudio.functional.resample(
            audio_rt, self.ticodec_sample_rate, sample_rate,
        )
        return self._match_length(audio_rt, input_length).clamp(-1.0, 1.0)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.forward_at_sample_rate(audio, self.sample_rate)
    
class MP3RoundTripAttack(BaseAttack):
    def __init__(self, sample_rate: int, bitrate: str = "64k") -> None:
        super().__init__()

        bit_rate = int(bitrate[:-1]) * 1000

        self.sample_rate = sample_rate
        self.bitrate = bitrate
        self.effector = AudioEffector(
            format="mp3",
            encoder="libmp3lame",
            codec_config=CodecConfig(bit_rate=bit_rate),
            pad_end=True,
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            chunks = []
            for i in range(audio.size(0)):
                wav = audio[i].transpose(0, 1).cpu()
                wav_mp3 = self.effector.apply(wav, sample_rate=self.sample_rate)
                wav_mp3 = wav_mp3.transpose(0, 1).to(audio.device)
                chunks.append(wav_mp3)

            audio_rt = torch.stack(chunks, dim=0)

        if audio_rt.size(-1) > audio.size(-1):
            audio_rt = audio_rt[..., :audio.size(-1)]
        elif audio_rt.size(-1) < audio.size(-1):
            pad = audio.size(-1) - audio_rt.size(-1)
            audio_rt = F.pad(audio_rt, (0, pad))

        return audio_rt.clamp(-1.0, 1.0)

class AACRoundTripAttack(BaseAttack):
    def __init__(self, sample_rate: int, bitrate: str ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.bitrate = bitrate

        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg first.")

    def _process_one(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: [C, T] on any device
        returns: [C, T_out] float tensor on CPU
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            in_wav = os.path.join(tmpdir, "input.wav")
            aac_file = os.path.join(tmpdir, "compressed.m4a")
            out_wav = os.path.join(tmpdir, "output.wav")

            wav_cpu = wav.detach().cpu()

            # Save input wav
            torchaudio.save(in_wav, wav_cpu, self.sample_rate)

            # Encode to AAC
            encode_cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", in_wav,
                "-c:a", "aac",
                "-b:a", self.bitrate,
                aac_file,
            ]
            subprocess.run(encode_cmd, check=True)

            # Decode back to wav
            decode_cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", aac_file,
                out_wav,
            ]
            subprocess.run(decode_cmd, check=True)

            wav_rt, sr_rt = torchaudio.load(out_wav)
            if sr_rt != self.sample_rate:
                wav_rt = torchaudio.functional.resample(wav_rt, sr_rt, self.sample_rate)

            return wav_rt

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            chunks = []
            for i in range(audio.size(0)):
                wav_rt = self._process_one(audio[i])  # [C, T_rt], CPU
                wav_rt = wav_rt.to(audio.device)
                chunks.append(wav_rt)

            # pad/trim to same original length before stack
            fixed = []
            target_len = audio.size(-1)

            for wav_rt in chunks:
                if wav_rt.size(-1) > target_len:
                    wav_rt = wav_rt[..., :target_len]
                elif wav_rt.size(-1) < target_len:
                    wav_rt = F.pad(wav_rt, (0, target_len - wav_rt.size(-1)))
                fixed.append(wav_rt)

            audio_rt = torch.stack(fixed, dim=0)
        return audio_rt.clamp(-1.0, 1.0)
      
class RandomAttack(BaseAttack):
    def __init__(self, attacks: list[BaseAttack], weights: list[float], names: list[str], chain_k: int = 1) -> None:
        super().__init__()
        assert len(attacks) == len(weights) == len(names)
        assert all(w >= 0 for w in weights)
        assert chain_k >= 1

        self.attacks = nn.ModuleList(attacks)
        self.names = names
        self.chain_k = chain_k
        self.set_weights(weights)
    @property
    def named_attacks(self) -> list[tuple[str, BaseAttack]]:
        return list(zip(self.names, self.attacks))
    
    def get_weights(self) -> list[float]:
        return [float(w) for w in self.weights]

    def set_weights(self, weights: list[float]) -> None:
        total = sum(weights)
        self.weights = [w / total for w in weights]

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        audio: [B, C, T]
        Applies one sampled attack per sample in the batch.
        If chain_k > 1, repeats this procedure so each sample gets
        a chain of independently sampled attacks.
        """
        if audio.ndim < 2:
            raise ValueError(f"Expected batched audio tensor, got shape {tuple(audio.shape)}")

        device = audio.device
        B = audio.size(0)
        out = audio

        weight_tensor = torch.tensor(self.weights, device=device, dtype=torch.float32)

        for _ in range(self.chain_k):
            # sample one attack per sample
            sampled_idx = torch.multinomial(weight_tensor, B, replacement=True)

            # allocate output buffer
            next_out = torch.empty_like(out)

            # apply attacks per subset
            for attack_idx, attack in enumerate(self.attacks):
                mask = sampled_idx == attack_idx
                if not mask.any():
                    continue

                sub_audio = out[mask]              # [B_sub, C, T]
                sub_attacked = attack(sub_audio)   # [B_sub, C, T']
                next_out[mask] = sub_attacked

            out = next_out

        return out

def _build_single_attack(attack_cfg: dict, sample_rate: int, codec_wrapper: nn.Module) -> BaseAttack:
    attack_type = attack_cfg["type"]

    if attack_type == "identity":
        return IdentityAttack()

    if attack_type == "noise":
        snr_db = attack_cfg["snr_db"]
        return NoiseAttack(snr_db=snr_db)

    if attack_type == "pink_noise":
        snr_db = attack_cfg["snr_db"]
        return PinkNoiseAttack(snr_db=snr_db)

    if attack_type == "gain_jitter":
        return GainJitterAttack(
            gain_min=float(attack_cfg["gain_min"]),
            gain_max=float(attack_cfg["gain_max"]),
        )

    if attack_type == "lowpass":
        cutoff_hz = attack_cfg["cutoff_hz"]
        Q = float(attack_cfg["Q"])
        return LowpassAttack(sample_rate=sample_rate, cutoff_hz=cutoff_hz, Q=Q)

    if attack_type == "highpass":
        cutoff_hz = attack_cfg["cutoff_hz"]
        Q = float(attack_cfg["Q"])
        return HighpassAttack(sample_rate=sample_rate, cutoff_hz=cutoff_hz, Q=Q)

    if attack_type == "resample":
        target_sr = int(attack_cfg["target_sr"])
        return ResampleAttack(sample_rate=sample_rate, target_sr=target_sr)

    if attack_type == "clipping":
        threshold = attack_cfg["threshold"]
        return ClippingAttack(threshold=threshold)

    if attack_type == "dropout":
        drop_fraction = attack_cfg["drop_fraction"]
        drop_length = attack_cfg["drop_length"]
        return DropoutAttack(drop_fraction=drop_fraction, drop_length=drop_length)

    if attack_type == "smoothing":
        kernel_size = attack_cfg["kernel_size"]
        return SmoothingAttack(kernel_size=kernel_size)

    if attack_type == "echo":
        delay = attack_cfg["delay"]
        gain = attack_cfg["gain"]
        return EchoAttack(delay=delay, gain=gain)

    if attack_type == "codec_roundtrip":
        return CodecRoundTripAttack(codec_wrapper)

    if attack_type == "codec_roundtrip_multipass":
        num_passes = attack_cfg["num_passes"]
        bandwidth = attack_cfg.get("bandwidth")
        device = (
            next(codec_wrapper.parameters()).device
            if bandwidth is not None
            else None
        )
        return EnCodecMultiPassAttack(
            codec_wrapper,
            num_passes=num_passes,
            bandwidth=None if bandwidth is None else float(bandwidth),
            sample_rate=sample_rate if bandwidth is not None else None,
            device=device,
        )

    if attack_type == "codec_roundtrip_no_quantization":
        return CodecRoundTripAttackNoQuantization(codec_wrapper)
    
    if attack_type == "dac_44khz_roundtrip":
        device = next(codec_wrapper.parameters()).device
        return DAC44kHzRoundTripAttack(
            sample_rate=sample_rate,
            device=device,
            n_quantizers=attack_cfg["n_quantizers"],
        )

    if attack_type == "ticodec_roundtrip":
        device = next(codec_wrapper.parameters()).device
        return TiCodecRoundTripAttack(
            sample_rate=sample_rate,
            device=device,
            residual_layers=int(attack_cfg.get("residual_layers", 4)),
        )
    
    if attack_type == "mp3_roundtrip":
        bitrate = attack_cfg["bitrate"]
        return MP3RoundTripAttack(sample_rate=sample_rate, bitrate=bitrate)
    
    if attack_type == "aac_roundtrip":
        bitrate = attack_cfg["bitrate"]
        return AACRoundTripAttack(sample_rate=sample_rate, bitrate=bitrate)
    
    if attack_type == "encodec_roundtrip":
        device = next(codec_wrapper.parameters()).device
        bandwidth = float(attack_cfg["bandwidth"])
        return EncodecRoundTripAttack(
            sample_rate=sample_rate,
            device=device,
            bandwidth=bandwidth,
        )

    raise ValueError(f"Unknown attack type: '{attack_type}'")


def attack_builder(config: dict, codec_wrapper: nn.Module) -> BaseAttack:
    attack_cfg = config["attack"]
    attack_type = attack_cfg["type"]
    sample_rate = int(config["data"]["sample_rate"])

    if attack_type == "random":
        entries = attack_cfg["attacks"]
        attacks, weights, names = [], [], []
        seen: defaultdict[str, int] = defaultdict(int)
        for entry in entries:
            t = entry["type"]
            seen[t] += 1
            name = t if seen[t] == 1 else f"{t}_{seen[t]}"
            attacks.append(_build_single_attack(entry, sample_rate, codec_wrapper))
            weights.append(float(entry["weight"]))
            names.append(name)
        chain_k = int(attack_cfg["chain_k"])
        return RandomAttack(attacks=attacks, weights=weights, names=names, chain_k=chain_k)

    return _build_single_attack(attack_cfg, sample_rate, codec_wrapper)
