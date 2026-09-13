from __future__ import annotations

from dataclasses import dataclass

import torch

from src.training.losses import (
  crop_to_common_length, 
  message_bce_loss, 
  audio_mel_loss,
  audio_mask_loss,
  audio_tf_loudness_loss,
  delta_l2_loss
)


@dataclass
class LossOutput:
    total: torch.Tensor
    terms: dict[str, torch.Tensor]


@dataclass(frozen=True)
class LossWeights:
    msg_bce: float
    audio_mel: float
    audio_mask: float
    audio_tf_loudness: float
    delta_l2: float

    @classmethod
    def from_config(cls, weights_cfg: dict) -> LossWeights:
        return cls(
            msg_bce=float(weights_cfg["msg_bce"]),
            audio_mel=float(weights_cfg["audio_mel"]),
            audio_mask=float(weights_cfg["audio_mask"]),
            audio_tf_loudness=float(weights_cfg.get("audio_tf_loudness", 0.0)),
            delta_l2=float(weights_cfg["delta_l2"]),
        )

    def evaluate(self, outputs: dict, config: dict) -> LossOutput:
        audio_in = outputs["audio_in"]
        audio_w = outputs["audio_watermarked"]
        logits = outputs["logits"]
        bits = outputs["message_bits"]
        delta = outputs["delta_full"]

        audio_loss_cfg = config["loss"]["audio_loss"]
        sample_rate = int(config["data"]["sample_rate"])

        audio_in, audio_w = crop_to_common_length(audio_in, audio_w)
        x_wave = audio_in.squeeze(1)
        y_wave = audio_w.squeeze(1)

        zero = audio_in.new_zeros(())

        if self.msg_bce != 0.0:
            loss_msg_bce = message_bce_loss(logits, bits)
        else:
            loss_msg_bce = zero

        if self.audio_mel != 0.0:
            loss_audio_mel = audio_mel_loss(x_wave, y_wave, sample_rate, audio_loss_cfg)
        else:
            loss_audio_mel = zero

        if self.audio_mask != 0.0:
            loss_audio_mask = audio_mask_loss(x_wave, y_wave, audio_loss_cfg)
        else:
            loss_audio_mask = zero

        if self.audio_tf_loudness != 0.0:
            loss_audio_tf_loudness = audio_tf_loudness_loss(x_wave, y_wave, sample_rate, audio_loss_cfg)
        else:
            loss_audio_tf_loudness = zero

        if self.delta_l2 != 0.0:
            loss_delta_l2 = delta_l2_loss(delta)
        else:
            loss_delta_l2 = zero

        total = (
            self.msg_bce * loss_msg_bce
            + self.audio_mel * loss_audio_mel
            + self.audio_mask * loss_audio_mask
            + self.audio_tf_loudness * loss_audio_tf_loudness
            + self.delta_l2 * loss_delta_l2
        )

        terms = {
            "loss_msg_bce": loss_msg_bce,
            "loss_audio_mel": loss_audio_mel,
            "loss_audio_mask": loss_audio_mask,
            "loss_audio_tf_loudness": loss_audio_tf_loudness,
            "loss_delta_l2": loss_delta_l2,
        }

        return LossOutput(total=total, terms=terms)
