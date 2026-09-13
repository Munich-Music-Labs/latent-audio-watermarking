import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import torch
import yaml
from torch.utils.data import DataLoader, Subset


from src.metrics import (
    bit_accuracy_from_logits,
    bit_error_rate_from_logits,
    delta_norm,
    full_message_accuracy_from_logits,
)
from src.training.curriculum import CurriculumConfig, CurriculumStage, CurriculumState
from src.training.loss_policy import LossWeights
from src.attacks.attack import RandomAttack

EXPERIMENTS_ROOT = "experiments"

def build_scheduler(
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=10,
        min_lr=1e-5,
    )


def reset_optimizer_state(optimizer: torch.optim.Optimizer, lr: float) -> None:
    optimizer.state.clear()
    for group in optimizer.param_groups:
        group["lr"] = lr
        group["initial_lr"] = lr


def _fmt_stats_compact(stats: dict) -> str:
    fields = [
        ("loss_total", "total"),
        ("loss_msg_bce", "msg_bce"),
        ("loss_audio_mel", "audio_mel"),
        ("loss_audio_mask", "audio_mask"),
        ("loss_audio_tf_loudness", "audio_tf_loudness"),
        ("loss_delta_l2", "delta_l2"),
        ("bit_acc", "acc"),
        ("ber", "ber"),
        ("full_msg_acc", "full"),
        ("delta_norm", "dnorm"),
    ]
    return ",".join(
        f"{label}={stats[key]:.4f}"
        for key, label in fields
        if key in stats
    )


def _log_epoch(
    *,
    epoch: int,
    total_epochs: int,
    stage_before: CurriculumStage,
    stage_after: CurriculumStage,
    attack_enabled: bool,
    using_bootstrap_subset: bool,
    transitioned: bool,
    train_stats: dict,
    clean_val_stats: dict,
    attacked_val_stats: dict | None,
    adaptive_attack_update: dict | None,
    per_attack_val_stats: dict | None,
) -> None:
    transition = f"{stage_before.value}->{stage_after.value}" if transitioned else "none"
    data_mode = "bootstrap_subset" if using_bootstrap_subset else "full_train"
    message = (
        f"Epoch {epoch:>3d}/{total_epochs} | "
        f"stage={stage_before.value} attack={'on' if attack_enabled else 'off'} "
        f"data={data_mode} transition={transition} | "
        f"train({_fmt_stats_compact(train_stats)}) | "
        f"val_clean({_fmt_stats_compact(clean_val_stats)})"
    )

    if attacked_val_stats is None:
        message += " | val_attacked=inactive"
    else:
        message += f" | val_attacked({_fmt_stats_compact(attacked_val_stats)})"

    if per_attack_val_stats is not None:
        for name, stats in per_attack_val_stats.items():
            fields = [
                ("bit_acc", "acc"),
                ("ber", "ber"),
                ("full_msg_acc", "full"),
                ("loss_total", "total"),
            ]
            values = ",".join(
                f"{label}={stats[key]:.4f}"
                for key, label in fields
                if key in stats
            )
            message += f" | val_{name}({values})"

    print(message)

    if adaptive_attack_update is not None:
        parts = [
            f"{name}: old={old:.6f}, target={target:.6f}, new={new:.6f}"
            for name, old, target, new in zip(
                adaptive_attack_update["names"],
                adaptive_attack_update["old_weights"],
                adaptive_attack_update["target_weights"],
                adaptive_attack_update["new_weights"],
            )
        ]
        print(f"[adaptive_attack_weights] epoch={epoch} | " + " | ".join(parts))


@dataclass(frozen=True)
class CurriculumTrainerConfig:
    epochs: int
    save_every: int
    per_attack_val_every: int


class CurriculumTrainer:
    def __init__(
        self,
        system: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader,
        val_loader,
        device: torch.device,
        config: dict,
        trainer_config: CurriculumTrainerConfig,
        curriculum_config: CurriculumConfig,
        scheduler,
    ) -> None:
        self.system = system
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.tr_cfg = trainer_config
        self.cur_cfg = curriculum_config

        self.experiment_dir, self.checkpoint_dir = self._prepare_experiment_dir()
        self._save_config_snapshot()

        self.scheduler = scheduler
        self.bootstrap_loader = self._build_bootstrap_loader()
        self.state = CurriculumState(
            stage=CurriculumStage.BOOTSTRAP,
            stage_start_epoch=1,
            transitions_count=0,
        )
        self._best_val_acc = -1.0
        self._best_epoch = -1
        self._best_weighted_attack_score = -1.0
        self._best_weighted_attack_epoch = -1
        self._best_refinement_attacked_val_loss = float("inf")
        self._refinement_epochs_without_improvement = 0

    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------

    def _prepare_experiment_dir(self) -> tuple[str, str]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_dir = os.path.join(EXPERIMENTS_ROOT, f"{self.config['experiment']['name']}__{timestamp}")
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=False)
        return experiment_dir, checkpoint_dir

    def _save_config_snapshot(self) -> None:
        with open(os.path.join(self.experiment_dir, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(self.config, f, sort_keys=False)

    def _build_bootstrap_loader(self) -> DataLoader:
        base = self.train_loader
        subset_size = min(self.cur_cfg.bootstrap_subset_size, len(base.dataset))
        if subset_size <= 0:
            raise ValueError("Curriculum bootstrap_subset_size must be positive")

        g = torch.Generator().manual_seed(self.cur_cfg.bootstrap_subset_seed)
        indices = torch.randperm(len(base.dataset), generator=g).tolist()[:subset_size]

        return DataLoader(
            Subset(base.dataset, indices),
            batch_size=base.batch_size,
            shuffle=True,
            num_workers=base.num_workers,
            pin_memory=base.pin_memory,
            drop_last=base.drop_last,
            persistent_workers=base.persistent_workers,
            prefetch_factor=base.prefetch_factor,
        )

    # -------------------------------------------------------------------------
    # Stage helpers
    # -------------------------------------------------------------------------

    def _stage_config(self) -> tuple[LossWeights, bool, DataLoader]:
        stage = self.state.stage
        weights_map = {
            CurriculumStage.BOOTSTRAP:      self.cur_cfg.weights_bootstrap,
            CurriculumStage.GENERALIZATION: self.cur_cfg.weights_generalization,
            CurriculumStage.ROBUSTNESS:     self.cur_cfg.weights_robustness,
            CurriculumStage.REFINEMENT:     self.cur_cfg.weights_refinement,
        }
        if stage not in weights_map:
            raise ValueError(f"Unknown stage: {stage}")
        attack_enabled = stage in (CurriculumStage.ROBUSTNESS, CurriculumStage.REFINEMENT)
        loader = self.bootstrap_loader if stage == CurriculumStage.BOOTSTRAP else self.train_loader
        return weights_map[stage], attack_enabled, loader

    def _maybe_reset_optimizer_on_stage_enter(self, stage: CurriculumStage) -> bool:
        if stage not in self.cur_cfg.reset_optimizer_on_stage_enter:
            return False

        lr = float(self.config["train"]["lr"])
        reset_optimizer_state(self.optimizer, lr)

        print(f"[optim] stage transition -> {stage.value}")
        print("[optim] optimizer state reset")
        print(f"[optim] lr restored to {lr}")

        if self.scheduler is not None:
            self.scheduler = build_scheduler(self.optimizer)
            print("[optim] ReduceLROnPlateau reset")

        return True
    
    def _maybe_update_attack_weights(self, per_attack_val_stats: dict[str, dict]) -> dict | None:
        if not isinstance(self.system.attack, RandomAttack):
            raise TypeError("Adaptive attack weighting requires self.system.attack to be RandomAttack")

        adaptive_cfg = self.config["attack"]["adaptive"]

        if not adaptive_cfg["enabled"]:
            return

        stage_order = [
            CurriculumStage.BOOTSTRAP,
            CurriculumStage.GENERALIZATION,
            CurriculumStage.ROBUSTNESS,
            CurriculumStage.REFINEMENT,
        ]
        start_stage = CurriculumStage(adaptive_cfg["start_stage"])
        if stage_order.index(self.state.stage) < stage_order.index(start_stage):
            return

        ema = float(adaptive_cfg["ema"])
        temperature = float(adaptive_cfg["temperature"])
        eps = float(adaptive_cfg["eps"])

        old_weights = self.system.attack.get_weights()

        raw_scores = []
        for name in self.system.attack.names:
            stats = per_attack_val_stats[name]
            bit_acc = float(stats["bit_acc"])

            difficulty = (1.0 - bit_acc) + eps
            difficulty = difficulty ** temperature
            raw_scores.append(difficulty)

        total_difficulty = sum(raw_scores)
        if total_difficulty <= 0.0:
            raise RuntimeError("Adaptive attack weighting failed")

        target_weights = [d / total_difficulty for d in raw_scores]

        new_weights = [
            ema * old + (1.0 - ema) * target
            for old, target in zip(old_weights, target_weights)
        ]

        self.system.attack.set_weights(new_weights)

        return {
            "names": list(self.system.attack.names),
            "old_weights": old_weights,
            "target_weights": target_weights,
            "new_weights": self.system.attack.get_weights(),
        }

    def _should_stop_early(
        self,
        stage: CurriculumStage,
        attacked_val_stats: dict | None,
    ) -> bool:
        if stage != CurriculumStage.REFINEMENT:
            return False

        loss = float(attacked_val_stats["loss_total"])
        if loss < self._best_refinement_attacked_val_loss:
            self._best_refinement_attacked_val_loss = loss
            self._refinement_epochs_without_improvement = 0
            return False

        self._refinement_epochs_without_improvement += 1
        patience = self.cur_cfg.refinement_early_stopping_patience
        if self._refinement_epochs_without_improvement < patience:
            return False

        print(
            "[early_stopping] refinement attacked validation loss did not improve "
            f"for {patience} epochs; best={self._best_refinement_attacked_val_loss:.6f}"
        )
        return True

    # -------------------------------------------------------------------------
    # Train loop
    # -------------------------------------------------------------------------

    def train(self) -> None:
        for epoch in range(1, self.tr_cfg.epochs + 1):
            stage_before = self.state.stage
            weights, attack_enabled, train_loader = self._stage_config()

            train_stats = self._run_epoch(train_loader, weights, attack_enabled, do_backward=True)
            clean_val_stats = self._run_epoch(
                self.val_loader,
                weights,
                attack_enabled=False,
                do_backward=False,
            )

            attacked_val_stats, per_attack_val_stats, adaptive_attack_update = None, None, None
            weighted_attack_score = None
            if attack_enabled:
                attacked_val_stats = self._run_epoch(self.val_loader, weights, attack_enabled=True, do_backward=False)
                if epoch % self.tr_cfg.per_attack_val_every == 0:
                    per_attack_val_stats = self._run_val_per_attack(weights)
                    weighted_attack_score = self._weighted_attack_score(per_attack_val_stats)
                    adaptive_attack_update = self._maybe_update_attack_weights(per_attack_val_stats)

            transitioned = self.state.maybe_transition(
                epoch,
                self.cur_cfg,
                clean_val_stats,
                attacked_val_stats,
                per_attack_val_stats,
            )
            optimizer_reset = False
            if transitioned:
                new_stage = self.state.stage
                optimizer_reset = self._maybe_reset_optimizer_on_stage_enter(new_stage)
                self._save_checkpoint(
                    epoch,
                    tag=f"start_of_{new_stage.value}",
                    stage_override=new_stage.value,
                )

            _log_epoch(
                epoch=epoch,
                total_epochs=self.tr_cfg.epochs,
                stage_before=stage_before,
                stage_after=self.state.stage,
                attack_enabled=attack_enabled,
                using_bootstrap_subset=(train_loader is self.bootstrap_loader),
                transitioned=transitioned,
                train_stats=train_stats,
                clean_val_stats=clean_val_stats,
                attacked_val_stats=attacked_val_stats,
                per_attack_val_stats=per_attack_val_stats,
                adaptive_attack_update=adaptive_attack_update,
            )



            if epoch % self.tr_cfg.save_every == 0:
                self._save_checkpoint(epoch)
            
            if stage_before in (CurriculumStage.ROBUSTNESS, CurriculumStage.REFINEMENT):
                best_metric = attacked_val_stats["bit_acc"] if attacked_val_stats is not None else clean_val_stats["bit_acc"]
                if best_metric > self._best_val_acc:
                    self._best_val_acc = best_metric
                    self._best_epoch = epoch
                    self._save_checkpoint(epoch, tag="best")

            if weighted_attack_score is not None:
                if weighted_attack_score > self._best_weighted_attack_score:
                    self._best_weighted_attack_score = weighted_attack_score
                    self._best_weighted_attack_epoch = epoch
                    self._save_checkpoint(epoch, tag="best_weighted_attacks")

            if self.scheduler is not None and not optimizer_reset:
                metric = attacked_val_stats["bit_acc"] if attacked_val_stats is not None else clean_val_stats["bit_acc"]
                self.scheduler.step(metric)

            if self._should_stop_early(stage_before, attacked_val_stats):
                break
    # -------------------------------------------------------------------------
    # Epoch runners
    # -------------------------------------------------------------------------

    def _run_epoch(
        self,
        loader,
        weights: LossWeights,
        attack_enabled: bool,
        do_backward: bool,
    ) -> dict:
        self.system.train() if do_backward else self.system.eval()

        sums = defaultdict(float)
        n = 0

        with torch.enable_grad() if do_backward else torch.no_grad():
            for batch in loader:
                audio = batch.to(self.device)
                outputs = self.system(audio=audio, message_bits=None, attack_enabled=attack_enabled)
                loss_out = weights.evaluate(outputs=outputs, config=self.config)
                terms = loss_out.terms
                loss_total = loss_out.total

                if do_backward:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss_total.backward()
                    self.optimizer.step()

                logits = outputs["logits"].detach()
                bits = outputs["message_bits"].detach()
                delta = outputs["delta_full"].detach()

                sums["loss_total"] += float(loss_total.detach().item())

                for name, value in terms.items():
                    sums[name] += float(value.detach().item())
                sums["bit_acc"]      += bit_accuracy_from_logits(logits, bits)
                sums["ber"]          += bit_error_rate_from_logits(logits, bits)
                sums["full_msg_acc"] += full_message_accuracy_from_logits(logits, bits)
                sums["delta_norm"]   += delta_norm(delta)

                n += 1

        if n == 0:
            raise RuntimeError("Loader produced zero batches")

        return {k: v / n for k, v in sums.items()}

    def _run_val_per_attack(self, weights: LossWeights) -> dict[str, dict]:
        if not isinstance(self.system.attack, RandomAttack):
            raise ValueError("Attacks should be of class RandomAttack")

        original_attack = self.system.attack
        results = {}
        try:
            for name, attack in original_attack.named_attacks:
                self.system.attack = attack
                results[name] = self._run_epoch(self.val_loader, weights,attack_enabled=True, do_backward=False)
        finally:
            self.system.attack = original_attack
        return results

    def _weighted_attack_score(self, per_attack_val_stats: dict[str, dict]) -> float:
        if not isinstance(self.system.attack, RandomAttack):
            raise ValueError("Attacks should be of class RandomAttack")

        names = list(self.system.attack.names)
        attack_weights = self.system.attack.get_weights()
        if len(attack_weights) != len(names):
            raise RuntimeError("Attack names and weights have different lengths")

        weighted_sum = 0.0
        total_weight = 0.0
        for name, weight in zip(names, attack_weights):
            if name not in per_attack_val_stats:
                raise KeyError(f"Missing per-attack validation stats for attack '{name}'")
            stats = per_attack_val_stats[name]
            if "bit_acc" not in stats:
                raise KeyError(f"Missing bit_acc in per-attack validation stats for attack '{name}'")

            w = float(weight)
            weighted_sum += w * float(stats["bit_acc"])
            total_weight += w

        if total_weight <= 0.0:
            raise RuntimeError("Weighted attack score requires positive total attack weight")

        return weighted_sum / total_weight

    # -------------------------------------------------------------------------
    # Checkpointing
    # -------------------------------------------------------------------------

    def _save_checkpoint(
        self,
        epoch: int,
        tag: str | None = None,
        stage_override: str | None = None,
    ) -> None:
        if tag == "best":
            filename = "best.pt"
        elif tag == "best_weighted_attacks":
            filename = "best_weighted_attacks.pt"
        elif tag is not None:
            filename = f"epoch_{epoch}__{tag}.pt"
        else:
            filename = f"epoch_{epoch}.pt"

        ckpt_path = os.path.join(self.checkpoint_dir, filename)
        ckpt = {
            "epoch": epoch,
            "stage": stage_override if stage_override is not None else self.state.stage.value,
            "stage_start_epoch": self.state.stage_start_epoch,
            "transitions_count": self.state.transitions_count,
            "best_val_acc": self._best_val_acc,
            "best_epoch": self._best_epoch,
            "best_weighted_attack_score": self._best_weighted_attack_score,
            "best_weighted_attack_epoch": self._best_weighted_attack_epoch,
            "embedder": self.system.embedder.state_dict(),
            "extractor": self.system.extractor.state_dict(),
            "config": self.config,
        }
        if isinstance(self.system.attack, RandomAttack):
            ckpt["attack_weights"] = self.system.attack.get_weights()

        torch.save(ckpt, ckpt_path)
        print(f"[checkpoint] saved: {ckpt_path}")
