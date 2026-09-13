from dataclasses import dataclass
from enum import Enum

from src.training.loss_policy import LossWeights


class CurriculumStage(str, Enum):
    BOOTSTRAP = "bootstrap"
    GENERALIZATION = "generalization"
    ROBUSTNESS = "robustness"
    REFINEMENT = "refinement"


@dataclass(frozen=True)
class CurriculumConfig:
    bootstrap_subset_size: int
    bootstrap_subset_seed: int
    bootstrap_threshold_clean_bit_acc: float
    generalization_threshold_clean_bit_acc: float
    robustness_threshold_worst_attack_bit_acc: float
    refinement_early_stopping_patience: int
    weights_bootstrap: LossWeights
    weights_generalization: LossWeights
    weights_robustness: LossWeights
    weights_refinement: LossWeights
    reset_optimizer_on_stage_enter: tuple[CurriculumStage, ...] = ()

    @staticmethod
    def from_config(config: dict) -> "CurriculumConfig":
        c = config["train"]["curriculum"]
        return CurriculumConfig(
            bootstrap_subset_size=int(c["bootstrap_subset_size"]),
            bootstrap_subset_seed=int(c["bootstrap_subset_seed"]),
            bootstrap_threshold_clean_bit_acc=float(c["bootstrap_threshold_clean_bit_acc"]),
            generalization_threshold_clean_bit_acc=float(c["generalization_threshold_clean_bit_acc"]),
            robustness_threshold_worst_attack_bit_acc=float(c["robustness_threshold_worst_attack_bit_acc"]),
            refinement_early_stopping_patience=int(c["refinement_early_stopping_patience"]),
            weights_bootstrap=LossWeights.from_config(c["weights_bootstrap"]),
            weights_generalization=LossWeights.from_config(c["weights_generalization"]),
            weights_robustness=LossWeights.from_config(c["weights_robustness"]),
            weights_refinement=LossWeights.from_config(c["weights_refinement"]),
            reset_optimizer_on_stage_enter=tuple(
                CurriculumStage(value)
                for value in c.get("reset_optimizer_on_stage_enter", [])
            ),
        )


@dataclass
class CurriculumState:
    stage: CurriculumStage
    stage_start_epoch: int
    transitions_count: int

    def maybe_transition(
        self,
        epoch: int,
        cfg: CurriculumConfig,
        clean_val_stats: dict,
        attacked_val_stats: dict | None,
        per_attack_val_stats: dict[str, dict] | None = None,
    ) -> bool:
        next_stage = self._next_stage(
            cfg,
            clean_val_stats,
            attacked_val_stats,
            per_attack_val_stats,
        )

        if next_stage is None:
            return False

        self.stage = next_stage
        self.stage_start_epoch = epoch + 1
        self.transitions_count += 1
        return True

    def _next_stage(
        self,
        cfg: CurriculumConfig,
        clean_val_stats: dict,
        attacked_val_stats: dict | None,
        per_attack_val_stats: dict[str, dict] | None,
    ) -> CurriculumStage | None:
        stage = self.stage

        if stage == CurriculumStage.BOOTSTRAP:
            if clean_val_stats["bit_acc"] >= cfg.bootstrap_threshold_clean_bit_acc:
                return CurriculumStage.GENERALIZATION

        elif stage == CurriculumStage.GENERALIZATION:
            if clean_val_stats["bit_acc"] >= cfg.generalization_threshold_clean_bit_acc:
                return CurriculumStage.ROBUSTNESS

        elif stage == CurriculumStage.ROBUSTNESS:
            if attacked_val_stats is None:
                raise RuntimeError("Attacked validation stats missing in ROBUSTNESS stage")
            if per_attack_val_stats and min(
                float(stats["bit_acc"]) for stats in per_attack_val_stats.values()
            ) >= cfg.robustness_threshold_worst_attack_bit_acc:
                return CurriculumStage.REFINEMENT

        elif stage == CurriculumStage.REFINEMENT:
            return None

        else:
            raise ValueError(f"Unknown stage: {stage}")

        return None
