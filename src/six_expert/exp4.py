"""Small independent EXP4 implementation used only by R1 and R2."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence


@dataclass
class EXP4Selection:
    actions: Sequence[str]
    selected_action: str
    probabilities: Dict[str, float]
    expert_weights: Dict[str, float]
    expert_advice: Dict[str, Dict[str, float]]


class ResearchEXP4:
    """EXP4 whose expert registry is permanently limited to R1 and R2."""

    EXPERT_IDS = ("R1", "R2")

    def __init__(
        self,
        gamma: float = 0.20,
        eta: Optional[float] = None,
        seed: int = 0,
        priors: Optional[Mapping[str, float]] = None,
    ):
        if not 0.0 < float(gamma) <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if eta is not None and float(eta) <= 0.0:
            raise ValueError("eta must be positive")
        supplied = dict(priors or {"R1": 0.55, "R2": 0.45})
        if set(supplied) != set(self.EXPERT_IDS):
            raise ValueError("Research EXP4 accepts exactly R1 and R2")
        total = sum(max(0.0, float(supplied[key])) for key in self.EXPERT_IDS)
        if total <= 0.0:
            raise ValueError("At least one EXP4 prior must be positive")
        self.gamma = float(gamma)
        self.eta = None if eta is None else float(eta)
        self.random = random.Random(int(seed))
        self.log_weights = {
            key: math.log(max(float(supplied[key]) / total, 1e-300))
            for key in self.EXPERT_IDS
        }

    @staticmethod
    def _distribution(
        actions: Sequence[str], scores: Mapping[str, float]
    ) -> Dict[str, float]:
        values = {
            action: max(0.0, float(scores.get(action, 0.0))) for action in actions
        }
        total = sum(values.values())
        if total <= 0.0:
            return {action: 1.0 / len(actions) for action in actions}
        return {action: values[action] / total for action in actions}

    def weights(self) -> Dict[str, float]:
        maximum = max(self.log_weights.values())
        values = {
            key: math.exp(self.log_weights[key] - maximum) for key in self.EXPERT_IDS
        }
        total = sum(values.values())
        return {key: values[key] / total for key in self.EXPERT_IDS}

    def select(
        self,
        actions: Sequence[str],
        expert_scores: Mapping[str, Mapping[str, float]],
    ) -> EXP4Selection:
        available = list(dict.fromkeys(str(action) for action in actions))
        if not available:
            raise ValueError("EXP4 cannot select from an empty frontier")
        if set(expert_scores) != set(self.EXPERT_IDS):
            raise ValueError("Research EXP4 advice must contain exactly R1 and R2")
        advice = {
            key: self._distribution(available, expert_scores[key])
            for key in self.EXPERT_IDS
        }
        weights = self.weights()
        probabilities = {}
        for action in available:
            mixture = sum(
                weights[key] * advice[key][action] for key in self.EXPERT_IDS
            )
            probabilities[action] = (
                (1.0 - self.gamma) * mixture + self.gamma / len(available)
            )
        total = sum(probabilities.values())
        probabilities = {key: value / total for key, value in probabilities.items()}

        threshold = self.random.random()
        cumulative = 0.0
        selected = available[-1]
        for action in available:
            cumulative += probabilities[action]
            if threshold <= cumulative:
                selected = action
                break
        return EXP4Selection(
            actions=available,
            selected_action=selected,
            probabilities=probabilities,
            expert_weights=weights,
            expert_advice=advice,
        )

    def update(self, selection: EXP4Selection, reward: float) -> Dict[str, float]:
        bounded_reward = max(0.0, min(1.0, float(reward)))
        selected_probability = selection.probabilities[selection.selected_action]
        rate = self.eta or self.gamma / max(1, len(selection.actions))
        importance_reward = bounded_reward / selected_probability
        for key in self.EXPERT_IDS:
            estimate = (
                selection.expert_advice[key][selection.selected_action]
                * importance_reward
            )
            self.log_weights[key] += rate * estimate
        maximum = max(self.log_weights.values())
        self.log_weights = {
            key: value - maximum for key, value in self.log_weights.items()
        }
        return self.weights()
