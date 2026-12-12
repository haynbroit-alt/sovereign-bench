"""Abstention accounting: never turn a bad result into a victory.

A verifier that may abstain (INCONNU / UNKNOWN) must report three numbers
separately: sensitivity, strict specificity, and the false-accept rate with
its Wilson upper bound. Zero observed failures on n trials does not prove a
zero failure rate; it bounds it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def wilson_upper(successes: int, n: int, z: float = 1.959964) -> float:
    """Upper bound of the Wilson score interval for a proportion."""
    if n <= 0:
        return 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return min(1.0, centre + margin)


def trials_needed_for_bound(bound: float) -> int:
    """Zero-failure trials needed so the rule-of-three bound reaches `bound`."""
    if not 0 < bound < 1:
        raise ValueError("bound must be in (0, 1)")
    return math.ceil(3.0 / bound)


@dataclass
class VerdictCounts:
    """Ternary verdicts on labelled cases. Abstention is never a success."""

    mutant_flagged: int = 0      # discordant correctly flagged
    mutant_missed: int = 0       # discordant wrongly accepted (false quitus)
    mutant_abstained: int = 0
    control_accepted: int = 0
    control_flagged: int = 0     # authentic wrongly flagged (false discordant)
    control_abstained: int = 0

    @property
    def mutants(self) -> int:
        return self.mutant_flagged + self.mutant_missed + self.mutant_abstained

    @property
    def controls(self) -> int:
        return self.control_accepted + self.control_flagged + self.control_abstained

    @property
    def sensitivity(self) -> float:
        return self.mutant_flagged / self.mutants if self.mutants else 0.0

    @property
    def strict_specificity(self) -> float:
        return self.control_accepted / self.controls if self.controls else 0.0

    @property
    def balanced_accuracy(self) -> float:
        return (self.sensitivity + self.strict_specificity) / 2

    @property
    def abstention_rate(self) -> float:
        total = self.mutants + self.controls
        abstained = self.mutant_abstained + self.control_abstained
        return abstained / total if total else 0.0

    @property
    def false_quitus_upper(self) -> float:
        """Wilson upper bound of the false-accept rate on mutants."""
        return wilson_upper(self.mutant_missed, self.mutants)

    @property
    def false_discordant_upper(self) -> float:
        """Wilson upper bound of the false-flag rate on controls."""
        return wilson_upper(self.control_flagged, self.controls)

    def meets(self, *, max_false_discordant_upper: float,
              max_abstention: float) -> bool:
        """Pre-registered gate. Failing it is a result, not a rounding error."""
        return (self.false_discordant_upper <= max_false_discordant_upper
                and self.abstention_rate <= max_abstention)
