"""Difference metrics between the Flax port and a reference on the same inputs."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ParityReport:
    """How far two sets of SimCC logits are apart."""

    max_abs_diff: float
    max_relative_diff: float
    reference_range: tuple[float, float]
    bin_agreement: float

    def lines(self) -> list[str]:
        low, high = self.reference_range
        return [
            f"reference logit range             [{low:.2f}, {high:.2f}]",
            f"max abs diff                      {self.max_abs_diff:.3e}",
            f"max abs diff / reference range    {self.max_relative_diff:.3e}",
            f"keypoint axes with the same bin   {self.bin_agreement:.1%}",
        ]


def compare(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> ParityReport:
    """Compare two output dicts holding ``simcc_x`` and ``simcc_y``."""
    worst = 0.0
    low, high = np.inf, -np.inf
    same: list[np.ndarray[Any, Any]] = []
    for key in ("simcc_x", "simcc_y"):
        ref = np.asarray(reference[key], np.float64)
        cand = np.asarray(candidate[key], np.float64)
        if ref.shape != cand.shape:
            raise ValueError(f"{key} shapes differ: {ref.shape} and {cand.shape}")
        worst = max(worst, float(np.abs(ref - cand).max()))
        low, high = min(low, float(ref.min())), max(high, float(ref.max()))
        same.append(ref.argmax(axis=-1) == cand.argmax(axis=-1))
    return ParityReport(
        max_abs_diff=worst,
        max_relative_diff=worst / (high - low),
        reference_range=(low, high),
        bin_agreement=float(np.concatenate([s.ravel() for s in same]).mean()),
    )
