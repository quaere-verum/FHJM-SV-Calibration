"""Versioned numerical regimes shared by calibration and transform studies."""

from __future__ import annotations

import numpy as np

from .model import Schedule, StructuralParameters


def scenario(name: str) -> tuple[StructuralParameters, Schedule]:
    if name == "paper_moderate":
        return StructuralParameters(0.06, 0.45, 0.65, 1.0, 1.0), Schedule(
            np.asarray([0.012]),
            np.asarray([-0.05]),
            np.asarray([0.18]),
            np.asarray([]),
        )
    if name == "negative_skew":
        return StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0), Schedule(
            np.asarray([0.012]),
            np.asarray([-0.20]),
            np.asarray([0.30]),
            np.asarray([]),
        )
    if name == "state_dependence_stress":
        return StructuralParameters(0.025, 0.10, 0.25, 1.0, 1.0), Schedule(
            np.asarray([0.018]),
            np.asarray([-0.30]),
            np.asarray([0.35]),
            np.asarray([]),
        )
    if name == "broad_logvol_stress":
        return StructuralParameters(0.04, 0.08, 0.18, 1.0, 1.0), Schedule(
            np.asarray([0.014]),
            np.asarray([-0.38]),
            np.asarray([0.55]),
            np.asarray([]),
        )
    if name == "multi_bucket":
        return StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0), Schedule(
            np.asarray([0.0105, 0.0135]),
            np.asarray([-0.10, -0.22]),
            np.asarray([0.18, 0.30]),
            np.asarray([3.0]),
        )
    raise ValueError(name)
