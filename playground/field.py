"""Multiscale view of a single measured prefix. Coordinates never leave the activation basis."""

from dataclasses import dataclass, field

import numpy as np

from .behavior import Plan
from .domain import Unit, uid

BLOCK = 64


@dataclass
class Study:
    plan: Plan
    rival: int
    basis: str
    values: dict
    effects: dict
    study_id: str = field(default_factory=uid)
    recommended: str | None = None
    question: str = ""
    max_gain: float = 1.5

    def overview(self):
        """Return one true extremum per block, MLP then OV. No interpolation."""
        rows = []
        for layer in range(24):
            peaks = []
            for kind in ("mlp", "full" if layer % 4 == 3 else "linear"):
                k = layer, kind
                x = self.values[k]
                v = self.effects[k]
                if x.shape != v.shape or v.size != (6144 if kind == "mlp" else 2048):
                    raise ValueError("Unexpected projection shape.")
                p = np.abs(v.reshape(-1, BLOCK)).argmax(axis=1) + np.arange(0, v.size, BLOCK)
                peaks.extend([int(i), float(v[i]), float(x[i])] for i in p)
            rows.append(peaks)
        return {"study_id": self.study_id, "basis": self.basis, "block": BLOCK, "rows": rows}

    def region(self, unit: Unit, atlas):
        k = unit.layer, unit.kind
        start = unit.channel // BLOCK * BLOCK
        scores = self.effects[k]
        activations = self.values[k]
        cells = []
        for i in range(start, start + BLOCK):
            value = float(activations[i])
            cells.append([i, float(scores[i]), value])
        return {
            "study_id": self.study_id,
            "step": self.plan.step,
            "cells": cells,
            "label": atlas.live(unit, float(activations[unit.channel])) if atlas else None,
        }
