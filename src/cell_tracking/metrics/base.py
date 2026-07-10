"""The `Metric` interface every scoring stage implements."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from cell_tracking.registry import Registry
from cell_tracking.types import TrackingGraph


class Metric(ABC):
    """Scores a predicted `TrackingGraph` against ground truth.

    Implementations range from a dependency-free proxy F1 score to the field's
    standard panels (traccuracy's CHOTA, the CTC SEG/TRA/DET metrics).
    """

    @abstractmethod
    def score(
        self, predicted: TrackingGraph, ground_truth: TrackingGraph, *, scale_zyx: np.ndarray
    ) -> dict[str, float]:
        """Return a flat `{metric_name: value}` dict."""
        raise NotImplementedError


# Populated by each concrete module via `@METRICS.register("name")`.
METRICS: Registry[Metric] = Registry("metric")
