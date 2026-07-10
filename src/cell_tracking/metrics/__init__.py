"""Swappable evaluation stage.

Every implementation self-registers under `METRICS` via
`@METRICS.register("name")`, so callers pick one by name:

    from cell_tracking.metrics import METRICS
    metric = METRICS.create("proxy")
"""
from __future__ import annotations

from cell_tracking.metrics.base import METRICS, Metric

# Imported for their registration side effects.
from cell_tracking.metrics import proxy as _proxy  # noqa: E402,F401
from cell_tracking.metrics import traccuracy_metric as _traccuracy_metric  # noqa: E402,F401
from cell_tracking.metrics import ctc_metric as _ctc_metric  # noqa: E402,F401

__all__ = ["METRICS", "Metric"]
