"""grokking-monitor: real-time critical-transition detector for ML training.

Watches a stream of (step, metrics) updates from a training loop and
detects **grokking events** -- the documented Power et al. 2022
pattern where test accuracy stays near chance for thousands of steps
after the model memorises the training set, then suddenly leaps to
near 100% as the model generalises.

Uses the Cassandra critical-transition detector
(github.com/Zynerji/Cassandra) on the test-loss / test-accuracy
streams: a Critical-Slowing-Down signature on test_loss in the
plateau phase predicts the upcoming generalisation jump.

Public API:
  - GrokkingMonitor: observe(step, **metrics) -> Optional[GrokkingEvent]
  - GrokkingEvent: the detected transition record
  - simulate_grokking_curve: deterministic synthetic series for
    testing without running a real training loop
"""

from __future__ import annotations

from .curves import (
    GrokkingCurve,
    simulate_grokking_curve,
    simulate_slow_grok_curve,
)
from .monitor import (
    GrokkingEvent,
    GrokkingMonitor,
    MonitorState,
)

__version__ = "0.1.0"

__all__ = [
    "GrokkingCurve",
    "GrokkingEvent",
    "GrokkingMonitor",
    "MonitorState",
    "simulate_grokking_curve",
    "simulate_slow_grok_curve",
]
