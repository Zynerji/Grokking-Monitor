"""GrokkingMonitor: streaming critical-transition detector for ML training.

Wraps Cassandra's `diagnose()` with an ML-friendly streaming interface:

    monitor = GrokkingMonitor(check_every=200, window=200)
    for step, batch in enumerate(loader):
        train_loss, test_loss = train_one_step(...)
        event = monitor.observe(
            step,
            train_loss=train_loss,
            test_loss=test_loss,
            train_acc=train_acc,
            test_acc=test_acc,
        )
        if event is not None:
            print(f"Grokking transition detected at step {step}: {event}")

Detection rule (heuristic):
  * "near_critical" verdict from Cassandra on the test_loss window
    AND a recently-rising-then-falling test_loss derivative
    => emit a GrokkingEvent with the transition step.

The monitor caches Cassandra diagnoses; it only runs the diagnostic
every `check_every` steps to keep the per-step overhead small.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import _cassandra_path  # noqa: F401 -- side-effect: enables import
from cassandra import diagnose


@dataclass
class GrokkingEvent:
    """A detected grokking transition."""
    step: int
    test_loss_at_step: float
    test_acc_at_step: float
    cassandra_regime: str
    cassandra_ar1_tau: float
    cassandra_var_tau: float
    cassandra_divergence_power: float | None
    test_acc_jump: float          # observed jump magnitude over the last window
    confidence: str               # "weak" | "moderate" | "strong"


@dataclass
class MonitorState:
    """Snapshot of the monitor's view of training at one moment."""
    n_observations: int
    last_step: int
    last_metrics: dict
    last_cassandra_diagnosis: dict | None  # subset of Diagnosis fields
    detected_event: GrokkingEvent | None


class GrokkingMonitor:
    """Streaming grokking-event detector.

    Parameters
    ----------
    check_every : int
        Run Cassandra `diagnose()` every `check_every` observations.
        Default 200.
    window : int
        Cassandra sliding-window size in observation count. Default 200.
    min_observations : int
        Minimum number of observations before any diagnosis attempt.
        Default 500 -- need enough history for AR(1)/variance trends
        to be meaningful.
    primary_metric : {"test_loss", "test_acc"}
        Which metric to feed into Cassandra. Test loss is the standard
        choice (CSD operates on the falling-loss precursor).
    test_acc_jump_threshold : float
        Minimum recent test_acc rise (max - min over last
        `2 * check_every` observations) to consider it a grokking
        jump rather than slow drift. Default 0.5.
    """

    def __init__(
        self,
        check_every: int = 200,
        window: int = 200,
        min_observations: int = 500,
        primary_metric: str = "test_loss",
        test_acc_jump_threshold: float = 0.5,
        jump_window: int | None = None,
    ) -> None:
        if primary_metric not in ("test_loss", "test_acc"):
            raise ValueError(f"primary_metric must be test_loss/test_acc; got {primary_metric!r}")
        self.check_every = int(check_every)
        self.window = int(window)
        self.min_observations = int(min_observations)
        self.primary_metric = primary_metric
        self.test_acc_jump_threshold = float(test_acc_jump_threshold)
        # Width (in observations) of the trailing window over which
        # the max-min `test_acc` jump is measured. Default keeps the
        # sharp-grok behaviour; raise it for slow-grok cases where the
        # transition is spread over many thousands of steps.
        self.jump_window = (
            int(jump_window) if jump_window is not None
            else 2 * self.check_every
        )
        self._steps: list[int] = []
        self._metrics: dict[str, list[float]] = {}
        self._last_diagnosis: dict | None = None
        self._event: GrokkingEvent | None = None

    @classmethod
    def for_slow_grok(cls, check_every: int = 200) -> "GrokkingMonitor":
        """Preset for slow-grokking runs where the transition is spread
        over thousands of steps (e.g. modular arithmetic with moderate
        weight-decay). Uses a wider jump window and lower threshold.
        """
        return cls(
            check_every=check_every,
            window=200,
            min_observations=600,
            primary_metric="test_loss",
            test_acc_jump_threshold=0.3,
            jump_window=4000,
        )

    @classmethod
    def for_sharp_grok(cls, check_every: int = 200) -> "GrokkingMonitor":
        """Preset for sharp-grokking runs where the transition completes
        in a few hundred steps (e.g. synthetic Power-2022-style curves)."""
        return cls(
            check_every=check_every,
            window=200,
            min_observations=600,
            primary_metric="test_loss",
            test_acc_jump_threshold=0.5,
            jump_window=2 * check_every,
        )

    @property
    def detected_event(self) -> GrokkingEvent | None:
        return self._event

    @property
    def n_observations(self) -> int:
        return len(self._steps)

    def state(self) -> MonitorState:
        return MonitorState(
            n_observations=self.n_observations,
            last_step=self._steps[-1] if self._steps else -1,
            last_metrics=({k: v[-1] for k, v in self._metrics.items()}
                           if self._metrics else {}),
            last_cassandra_diagnosis=(
                dict(self._last_diagnosis) if self._last_diagnosis else None
            ),
            detected_event=self._event,
        )

    def observe(self, step: int, **metrics: float) -> GrokkingEvent | None:
        """Record metrics at step. Returns a GrokkingEvent iff this
        observation crosses the detection threshold (newly detected
        in this call). Subsequent observations after the event won't
        re-fire."""
        self._steps.append(int(step))
        for k, v in metrics.items():
            self._metrics.setdefault(k, []).append(float(v))

        # Don't re-fire once detected
        if self._event is not None:
            return None

        # Need enough data
        if self.n_observations < self.min_observations:
            return None

        # Only run Cassandra every `check_every` observations
        if self.n_observations % self.check_every != 0:
            return None

        if self.primary_metric not in self._metrics:
            return None

        return self._try_detect(step, metrics)

    # ------------------------------------------------------------------
    # Detection internals
    # ------------------------------------------------------------------

    def _try_detect(self, step: int, latest: dict) -> GrokkingEvent | None:
        series = np.array(self._metrics[self.primary_metric], dtype=float)
        if len(series) < self.window + 1:
            return None
        recent = series[-self.window:]
        try:
            rep = diagnose(recent, window=min(50, self.window // 4), step=1)
        except Exception:
            return None
        self._last_diagnosis = {
            "regime": rep.regime,
            "ar1_trend_tau": rep.ar1_trend_tau,
            "var_trend_tau": rep.var_trend_tau,
            "divergence_power": rep.divergence_power,
            "transition_eta_steps": rep.transition_eta_steps,
            "catcher_verdict": rep.catcher_verdict,
        }

        # We need the test_acc stream to confirm with a directly-
        # observable ML signal
        test_acc = self._metrics.get("test_acc")
        if test_acc is None or len(test_acc) < self.jump_window:
            return None
        recent_acc = np.array(test_acc[-self.jump_window:])
        jump = float(np.max(recent_acc) - np.min(recent_acc))

        # Two-rule firing logic. Either is sufficient:
        #
        #   RULE A (in-transition): jump >= threshold AND Cassandra
        #     reports any transition signal (regime != stable, OR
        #     AR(1) tau > 0.3, OR diverging power-law).
        #   RULE B (post-transition confirmation): jump alone is
        #     unmistakable (>= max(0.7, 1.5 * threshold)). Catches
        #     cases where Cassandra's window has already stabilised
        #     post-transition but the jump is large.
        cass_signals = (
            rep.regime in {"near_critical", "drifting", "post"}
            or rep.ar1_trend_tau > 0.3
            or (rep.divergence_power is not None and rep.divergence_power < -0.2)
        )
        rule_a = (jump >= self.test_acc_jump_threshold) and cass_signals
        rule_b = jump >= 0.7    # flat unambiguous-jump trigger
        if not (rule_a or rule_b):
            return None

        # Confidence ladder
        if rep.regime == "near_critical" and jump > 0.7:
            conf = "strong"
        elif jump > 0.7 or (rep.regime in {"near_critical", "drifting"} and jump > 0.5):
            conf = "moderate"
        else:
            conf = "weak"

        self._event = GrokkingEvent(
            step=int(step),
            test_loss_at_step=float(self._metrics.get("test_loss", [float("nan")])[-1]),
            test_acc_at_step=float(self._metrics.get("test_acc", [float("nan")])[-1]),
            cassandra_regime=rep.regime,
            cassandra_ar1_tau=float(rep.ar1_trend_tau),
            cassandra_var_tau=float(rep.var_trend_tau),
            cassandra_divergence_power=(
                float(rep.divergence_power) if rep.divergence_power is not None else None
            ),
            test_acc_jump=jump,
            confidence=conf,
        )
        return self._event

    def reset(self) -> None:
        self._steps.clear()
        self._metrics.clear()
        self._last_diagnosis = None
        self._event = None
