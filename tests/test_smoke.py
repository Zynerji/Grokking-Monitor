"""grokking-monitor tests."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from grokking_monitor import (
    GrokkingCurve,
    GrokkingEvent,
    GrokkingMonitor,
    MonitorState,
    simulate_grokking_curve,
    simulate_slow_grok_curve,
)


# ---------------------------------------------------------------------------
# Synthetic curve generator
# ---------------------------------------------------------------------------


def test_curve_shape():
    c = simulate_grokking_curve(n_steps=2000, memorisation_step=200,
                                  grokking_step=1500, seed=0)
    assert isinstance(c, GrokkingCurve)
    assert len(c.steps) == 2000
    assert len(c.train_loss) == 2000
    assert len(c.test_loss) == 2000


def test_curve_train_metrics_saturate():
    """train_loss must drop near zero; train_acc must rise near one."""
    c = simulate_grokking_curve(n_steps=2000, memorisation_step=300,
                                  grokking_step=1500, seed=0)
    assert c.train_loss[1000:].mean() < 0.1
    assert c.train_acc[1000:].mean() > 0.9


def test_curve_test_loss_transitions():
    """test_loss must be high before grokking_step and low after."""
    c = simulate_grokking_curve(n_steps=4000, memorisation_step=300,
                                  grokking_step=2500, grokking_width=200,
                                  seed=0)
    pre = c.test_loss[500:2200].mean()
    post = c.test_loss[3000:].mean()
    assert pre > 0.5
    assert post < 0.4
    assert pre - post > 0.4


def test_curve_test_acc_transitions():
    """test_acc must rise from chance to ~ 1 around grokking_step."""
    c = simulate_grokking_curve(n_steps=4000, memorisation_step=300,
                                  grokking_step=2500, seed=0)
    pre = c.test_acc[500:2200].mean()
    post = c.test_acc[3000:].mean()
    assert pre < 0.3
    assert post > 0.7


def test_curve_invalid_steps_raise():
    with pytest.raises(ValueError):
        simulate_grokking_curve(n_steps=1000, memorisation_step=500,
                                  grokking_step=400)


def test_curve_reproducible():
    a = simulate_grokking_curve(n_steps=500, memorisation_step=100,
                                  grokking_step=400, seed=42)
    b = simulate_grokking_curve(n_steps=500, memorisation_step=100,
                                  grokking_step=400, seed=42)
    np.testing.assert_array_equal(a.test_loss, b.test_loss)


# ---------------------------------------------------------------------------
# GrokkingMonitor basic API
# ---------------------------------------------------------------------------


def test_monitor_constructs():
    m = GrokkingMonitor(check_every=100, window=200)
    assert m.check_every == 100
    assert m.window == 200
    assert m.detected_event is None


def test_monitor_invalid_primary_metric_raises():
    with pytest.raises(ValueError):
        GrokkingMonitor(primary_metric="bogus")


def test_monitor_observe_returns_none_when_too_few_obs():
    m = GrokkingMonitor(check_every=100, window=200, min_observations=500)
    for step in range(50):
        ev = m.observe(step, test_loss=1.0, test_acc=0.1)
        assert ev is None
    assert m.detected_event is None


def test_monitor_state_snapshot():
    m = GrokkingMonitor(check_every=50, window=50, min_observations=100)
    for step in range(120):
        m.observe(step, test_loss=1.0 - step / 200.0, test_acc=step / 200.0)
    s = m.state()
    assert isinstance(s, MonitorState)
    assert s.n_observations == 120
    assert s.last_step == 119


def test_monitor_reset_clears_state():
    m = GrokkingMonitor(check_every=50, window=50, min_observations=10)
    for step in range(20):
        m.observe(step, test_loss=1.0, test_acc=0.1)
    assert m.n_observations == 20
    m.reset()
    assert m.n_observations == 0
    assert m.detected_event is None


# ---------------------------------------------------------------------------
# End-to-end detection on the synthetic curve
# ---------------------------------------------------------------------------


def _run_curve_through_monitor(curve: GrokkingCurve, monitor: GrokkingMonitor
                                  ) -> GrokkingEvent | None:
    for i in range(len(curve.steps)):
        ev = monitor.observe(
            int(curve.steps[i]),
            train_loss=float(curve.train_loss[i]),
            test_loss=float(curve.test_loss[i]),
            train_acc=float(curve.train_acc[i]),
            test_acc=float(curve.test_acc[i]),
        )
        if ev is not None:
            return ev
    return None


def test_monitor_detects_grokking_event():
    """The canonical synthetic curve should produce a detected event."""
    c = simulate_grokking_curve(n_steps=8000, memorisation_step=500,
                                  grokking_step=5000, grokking_width=400,
                                  seed=0)
    m = GrokkingMonitor(check_every=200, window=200, min_observations=600,
                          test_acc_jump_threshold=0.5)
    ev = _run_curve_through_monitor(c, m)
    assert ev is not None, "monitor failed to detect grokking event"
    assert isinstance(ev, GrokkingEvent)
    # The event should fire after the grokking transition begins
    assert ev.step >= 5000 - 800
    # Confidence should be at least moderate
    assert ev.confidence in {"moderate", "strong"}
    # Test acc jump observed should be substantial
    assert ev.test_acc_jump > 0.5


def test_monitor_only_fires_once():
    c = simulate_grokking_curve(n_steps=8000, memorisation_step=500,
                                  grokking_step=5000, seed=0)
    m = GrokkingMonitor(check_every=200, window=200, min_observations=600)
    fired = 0
    for i in range(len(c.steps)):
        ev = m.observe(int(c.steps[i]),
                        train_loss=float(c.train_loss[i]),
                        test_loss=float(c.test_loss[i]),
                        train_acc=float(c.train_acc[i]),
                        test_acc=float(c.test_acc[i]))
        if ev is not None:
            fired += 1
    assert fired == 1, f"monitor fired {fired} times; expected exactly 1"


def test_monitor_does_not_fire_on_pure_memorisation():
    """If the curve never groks (test_acc stays near chance), monitor
    must NOT fire."""
    n = 6000
    rng = np.random.default_rng(0)
    train_loss = np.exp(-3.0 * np.arange(n) / 500.0) + 0.005 * rng.standard_normal(n)
    test_loss = np.full(n, 1.2) + 0.05 * rng.standard_normal(n)
    train_acc = 1.0 - 0.95 * np.exp(-2.5 * np.arange(n) / 500.0)
    test_acc = np.full(n, 0.05) + 0.01 * rng.standard_normal(n)
    m = GrokkingMonitor(check_every=200, window=200, min_observations=600,
                          test_acc_jump_threshold=0.5)
    fired = 0
    for i in range(n):
        ev = m.observe(i, train_loss=float(train_loss[i]),
                        test_loss=float(test_loss[i]),
                        train_acc=float(train_acc[i]),
                        test_acc=float(test_acc[i]))
        if ev is not None:
            fired += 1
    assert fired == 0, (
        f"monitor fired on memorisation-only curve; should not have"
    )


# ---------------------------------------------------------------------------
# Slow-grok curve + preset
# ---------------------------------------------------------------------------


def test_slow_grok_curve_shape():
    c = simulate_slow_grok_curve(n_steps=12_000, memorisation_step=150,
                                    grok_start_step=1000,
                                    grok_complete_step=11000, seed=0)
    assert isinstance(c, GrokkingCurve)
    assert len(c.test_acc) == 12_000
    # Sharp grok would have most of the rise in a few hundred steps.
    # Slow grok must have a gradual climb -> middle window has intermediate acc.
    mid_acc = c.test_acc[5500:6500].mean()
    assert 0.3 < mid_acc < 0.7, (
        f"middle test_acc {mid_acc} should be intermediate in slow grok"
    )


def test_for_slow_grok_preset_construction():
    m = GrokkingMonitor.for_slow_grok(check_every=200)
    assert m.jump_window == 4000
    assert m.test_acc_jump_threshold == 0.3
    assert m.check_every == 200


def test_for_sharp_grok_preset_construction():
    m = GrokkingMonitor.for_sharp_grok(check_every=200)
    assert m.jump_window == 400
    assert m.test_acc_jump_threshold == 0.5


def test_slow_grok_preset_catches_slow_grok_curve():
    """The slow-grok preset should fire on the slow-grok synthetic curve."""
    c = simulate_slow_grok_curve(n_steps=12_000, memorisation_step=150,
                                    grok_start_step=1000,
                                    grok_complete_step=11_000, seed=0)
    m = GrokkingMonitor.for_slow_grok(check_every=200)
    fired_step: int | None = None
    for i in range(len(c.steps)):
        ev = m.observe(int(c.steps[i]),
                        train_loss=float(c.train_loss[i]),
                        test_loss=float(c.test_loss[i]),
                        train_acc=float(c.train_acc[i]),
                        test_acc=float(c.test_acc[i]))
        if ev is not None:
            fired_step = int(c.steps[i])
            break
    assert fired_step is not None, "slow-grok preset failed on slow-grok curve"
    # Fire should land somewhere in the rising phase (post memorisation,
    # before complete) — a few hundred steps either side is acceptable.
    assert 3500 <= fired_step <= 11500


def test_default_preset_misses_slow_grok():
    """Demonstrates WHY we need the slow-grok preset: defaults miss it."""
    c = simulate_slow_grok_curve(n_steps=12_000, memorisation_step=150,
                                    grok_start_step=1000,
                                    grok_complete_step=11_000, seed=0)
    m = GrokkingMonitor()    # all defaults
    fired = False
    for i in range(len(c.steps)):
        ev = m.observe(int(c.steps[i]),
                        train_loss=float(c.train_loss[i]),
                        test_loss=float(c.test_loss[i]),
                        train_acc=float(c.train_acc[i]),
                        test_acc=float(c.test_acc[i]))
        if ev is not None:
            fired = True
            break
    assert not fired, "default preset unexpectedly fired on slow-grok curve"
