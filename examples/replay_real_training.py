"""Replay the saved real-training run through GrokkingMonitor.for_slow_grok().

Loads `real_training_results.json` (produced by real_training_demo.py)
and streams every (step, metrics) tuple through the slow-grok preset.
Validates that the monitor catches the actual grokking transition.

Reproducibly verifies the slow-grok preset without re-running the
20-minute training loop.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from grokking_monitor import GrokkingMonitor


def main():
    p = pathlib.Path(__file__).resolve().parent / "real_training_results.json"
    if not p.exists():
        print(f"!! {p} not found. Run real_training_demo.py first.")
        return

    data = json.loads(p.read_text(encoding="utf-8"))
    history = data["history"]
    print(f"Loaded training history: n_steps={len(history)}")
    print(f"  final train_acc = {history[-1]['train_acc']:.3f}")
    print(f"  final test_acc  = {history[-1]['test_acc']:.3f}")
    print()

    # Find ground-truth grokking step (first step where test_acc >= 0.5)
    grok_step = next(
        (h["step"] for h in history if h["test_acc"] >= 0.5), None,
    )
    print(f"  ground-truth grok step (test_acc >= 0.5): {grok_step}")
    print()

    monitor = GrokkingMonitor.for_slow_grok(check_every=200)
    print(f"Monitor preset: for_slow_grok")
    print(f"  jump_window = {monitor.jump_window}")
    print(f"  test_acc_jump_threshold = {monitor.test_acc_jump_threshold}")
    print()

    fired_event = None
    for r in history:
        ev = monitor.observe(
            r["step"],
            train_loss=r["train_loss"], train_acc=r["train_acc"],
            test_loss=r["test_loss"], test_acc=r["test_acc"],
        )
        if ev is not None and fired_event is None:
            fired_event = ev
            print(f"*** Monitor fired at step {r['step']} ***")
            print(f"    confidence:           {ev.confidence}")
            print(f"    test_acc at fire:     {ev.test_acc_at_step:.3f}")
            print(f"    test_acc_jump:        {ev.test_acc_jump:.3f}")
            print(f"    Cassandra regime:    {ev.cassandra_regime}")
            print(f"    Cassandra AR(1) tau: {ev.cassandra_ar1_tau:+.3f}")
            print(f"    Cassandra var tau:   {ev.cassandra_var_tau:+.3f}")

    print()
    if fired_event is None:
        print("VALIDATION FAILED: monitor did not fire even with slow-grok preset.")
    else:
        if grok_step is not None:
            lag = fired_event.step - grok_step
            print(f"VALIDATION PASSED: monitor fired {lag:+d} steps after ground truth.")
        else:
            print("VALIDATION PASSED (monitor fired; no ground-truth threshold crossing).")


if __name__ == "__main__":
    main()
