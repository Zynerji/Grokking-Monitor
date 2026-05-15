"""End-to-end smoke demo on a synthetic grokking curve.

Simulates a 10K-step training run with a Power et al. 2022-style
three-phase signature (memorise -> plateau -> grokking) and streams
it through GrokkingMonitor. Prints when (and with what confidence)
the monitor fires.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from grokking_monitor import GrokkingMonitor, simulate_grokking_curve


def main():
    curve = simulate_grokking_curve(
        n_steps=10_000,
        memorisation_step=600,
        grokking_step=6000,
        grokking_width=400,
        seed=0,
    )
    print(f"Synthetic grokking curve:")
    print(f"  n_steps         = {len(curve.steps):>5}")
    print(f"  memorisation_at = {curve.memorisation_step:>5}")
    print(f"  grokking_at     = {curve.grokking_step:>5}")
    print()

    monitor = GrokkingMonitor(
        check_every=200,
        window=200,
        min_observations=800,
        test_acc_jump_threshold=0.5,
    )

    fired_step = None
    fired_event = None
    for i in range(len(curve.steps)):
        ev = monitor.observe(
            int(curve.steps[i]),
            train_loss=float(curve.train_loss[i]),
            test_loss=float(curve.test_loss[i]),
            train_acc=float(curve.train_acc[i]),
            test_acc=float(curve.test_acc[i]),
        )
        if ev is not None and fired_event is None:
            fired_step = int(curve.steps[i])
            fired_event = ev

    print("Monitor result:")
    if fired_event is None:
        print("  no grokking event detected -- check_every / threshold may be off")
        return
    print(f"  fired at step:           {fired_step}")
    print(f"  delay vs ground truth:   {fired_step - curve.grokking_step:+d} steps")
    print(f"  confidence:              {fired_event.confidence}")
    print(f"  test_acc at fire:        {fired_event.test_acc_at_step:.3f}")
    print(f"  test_loss at fire:       {fired_event.test_loss_at_step:.3f}")
    print(f"  observed test_acc jump:  {fired_event.test_acc_jump:.3f}")
    print(f"  Cassandra regime:        {fired_event.cassandra_regime}")
    print(f"  Cassandra AR(1) tau:     {fired_event.cassandra_ar1_tau:+.3f}")
    print(f"  Cassandra var tau:       {fired_event.cassandra_var_tau:+.3f}")
    print(f"  Cassandra divergence p:  {fired_event.cassandra_divergence_power}")


if __name__ == "__main__":
    main()
