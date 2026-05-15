"""grokking-monitor: critical-transition detector for ML training dynamics.

Scaffold. Will plug into Cassandra core once it ships.
"""

__version__ = "0.0.0a0"


def hook_into_training_loop():
    """Placeholder. Will return a context manager that subscribes to
    a training-loop's (step, loss, *stats) stream and runs Cassandra's
    diagnose() on a rolling window."""
    raise NotImplementedError("scaffold")
