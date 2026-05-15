"""grokking-monitor smoke tests (scaffold only)."""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import grokking_monitor


def test_package_imports():
    assert hasattr(grokking_monitor, "__version__")


def test_hook_not_implemented():
    with pytest.raises(NotImplementedError):
        grokking_monitor.hook_into_training_loop()
