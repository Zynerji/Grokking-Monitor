"""Sibling-path discovery for the Cassandra package.

In development the Cassandra repo lives next to Grokking-Monitor as
a sibling directory. This shim adds it to sys.path so
``from cassandra import diagnose`` works without ``pip install -e``.

If Cassandra is already importable (because it's pip-installed), this
is a no-op.
"""

from __future__ import annotations

import pathlib
import sys


def _try_sibling() -> bool:
    """If Cassandra/ exists as a sibling, add it to sys.path."""
    here = pathlib.Path(__file__).resolve()
    candidates = [
        here.parents[2] / "Cassandra",                # ../../Cassandra
        here.parents[2] / "cassandra-transitions",    # in case of pip layout
    ]
    for cand in candidates:
        if (cand / "cassandra" / "__init__.py").exists():
            sp = str(cand)
            if sp not in sys.path:
                sys.path.insert(0, sp)
            return True
    return False


try:
    import cassandra  # noqa: F401
except ImportError:
    if not _try_sibling():
        raise
