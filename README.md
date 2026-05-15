# Grokking-Monitor

**Real-time critical-transition detector for ML training dynamics.**

Watches training loss / weight statistics / activation distributions and
flags **grokking events** — sudden capability emergence after long flat
periods — using the same Critical Slowing Down machinery that detects
climate / ecological tipping points.

## What it does

* Hooks into a training loop and consumes streams of (step, loss,
  validation_metric, weight_stats, activation_stats).
* Sliding-window AR(1) + variance computation; early-warning signal
  when AR(1) → 1 or variance diverges.
* Power-law characterization of the transition (sharp vs gradual).
* Reports: `"calm" | "drifting" | "near_critical" | "grokking" | "post"`.

## Three Systrophe primitives used

* **Address-space novelty catcher** for online regime classification on
  activation distributions.
* **Phase 2a power-law fit** (the same `|x - x_c|^p` machinery that
  characterizes Boulware T_tt at a chronology horizon) to classify
  transition type.
* **Dijkstra-shortest-path** in the catcher's address graph to
  identify the most likely transition trajectory.

## Status

**Scaffold.** Implementation pending — Cassandra (the generalized
sibling) is being built first; this will reuse its core.

## Audience

ML researchers, alignment / interpretability folks, anyone running
long training runs who wants an automated detector for grokking-style
capability emergence.

## Install (future)

```bash
pip install grokking-monitor    # not yet published
```

## License

MIT.
