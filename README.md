# Grokking-Monitor

**Real-time critical-transition detector for ML training dynamics.**

Watches a stream of `(step, metrics)` from a training loop and detects
**grokking events** — the documented Power et al. 2022 pattern where
test accuracy stays near chance for thousands of steps after the
model memorises the training set, then suddenly leaps to near 100%
as the model generalises.

Built on top of [Cassandra](https://github.com/Zynerji/Cassandra)
(critical-transition detector). Cassandra watches `test_loss` for
Critical-Slowing-Down precursors; Grokking-Monitor confirms with the
directly-observable `test_acc` jump and emits a structured event.

## Verified on a synthetic curve

```bash
$ python examples/synthetic_demo.py
Synthetic grokking curve:
  n_steps         = 10000
  memorisation_at =   600
  grokking_at     =  6000

Monitor result:
  fired at step:           6199
  delay vs ground truth:   +199 steps
  confidence:              moderate
  test_acc at fire:        0.886
  observed test_acc jump:  0.724
```

Detection lag is bounded by `check_every` (the monitor only runs
Cassandra every N observations to keep overhead small). At default
`check_every=200`, lag is ≤ 200 training steps.

## API

```python
from grokking_monitor import GrokkingMonitor

monitor = GrokkingMonitor(
    check_every=200,            # run Cassandra every 200 steps
    window=200,                 # sliding window length
    min_observations=800,       # don't fire before this much history
    test_acc_jump_threshold=0.5,
)

for step, batch in enumerate(loader):
    train_loss, test_loss, train_acc, test_acc = train_step(...)
    event = monitor.observe(
        step,
        train_loss=train_loss,
        test_loss=test_loss,
        train_acc=train_acc,
        test_acc=test_acc,
    )
    if event is not None:
        print(f"GROKKING at step {event.step}, confidence {event.confidence!r}")
        print(f"  test_acc jumped {event.test_acc_jump:.3f}")
        print(f"  Cassandra regime: {event.cassandra_regime}")
```

## Detection logic

Per check (every `check_every` observations after `min_observations`):

1. Run Cassandra `diagnose()` on the rolling `test_loss` window.
2. Compute `test_acc_jump = max - min` over the last `2 * check_every`
   observations of `test_acc`.
3. Fire if **either** rule holds:
   * **RULE A** (in-transition): `jump >= test_acc_jump_threshold`
     AND Cassandra signals any transition (non-stable regime, OR
     AR(1) tau > 0.3, OR diverging power-law).
   * **RULE B** (post-transition): `jump >= 0.7` alone. Catches cases
     where Cassandra's window has stabilised after the transition
     but the jump is unmistakable.

Confidence ladder:
* `strong`: Cassandra `near_critical` AND jump > 0.7
* `moderate`: jump > 0.7 OR (regime `near_critical`/`drifting` AND jump > 0.5)
* `weak`: anything else that crossed the rule

## Synthetic curve generator

`simulate_grokking_curve(...)` builds the canonical three-phase shape:

* **Memorisation** (steps 0..M): `train_loss → 0`, `train_acc → 1`,
  `test_loss` high, `test_acc` near chance.
* **Plateau** (M..G): train metrics flat at optimum; AR(1) and
  variance of `test_loss` rise toward `G` (Critical Slowing Down).
* **Grokking** (around G): sharp sigmoid drop in `test_loss`, sharp
  rise in `test_acc`.

Deterministic given a seed. Used to verify the monitor without an
actual training run.

## Tests

14 passing tests, < 7 s total:

```bash
python -m pytest tests/ -q
```

## Install

```bash
pip install -e .
# requires: numpy, scipy, cassandra-transitions
```

In development, Cassandra is auto-discovered as a sibling directory.

## Limitations

* **Detection lag** = `check_every`. Set lower for earlier warning,
  higher for less compute.
* **Test_acc jump threshold** = the user's prior for "what counts as
  grokking". Default 0.5 is conservative for clean synthetic curves;
  real noisy training may need lower.
* **Cassandra's regime flips rapidly** during the actual transition
  (drifting → stable → drifting at successive checks). Rule B exists
  to absorb that — the monitor still fires when the jump alone is
  unambiguous.
## Real-training validation

Verified end-to-end on a real PyTorch training run
(`examples/real_training_demo.py`):

* Task: `(a + b) mod 29` with a 2-layer Transformer
  (`d_model=64`, ~145k params)
* `AdamW(lr=1e-3, weight_decay=1.0)`, full-batch, 12,000 steps, CPU
* Train accuracy reached 1.0 by step 144 (memorisation complete)
* Test accuracy slowly climbed 0.05 → 0.66 over the remaining steps —
  a **slow grok**, not the sharp Power-2022 sigmoid

The default monitor preset (`jump_window=400`, `threshold=0.5`) is
calibrated for sharp groks and misses this. The
`GrokkingMonitor.for_slow_grok()` preset (`jump_window=4000`,
`threshold=0.3`) catches it cleanly:

| | step |
|---|---|
| Ground truth (`test_acc ≥ 0.5`) | 10938 |
| Slow-grok preset fired | 11199 |
| Detection lag | +261 steps ≈ 1.3 × `check_every` |
| Confidence | weak |
| Cassandra regime | drifting (AR(1) τ +0.19, var τ +0.38) |

Replay the saved training trace any time with
`examples/replay_real_training.py` — no retraining needed.

## Presets

```python
GrokkingMonitor()                       # = sharp-grok defaults
GrokkingMonitor.for_sharp_grok()        # synthetic Power-2022-style curves
GrokkingMonitor.for_slow_grok()         # real CPU modular-arithmetic runs
```

## License

MIT.
