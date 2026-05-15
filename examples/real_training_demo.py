"""Real-training validation: modular-arithmetic Transformer that groks.

Reproduces the canonical Power et al. 2022 grokking setup on CPU,
hooks Grokking-Monitor into the training loop, and verifies that
the monitor fires when the actual generalisation transition happens.

Task: predict (a + b) mod p given (a, b).
  - p = 29 (small enough for CPU; large enough to show grokking)
  - 30 percent of (a, b) pairs in train, rest in test
  - 2-layer Transformer encoder, d_model = 64, n_heads = 4
  - AdamW(lr=1e-3, weight_decay=1.0)   <-- the load-bearing hparam
  - Full-batch training

Saves the full training curve to `real_training_results.json` so
the run is post-hoc analyzable even if the monitor's heuristic misses.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from grokking_monitor import GrokkingMonitor


# ---------------------------------------------------------------------------
# Dataset: (a + b) mod p
# ---------------------------------------------------------------------------


P = 29
TRAIN_FRAC = 0.3
SEED = 0


def build_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """All (a, b) pairs and their (a + b) mod P label. Split 30/70."""
    rng = np.random.default_rng(SEED)
    pairs = np.array([(a, b) for a in range(P) for b in range(P)], dtype=np.int64)
    labels = (pairs[:, 0] + pairs[:, 1]) % P
    n = len(pairs)
    perm = rng.permutation(n)
    n_train = int(n * TRAIN_FRAC)
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    return (
        torch.from_numpy(pairs[train_idx]), torch.from_numpy(labels[train_idx]),
        torch.from_numpy(pairs[test_idx]), torch.from_numpy(labels[test_idx]),
    )


# ---------------------------------------------------------------------------
# Model: small Transformer
# ---------------------------------------------------------------------------


class GrokTransformer(nn.Module):
    """Tiny encoder-only Transformer for the modular-arithmetic task.

    Input: pair (a, b), tokenised as two integer tokens in [0, P).
    Output: logits over P classes (the predicted sum mod P).
    """
    def __init__(self, p: int = P, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, ff: int = 256) -> None:
        super().__init__()
        self.p = p
        self.emb = nn.Embedding(p + 1, d_model)         # +1 for the [SEP] token
        self.pos = nn.Embedding(3, d_model)              # positions 0, 1, 2 ([SEP])
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff,
            batch_first=True, activation="gelu",
        )
        self.body = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Linear(d_model, p)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        # pairs: (B, 2) with a, b in [0, P). Append SEP token.
        B = pairs.shape[0]
        sep = torch.full((B, 1), self.p, dtype=torch.long, device=pairs.device)
        x = torch.cat([pairs, sep], dim=1)  # (B, 3)
        pos = torch.arange(3, device=x.device).unsqueeze(0).expand(B, 3)
        h = self.emb(x) + self.pos(pos)
        h = self.body(h)
        return self.head(h[:, -1, :])   # logit over P classes, from SEP


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def evaluate(model: nn.Module, pairs: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(pairs)
        loss = nn.functional.cross_entropy(logits, labels).item()
        acc = (logits.argmax(-1) == labels).float().mean().item()
    model.train()
    return float(loss), float(acc)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_x, train_y, test_x, test_y = build_dataset()
    print(f"Dataset: p={P}  train={len(train_x)}  test={len(test_x)}")

    model = GrokTransformer()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: GrokTransformer  d_model=64  n_layers=2  params={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    n_steps = 12_000

    monitor = GrokkingMonitor(
        check_every=200,
        window=200,
        min_observations=600,
        test_acc_jump_threshold=0.5,
    )

    print(f"Training {n_steps} full-batch steps (AdamW, lr=1e-3, wd=1.0)")
    print()
    print(f"{'step':>6}  {'train_loss':>10}  {'train_acc':>10}  {'test_loss':>10}  "
          f"{'test_acc':>10}  {'wall':>7}")

    history: list[dict] = []
    grok_event = None
    t0 = time.time()
    log_every = 100
    for step in range(n_steps):
        logits = model(train_x)
        loss = nn.functional.cross_entropy(logits, train_y)
        opt.zero_grad(); loss.backward(); opt.step()

        train_loss = float(loss.item())
        train_acc = float((logits.argmax(-1) == train_y).float().mean().item())
        test_loss, test_acc = evaluate(model, test_x, test_y)

        history.append({
            "step": step, "train_loss": train_loss, "train_acc": train_acc,
            "test_loss": test_loss, "test_acc": test_acc,
        })

        ev = monitor.observe(
            step,
            train_loss=train_loss, train_acc=train_acc,
            test_loss=test_loss, test_acc=test_acc,
        )
        if ev is not None and grok_event is None:
            grok_event = ev
            print(f"\n*** GROKKING DETECTED at step {step} ***")
            print(f"    confidence={ev.confidence}  test_acc_jump={ev.test_acc_jump:.3f}  "
                  f"cassandra_regime={ev.cassandra_regime}")
            print()

        if step % log_every == 0 or step == n_steps - 1:
            wall = time.time() - t0
            print(f"{step:>6}  {train_loss:>10.4f}  {train_acc:>10.3f}  "
                  f"{test_loss:>10.4f}  {test_acc:>10.3f}  {wall:>6.1f}s")

    print()
    if grok_event is not None:
        # Find the actual transition step in history (test_acc crossing 0.5)
        actual_step = next(
            (h["step"] for h in history if h["test_acc"] > 0.5), None,
        )
        print(f"=== Validation result ===")
        print(f"  Monitor fired at step:    {grok_event.step}")
        print(f"  test_acc crossed 0.5 at:  {actual_step}")
        if actual_step is not None:
            lag = grok_event.step - actual_step
            print(f"  Lag (positive = late):    {lag:+d} steps")
        print(f"  Final test_acc:           {history[-1]['test_acc']:.3f}")
    else:
        print("=== Monitor did NOT fire ===")
        max_test_acc = max(h["test_acc"] for h in history)
        print(f"  max test_acc reached:     {max_test_acc:.3f}")
        if max_test_acc < 0.5:
            print(f"  -> training didn't grok in {n_steps} steps; this is")
            print(f"     a training issue, not a monitor failure")
        else:
            print(f"  -> training groked but monitor missed it; tune thresholds")

    out = pathlib.Path(__file__).parent / "real_training_results.json"
    out.write_text(json.dumps({
        "p": P, "train_frac": TRAIN_FRAC, "n_steps": n_steps,
        "n_params": n_params,
        "history": history,
        "grokking_event": (None if grok_event is None else {
            "step": grok_event.step,
            "test_acc_at_step": grok_event.test_acc_at_step,
            "test_loss_at_step": grok_event.test_loss_at_step,
            "test_acc_jump": grok_event.test_acc_jump,
            "cassandra_regime": grok_event.cassandra_regime,
            "cassandra_ar1_tau": grok_event.cassandra_ar1_tau,
            "cassandra_var_tau": grok_event.cassandra_var_tau,
            "confidence": grok_event.confidence,
        }),
        "wall_seconds": time.time() - t0,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
