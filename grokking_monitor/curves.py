"""Synthetic grokking-curve generator.

Reproduces the canonical three-phase shape from Power et al. 2022,
"Grokking: Generalization Beyond Overfitting on Small Algorithmic
Datasets":

  1. Memorisation (steps 0 .. M):
       train_loss falls quickly to ~ 0, train_acc -> ~ 1
       test_loss stays high, test_acc stays near chance

  2. Plateau (steps M .. G):
       train metrics flat near optimum
       test metrics slowly drift; *variance and AR(1) of test_loss
       rise* as the system approaches the grokking transition
       (Critical Slowing Down signature)

  3. Grokking (around step G):
       test_loss drops sharply to ~ 0, test_acc -> ~ 1

Used by tests + examples to verify GrokkingMonitor without needing a
real training loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GrokkingCurve:
    """Three-phase synthetic training curve."""
    steps: np.ndarray
    train_loss: np.ndarray
    test_loss: np.ndarray
    train_acc: np.ndarray
    test_acc: np.ndarray
    memorisation_step: int
    grokking_step: int


def simulate_grokking_curve(
    n_steps: int = 10_000,
    memorisation_step: int = 500,
    grokking_step: int = 6000,
    grokking_width: int = 400,
    sigma: float = 0.05,
    chance_acc: float = 0.05,
    seed: int = 0,
) -> GrokkingCurve:
    """Generate a deterministic three-phase grokking curve.

    Parameters
    ----------
    n_steps : int
        Total step count.
    memorisation_step : int
        Step at which train_loss reaches near-zero / train_acc reaches
        near-one (end of phase 1).
    grokking_step : int
        Centre step of the test-loss drop (the "grokking" event itself).
    grokking_width : int
        Number of steps over which the test-loss transition occurs.
        Smaller = sharper.
    sigma : float
        Background noise level (additive Gaussian on losses).
    chance_acc : float
        Test accuracy during the memorisation + plateau phases.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    GrokkingCurve
    """
    if memorisation_step >= grokking_step:
        raise ValueError("memorisation_step must be < grokking_step")
    if grokking_step >= n_steps:
        raise ValueError("grokking_step must be < n_steps")
    rng = np.random.default_rng(seed)
    steps = np.arange(n_steps, dtype=float)

    # --- train loss ---
    # Falls quickly to near-zero before memorisation_step
    train_loss_clean = np.exp(-3.0 * steps / memorisation_step)
    train_loss = train_loss_clean + sigma * 0.1 * rng.standard_normal(n_steps)
    train_loss = np.clip(train_loss, 0.0, None)

    # --- train acc ---
    train_acc_clean = 1.0 - 0.95 * np.exp(-2.5 * steps / memorisation_step)
    train_acc = np.clip(train_acc_clean + sigma * 0.05 * rng.standard_normal(n_steps),
                         0.0, 1.0)

    # --- test loss ---
    # Phase 1 (memorisation): falls slightly then plateaus
    # Phase 2 (plateau): slowly drifts up + variance rises as we
    #                     approach grokking_step (CSD signature)
    # Phase 3 (grokking): sigmoid drop centred at grokking_step
    high_loss = 1.2
    low_loss = 0.05
    sigmoid = 1.0 / (1.0 + np.exp(-(steps - grokking_step) / (grokking_width / 4)))
    test_loss_clean = high_loss * (1.0 - sigmoid) + low_loss * sigmoid

    # CSD-style noise: AR(1)-correlated, with rho rising as we
    # approach grokking_step
    test_loss = np.empty(n_steps, dtype=float)
    test_loss[0] = test_loss_clean[0]
    for i in range(1, n_steps):
        # rho ~ 0.3 far from grokking_step; rises smoothly toward 0.95
        # in the (grokking_width * 5) window before it
        dist = max(0, grokking_step - i)
        if dist > grokking_width * 8:
            rho = 0.3
        else:
            rho = 0.3 + 0.65 * np.exp(-dist / (grokking_width * 2))
        # Variance also rises near the transition
        local_sigma = sigma * (1.0 + 3.0 * np.exp(-dist / (grokking_width * 2)))
        noise = local_sigma * rng.standard_normal()
        test_loss[i] = test_loss_clean[i] + rho * (test_loss[i - 1] - test_loss_clean[i - 1]) + noise
    test_loss = np.clip(test_loss, 0.0, None)

    # --- test acc ---
    test_acc_clean = chance_acc * (1.0 - sigmoid) + 1.0 * sigmoid
    test_acc = np.clip(test_acc_clean + sigma * 0.02 * rng.standard_normal(n_steps),
                        0.0, 1.0)

    return GrokkingCurve(
        steps=steps.astype(int),
        train_loss=train_loss,
        test_loss=test_loss,
        train_acc=train_acc,
        test_acc=test_acc,
        memorisation_step=int(memorisation_step),
        grokking_step=int(grokking_step),
    )


def simulate_slow_grok_curve(
    n_steps: int = 12_000,
    memorisation_step: int = 150,
    grok_start_step: int = 1_000,
    grok_complete_step: int = 11_000,
    seed: int = 0,
) -> GrokkingCurve:
    """Generate a **slow** grokking curve: test_acc climbs gradually
    over thousands of steps instead of in a sharp sigmoid.

    Matches the dynamics observed on modular-arithmetic CPU runs at
    moderate weight-decay (see ``examples/real_training_demo.py``):
      - train_acc -> 1 by step ~ memorisation_step
      - test_acc creeps from chance to ~ 1 over ~10K steps

    The slow-grok preset (`GrokkingMonitor.for_slow_grok()`) is
    calibrated for this regime.
    """
    if memorisation_step >= grok_start_step:
        raise ValueError("memorisation_step must be < grok_start_step")
    if grok_start_step >= grok_complete_step:
        raise ValueError("grok_start_step must be < grok_complete_step")
    if grok_complete_step >= n_steps:
        raise ValueError("grok_complete_step must be < n_steps")
    rng = np.random.default_rng(seed)
    steps = np.arange(n_steps, dtype=float)

    train_loss = (np.exp(-3.0 * steps / memorisation_step)
                   + 0.03 * np.abs(rng.standard_normal(n_steps)))
    train_loss = np.clip(train_loss, 0.0, None)
    train_acc = np.clip(
        1.0 - 0.95 * np.exp(-2.5 * steps / memorisation_step)
        + 0.01 * rng.standard_normal(n_steps), 0.0, 1.0,
    )

    ramp = np.zeros(n_steps)
    mask = (steps >= grok_start_step) & (steps <= grok_complete_step)
    ramp[mask] = (
        (steps[mask] - grok_start_step)
        / (grok_complete_step - grok_start_step)
    )
    ramp[steps > grok_complete_step] = 1.0
    test_acc_clean = 0.05 + 0.95 * ramp
    test_acc = np.clip(test_acc_clean + 0.02 * rng.standard_normal(n_steps),
                        0.0, 1.0)
    test_loss = (1.2 * (1.0 - ramp) + 0.05 * ramp
                  + 0.08 * rng.standard_normal(n_steps))
    test_loss = np.clip(test_loss, 0.0, None)

    return GrokkingCurve(
        steps=steps.astype(int),
        train_loss=train_loss,
        test_loss=test_loss,
        train_acc=train_acc,
        test_acc=test_acc,
        memorisation_step=int(memorisation_step),
        grokking_step=int((grok_start_step + grok_complete_step) // 2),
    )
