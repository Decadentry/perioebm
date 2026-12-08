"""Synthetic data from the event-based model's own generative process (for tests and recovery experiments)."""

from __future__ import annotations

import numpy as np


def simulate(
    n_controls: int,
    n_patients: int,
    sequence: np.ndarray,
    effect: float = 2.0,
    noise_correlation: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, is_control, is_patient, true_stage).

    Controls sit at stage 0; patients get a uniform stage 1..N. Biomarker i is N(0, 1) before its event and
    N(effect, 1) after it. ``noise_correlation`` > 0 adds a shared per-person noise term (equicorrelated noise),
    which breaks the EBM's conditional-independence assumption on purpose.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    seq = np.asarray(sequence, dtype=int)
    n_ev = len(seq)
    if sorted(seq.tolist()) != list(range(n_ev)):
        raise ValueError("sequence must be a permutation of 0..N-1")
    if not 0 <= noise_correlation < 1:
        raise ValueError("noise_correlation must be in [0, 1)")
    if n_controls < 0 or n_patients < 0:
        raise ValueError("group sizes must be non-negative")
    n = n_controls + n_patients
    stage = np.concatenate([np.zeros(n_controls, int), rng.integers(1, n_ev + 1, n_patients)])
    pos = np.argsort(seq)
    abnormal = pos[None, :] < stage[:, None]
    shared = rng.standard_normal((n, 1))
    own = rng.standard_normal((n, n_ev))
    noise = np.sqrt(noise_correlation) * shared + np.sqrt(1 - noise_correlation) * own
    x = noise + effect * abnormal
    is_c = np.zeros(n, bool)
    is_c[:n_controls] = True
    return x, is_c, ~is_c, stage


__all__ = ["simulate"]
