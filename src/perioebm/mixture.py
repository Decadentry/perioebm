"""Two-component Gaussian mixture models for biomarker events ("normal" versus "abnormal").

For every biomarker the event-based model needs p(x | not yet abnormal) and p(x | abnormal). Following the
Gaussian-mixture EBM of Young et al. (Brain 2014) as used by Wijeratne et al. (Front Big Data 2021), the normal
component is estimated on controls and the abnormal component is initialised on patients and refined by EM on the
pooled controls + patients (optionally the normal component is refined too: ``fix_normal=False``).
Values are assumed to increase with disease (attachment loss, probing depth, missing teeth);
pass ``direction=-1`` for a biomarker that falls with disease.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _norm_logpdf(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    z = (x - mu) / sd
    return -0.5 * z * z - np.log(sd) - _LOG_SQRT_2PI


@dataclass
class EventMixture:
    """Normal/abnormal Gaussian components of one biomarker (on the direction-adjusted scale)."""

    mu0: float
    sd0: float
    mu1: float
    sd1: float
    w1: float
    direction: int = 1

    def log_likelihoods(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(log p(x|normal), log p(x|abnormal)); NaN in x gives 0 for both (missing value = no information)."""
        v = self.direction * np.asarray(x, dtype=float)
        miss = np.isnan(v)
        v0 = np.where(miss, self.mu0, v)
        l0 = _norm_logpdf(v0, self.mu0, self.sd0)
        l1 = _norm_logpdf(v0, self.mu1, self.sd1)
        l0[miss] = 0.0
        l1[miss] = 0.0
        return l0, l1

    def prob_abnormal(self, x: np.ndarray) -> np.ndarray:
        """Posterior probability of the abnormal component using the mixture weight (NaN where x is NaN)."""
        l0, l1 = self.log_likelihoods(x)
        a = np.log(self.w1) + l1
        b = np.log1p(-self.w1) + l0
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(b - a))
        p[np.isnan(np.asarray(x, dtype=float))] = np.nan
        return p


def fit_event_mixture(
    x: np.ndarray,
    is_control: np.ndarray,
    is_patient: np.ndarray,
    direction: int = 1,
    n_iter: int = 200,
    min_sd: float | None = None,
    fix_normal: bool = False,
) -> EventMixture:
    """Fit one biomarker's mixture on controls + patients (people in neither group are ignored).

    ``min_sd`` floors both standard deviations (default: 5% of the pooled SD, at least 1e-3) so that heavily
    discretised measurements (whole-mm probing) cannot collapse a component. With ``fix_normal`` the normal
    component keeps its control estimates and only the abnormal component and weight are updated.
    """
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    if min_sd is not None and not min_sd > 0:
        raise ValueError("min_sd must be > 0")
    x = direction * np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if np.isinf(x).any():
        raise ValueError("x contains infinite values")
    ic, ip = np.asarray(is_control, dtype=bool), np.asarray(is_patient, dtype=bool)
    if ic.shape != x.shape or ip.shape != x.shape:
        raise ValueError("is_control and is_patient must have the same length as x")
    c = ic & ~np.isnan(x)
    p = ip & ~np.isnan(x)
    if c.sum() < 2 or p.sum() < 2:
        raise ValueError("need at least two controls and two patients with a non-missing value")
    xc, xp = x[c], x[p]
    data = np.concatenate([xc, xp])
    spread = float(np.std(data))
    if not np.isfinite(spread) or spread == 0:
        raise ValueError("biomarker has no variation (or overflows) among controls and patients")
    floor = min_sd if min_sd is not None else 0.05 * spread  # relative floor: invariant to the biomarker's units
    mu0, sd0 = float(np.mean(xc)), max(float(np.std(xc)), floor)
    mu1, sd1 = float(np.mean(xp)), max(float(np.std(xp)), floor)
    if mu1 <= mu0:
        raise ValueError(
            f"patients' mean ({mu1:.3g}) is not above controls' mean ({mu0:.3g}) on the direction-adjusted scale; "
            "check the biomarker direction"
        )
    w1 = float(p.sum() / (p.sum() + c.sum()))
    prev = -np.inf
    for _ in range(n_iter):
        a = np.log(w1) + _norm_logpdf(data, mu1, sd1)
        b = np.log1p(-w1) + _norm_logpdf(data, mu0, sd0)
        m = np.maximum(a, b)
        ll = float(np.sum(m + np.log(np.exp(a - m) + np.exp(b - m))))
        r = np.exp(a - m) / (np.exp(a - m) + np.exp(b - m))
        w1n = float(np.clip(r.mean(), 1e-3, 1 - 1e-3))
        mu1n = float(np.sum(r * data) / r.sum())
        sd1n = max(float(np.sqrt(np.sum(r * (data - mu1n) ** 2) / r.sum())), floor)
        mu0n, sd0n = mu0, sd0
        if not fix_normal:
            q = 1 - r
            mu0n = float(np.sum(q * data) / q.sum())
            sd0n = max(float(np.sqrt(np.sum(q * (data - mu0n) ** 2) / q.sum())), floor)
        if not np.all(np.isfinite([w1n, mu1n, sd1n, mu0n, sd0n])):
            raise ValueError("mixture fit became numerically unstable (non-finite parameters); rescale the biomarker")
        if mu1n <= mu0n:  # EM would swap the labels: keep the last ordered solution
            break
        mu0, sd0, mu1, sd1, w1 = mu0n, sd0n, mu1n, sd1n, w1n
        if abs(ll - prev) < 1e-8 * max(1.0, abs(ll)):
            break
        prev = ll
    return EventMixture(mu0, sd0, mu1, sd1, w1, direction)


__all__ = ["EventMixture", "fit_event_mixture"]
