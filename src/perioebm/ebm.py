"""Event-based model (EBM) of disease progression from cross-sectional data.

The model (Fonteijn et al., NeuroImage 2012; Young et al., Brain 2014; used across studies by Wijeratne et al.,
Front Big Data 2021) assumes every person sits at one stage k = 0..N of a single sequence S of N biomarker events.
At stage k the first k events of S have happened. With per-biomarker likelihoods p(x|E) and p(x|not E) and a
uniform prior over stages, the data likelihood is

    P(X | S) = prod_j  1/(N+1) * sum_k  prod_{i<=k} p(x_{j,S(i)} | E)  prod_{i>k} p(x_{j,S(i)} | not E).

Biomarkers are treated as conditionally independent given the stage (the standard EBM assumption). Missing
values contribute no information. The maximum-likelihood sequence is found by greedy ascent from several random
starts; uncertainty comes from Metropolis MCMC over sequences (positional variance) and from bootstrap re-fits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mixture import EventMixture, fit_event_mixture


def _logsumexp_rows(a: np.ndarray) -> np.ndarray:
    m = a.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=1, keepdims=True)))[:, 0]


@dataclass
class EventData:
    """Per-person log-likelihoods: log p(x|not E) (n, N) and log ratio log p(x|E) - log p(x|not E) (n, N)."""

    log_p0: np.ndarray
    log_ratio: np.ndarray

    @property
    def n_events(self) -> int:
        return int(self.log_ratio.shape[1])

    def stage_loglik(self, sequence: np.ndarray) -> np.ndarray:
        """(n, N+1) log-likelihood of each person at each stage 0..N under ``sequence``."""
        seq = np.asarray(sequence, dtype=int)
        base = self.log_p0.sum(axis=1, keepdims=True)
        cum = np.cumsum(self.log_ratio[:, seq], axis=1)
        return np.concatenate([base, base + cum], axis=1)

    def loglik(self, sequence: np.ndarray) -> float:
        """Total log-likelihood of ``sequence`` with a uniform stage prior."""
        sl = self.stage_loglik(sequence)
        return float(np.sum(_logsumexp_rows(sl)) - sl.shape[0] * np.log(sl.shape[1]))


def event_data(x: np.ndarray, mixtures: list[EventMixture]) -> EventData:
    """Turn an (n, N) biomarker matrix into :class:`EventData` with fitted mixtures."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(mixtures):
        raise ValueError(f"x must be (n, {len(mixtures)}), got {x.shape}")
    l0 = np.empty_like(x)
    l1 = np.empty_like(x)
    for i, m in enumerate(mixtures):
        l0[:, i], l1[:, i] = m.log_likelihoods(x[:, i])
    return EventData(l0, l1 - l0)


def greedy_sequence(data: EventData, n_starts: int = 10, rng: np.random.Generator | None = None,
                    max_sweeps: int = 200) -> tuple[np.ndarray, float]:
    """Maximum-likelihood sequence by greedy ascent (move one event to its best position, repeat) from random starts."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = data.n_events
    best_seq, best_ll = None, -np.inf
    for _ in range(max(1, n_starts)):
        seq = rng.permutation(n)
        ll = data.loglik(seq)
        for _sweep in range(max_sweeps):
            improved = False
            for ev in rng.permutation(n):
                rest = seq[seq != ev]
                cand = [np.insert(rest, pos, ev) for pos in range(n)]
                lls = [data.loglik(c) for c in cand]
                k = int(np.argmax(lls))
                if lls[k] > ll + 1e-9:
                    seq, ll, improved = cand[k], lls[k], True
            if not improved:
                break
        if ll > best_ll:
            best_seq, best_ll = seq.copy(), ll
    return best_seq, float(best_ll)


def mcmc_sequences(data: EventData, start: np.ndarray, n_iter: int = 20000, burn_in: int = 2000, thin: int = 10,
                   rng: np.random.Generator | None = None, return_acceptance: bool = False):
    """Metropolis sampler over sequences with random pairwise swaps; returns sampled sequences (m, N).

    With ``return_acceptance`` also returns the number of accepted proposals.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    if not 0 <= burn_in < n_iter or thin < 1:
        raise ValueError("need 0 <= burn_in < n_iter and thin >= 1")
    seq = np.asarray(start, dtype=int).copy()
    ll = data.loglik(seq)
    n = len(seq)
    out = []
    accepted = 0
    for it in range(n_iter):
        i, j = rng.choice(n, size=2, replace=False)
        prop = seq.copy()
        prop[i], prop[j] = prop[j], prop[i]
        llp = data.loglik(prop)
        if np.log(rng.random()) < llp - ll:
            seq, ll = prop, llp
            accepted += 1
        if it >= burn_in and (it - burn_in) % thin == 0:
            out.append(seq.copy())
    arr = np.array(out, dtype=int)
    return (arr, accepted) if return_acceptance else arr


def positional_variance(sequences: np.ndarray, order: np.ndarray | None = None) -> np.ndarray:
    """(N, N) matrix: row = event (in ``order``), column = position, value = proportion of samples."""
    s = np.asarray(sequences, dtype=int)
    n = s.shape[1]
    pos = np.argsort(s, axis=1)  # pos[m, event] = position of event in sample m
    mat = np.zeros((n, n))
    for ev in range(n):
        mat[ev] = np.bincount(pos[:, ev], minlength=n) / s.shape[0]
    if order is not None:
        mat = mat[np.asarray(order, dtype=int)]
    return mat


def kendall_tau(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Kendall rank correlation between two event sequences (1 = identical order, -1 = reversed)."""
    sa, sb = np.asarray(seq_a, dtype=int), np.asarray(seq_b, dtype=int)
    n = len(sa)
    if sa.shape != sb.shape or sorted(sa.tolist()) != list(range(n)) or sorted(sb.tolist()) != list(range(n)):
        raise ValueError("both sequences must be permutations of the same events 0..N-1")
    if n < 2:
        raise ValueError("need at least two events")
    a, b = np.argsort(sa), np.argsort(sb)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            conc += s > 0
            disc += s < 0
    return float((conc - disc) / (n * (n - 1) / 2))


@dataclass
class EBM:
    """Gaussian-mixture event-based model.

    Parameters
    ----------
    names: biomarker names.
    directions: +1 if the biomarker increases with disease, -1 if it decreases (default all +1).
    n_starts: random starts of the greedy search.
    seed: random seed.
    fix_normal: keep each normal component at its control estimate and refine only the abnormal component and
        weight by EM (default). ``False`` lets EM move both components; in the simulation study
        (results/simulation.json) this free EM drifted the normal component upwards for late events and recovered
        known sequences clearly worse.
    """

    names: list[str]
    directions: list[int] | None = None
    n_starts: int = 10
    seed: int = 0
    fix_normal: bool = True
    mixtures: list[EventMixture] = field(default_factory=list, init=False)
    sequence: np.ndarray | None = field(default=None, init=False)
    loglik: float = field(default=float("nan"), init=False)

    def __post_init__(self) -> None:
        self.names = list(self.names)
        if len(set(self.names)) != len(self.names) or len(self.names) < 2:
            raise ValueError("need at least two distinct biomarker names")
        if self.directions is None:
            self.directions = [1] * len(self.names)
        if len(self.directions) != len(self.names) or any(d not in (1, -1) for d in self.directions):
            raise ValueError("directions must be +1 or -1, one per name")

    def _check_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.names):
            raise ValueError(f"x must have shape (n, {len(self.names)}), got {x.shape}")
        if np.isinf(x).any():
            raise ValueError("x contains infinite values")
        return x

    def fit(self, x: np.ndarray, is_control: np.ndarray, is_patient: np.ndarray) -> EBM:
        """Fit mixtures on controls + patients, then the maximum-likelihood sequence on the same people."""
        x = self._check_x(x)
        c = np.asarray(is_control, dtype=bool)
        p = np.asarray(is_patient, dtype=bool)
        if c.shape != (x.shape[0],) or p.shape != (x.shape[0],):
            raise ValueError("is_control and is_patient must be boolean vectors of length n")
        if (c & p).any():
            raise ValueError("a person cannot be both control and patient")
        self.mixtures = []
        for i, d in enumerate(self.directions):
            try:
                self.mixtures.append(fit_event_mixture(x[:, i], c, p, direction=d, fix_normal=self.fix_normal))
            except ValueError as e:
                raise ValueError(f"biomarker {self.names[i]!r}: {e}") from None
        data = event_data(x[c | p], self.mixtures)
        self.sequence, self.loglik = greedy_sequence(data, self.n_starts, np.random.default_rng(self.seed))
        return self

    def _need_fit(self) -> None:
        if self.sequence is None:
            raise RuntimeError("call fit() first")

    def event_data(self, x: np.ndarray) -> EventData:
        self._need_fit()
        return event_data(self._check_x(x), self.mixtures)

    def stage_posterior(self, x: np.ndarray) -> np.ndarray:
        """(n, N+1) posterior probability of each stage (uniform prior).

        A person with every biomarker missing gets a uniform posterior (stage() then returns 0).
        """
        with np.errstate(invalid="ignore", over="ignore"):
            sl = self.event_data(x).stage_loglik(self.sequence)
            sl = sl - sl.max(axis=1, keepdims=True)
            p = np.exp(sl)
            p = p / p.sum(axis=1, keepdims=True)
        bad = ~np.isfinite(p).all(axis=1)
        if bad.any():
            raise ValueError(f"stage posterior is not finite for {int(bad.sum())} row(s); check for extreme values")
        return p

    def stage(self, x: np.ndarray) -> np.ndarray:
        """Most likely stage (0..N) per person."""
        return self.stage_posterior(x).argmax(axis=1)

    def expected_stage(self, x: np.ndarray) -> np.ndarray:
        post = self.stage_posterior(x)
        return post @ np.arange(post.shape[1])

    def mcmc(self, x: np.ndarray, is_control: np.ndarray, is_patient: np.ndarray, n_iter: int = 20000,
             burn_in: int = 2000, thin: int = 10, return_acceptance: bool = False):
        """MCMC samples of the sequence around the ML solution (fixed mixtures)."""
        self._need_fit()
        x = self._check_x(x)
        c, p = np.asarray(is_control, dtype=bool), np.asarray(is_patient, dtype=bool)
        if c.shape != (x.shape[0],) or p.shape != (x.shape[0],):
            raise ValueError("is_control and is_patient must be boolean vectors of length n")
        data = self.event_data(x[c | p])
        return mcmc_sequences(data, self.sequence, n_iter, burn_in, thin, np.random.default_rng(self.seed + 1),
                              return_acceptance)

    def ordered_names(self) -> list[str]:
        self._need_fit()
        return [self.names[i] for i in self.sequence]

    def to_dict(self) -> dict:
        self._need_fit()
        return {
            "sequence": self.ordered_names(),
            "loglik": self.loglik,
            "fix_normal": self.fix_normal,
            "mixtures": {
                n: {"mu_normal": m.direction * m.mu0, "sd_normal": m.sd0, "mu_abnormal": m.direction * m.mu1,
                    "sd_abnormal": m.sd1, "weight_abnormal": m.w1, "direction": m.direction}
                for n, m in zip(self.names, self.mixtures, strict=True)
            },
        }


__all__ = ["EBM", "EventData", "event_data", "greedy_sequence", "kendall_tau", "mcmc_sequences", "positional_variance"]
