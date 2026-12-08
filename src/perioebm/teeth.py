"""Tooth and site layout used throughout perioebm.

Internally a chart holds the 28 permanent teeth without third molars in a fixed order (FDI 17..11, 21..27,
37..31, 41..47; this equals NHANES Universal numbers 2-15 and 18-31) and six sites per tooth in NHANES order:
D disto-facial, M mid-facial, S mesio-facial, P disto-lingual, L mid-lingual, A mesio-lingual.
"""

from __future__ import annotations

import numpy as np

#: The 28 teeth (FDI) in internal column order.
TEETH_FDI: tuple[int, ...] = (
    17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27,
    37, 36, 35, 34, 33, 32, 31,
    41, 42, 43, 44, 45, 46, 47,
)
#: NHANES / ADA Universal numbers of the same teeth, same order.
TEETH_UNIVERSAL: tuple[int, ...] = (*range(2, 16), *range(18, 32))
UNIVERSAL_TO_FDI = dict(zip(TEETH_UNIVERSAL, TEETH_FDI, strict=True))
FDI_TO_UNIVERSAL = {v: k for k, v in UNIVERSAL_TO_FDI.items()}
_FDI_INDEX = {t: i for i, t in enumerate(TEETH_FDI)}

#: Site letters (NHANES order).
SITES: tuple[str, ...] = ("D", "M", "S", "P", "L", "A")
SITE_NAMES = {
    "D": "disto-facial", "M": "mid-facial", "S": "mesio-facial",
    "P": "disto-lingual", "L": "mid-lingual", "A": "mesio-lingual",
}
INTERDENTAL: tuple[int, ...] = (0, 2, 3, 5)  # D, S, P, A
DISTAL: tuple[int, ...] = (0, 3)  # D, P
MESIAL: tuple[int, ...] = (2, 5)  # S, A
FACIAL_MID, LINGUAL_MID = 1, 4  # M, L

#: Arch membership (0 upper, 1 lower) and position inside the arch (0..13, mesial neighbours differ by 1).
ARCH = np.array([0] * 14 + [1] * 14)
ARCH_POS = np.array(list(range(14)) * 2)
#: Quadrant of each internal tooth (1-4) and position within the quadrant (1 central incisor .. 7 second molar).
QUADRANT = np.array([t // 10 for t in TEETH_FDI])
POSITION = np.array([t % 10 for t in TEETH_FDI])
#: Second molars (their distal sites are ignored for the PD >= 6 mm complexity factor).
SECOND_MOLAR = POSITION == 7

#: Opposing pairs by anatomy: upper 1k occludes with lower 4k, upper 2k with lower 3k (k = 1..7).
OPPOSING_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (_FDI_INDEX[10 + k], _FDI_INDEX[40 + k]) for k in range(1, 8)
) + tuple((_FDI_INDEX[20 + k], _FDI_INDEX[30 + k]) for k in range(1, 8))


def tooth_index(fdi: int) -> int:
    """Column index (0-27) of an FDI tooth; ValueError for third molars, primary teeth or invalid numbers."""
    try:
        return _FDI_INDEX[int(fdi)]
    except (KeyError, ValueError, TypeError):
        raise ValueError(
            f"{fdi!r} is not one of the 28 permanent teeth without third molars (FDI 11-17, 21-27, 31-37, 41-47)"
        ) from None


def site_index(site: str) -> int:
    """Column index (0-5) of a site letter; ValueError otherwise."""
    s = str(site).strip().upper()
    if s not in SITES:
        raise ValueError(f"unknown site {site!r}; use one of {', '.join(SITES)} ({SITE_NAMES})")
    return SITES.index(s)


def nonadjacent_pair(teeth: np.ndarray) -> np.ndarray:
    """For a boolean (n, 28) array, True where at least two flagged teeth are not adjacent.

    Two teeth are adjacent when they stand next to each other in the same arch (so 11 and 21 are adjacent,
    11 and 41 are not). Two flagged teeth in different arches always form a non-adjacent pair; inside an arch a
    non-adjacent pair exists exactly when the flagged positions span two or more steps.
    """
    t = np.asarray(teeth, dtype=bool)
    if t.ndim != 2 or t.shape[1] != 28:
        raise ValueError(f"expected an (n, 28) array, got shape {t.shape}")
    out = np.zeros(t.shape[0], dtype=bool)
    any_arch = []
    for arch in (0, 1):
        sub = t[:, ARCH == arch]
        pos = ARCH_POS[ARCH == arch]
        has = sub.any(axis=1)
        lo = np.where(sub, pos, 99).min(axis=1)
        hi = np.where(sub, pos, -99).max(axis=1)
        out |= has & (hi - lo >= 2)
        any_arch.append(has)
    out |= any_arch[0] & any_arch[1]
    return out


def opposing_pairs(present: np.ndarray) -> np.ndarray:
    """Number of anatomically opposing pairs of natural teeth from an (n, 28) presence array."""
    p = np.asarray(present, dtype=bool)
    return sum((p[:, a] & p[:, b]).astype(int) for a, b in OPPOSING_PAIRS)


__all__ = [
    "ARCH", "ARCH_POS", "DISTAL", "FACIAL_MID", "FDI_TO_UNIVERSAL", "INTERDENTAL", "LINGUAL_MID", "MESIAL",
    "OPPOSING_PAIRS", "POSITION", "QUADRANT", "SECOND_MOLAR", "SITES", "SITE_NAMES", "TEETH_FDI",
    "TEETH_UNIVERSAL", "UNIVERSAL_TO_FDI", "nonadjacent_pair", "opposing_pairs", "site_index", "tooth_index",
]
