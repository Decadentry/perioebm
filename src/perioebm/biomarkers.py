"""Per-person periodontal biomarkers from full-mouth charts.

Regions (third molars excluded): upper/lower molars (FDI x6-x7), upper/lower premolars (x4-x5) and upper/lower
anterior teeth (x1-x3). For each region the biomarker is the mean interdental clinical attachment level (CAL,
mm) over the recorded interdental sites (distal and mesial, facial and lingual) of the teeth present; a region
without any recorded site is missing (NaN), which the EBM treats as "no information". Two probing-depth
biomarkers (mean interdental PD at molars and at non-molar teeth) and the number of missing teeth complete the
default set of nine events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .teeth import INTERDENTAL, POSITION, QUADRANT

UPPER = np.isin(QUADRANT, (1, 2))
LOWER = ~UPPER
MOLAR = np.isin(POSITION, (6, 7))
PREMOLAR = np.isin(POSITION, (4, 5))
ANTERIOR = POSITION <= 3
REGIONS: dict[str, np.ndarray] = {
    "upper_molar": UPPER & MOLAR,
    "upper_premolar": UPPER & PREMOLAR,
    "upper_anterior": UPPER & ANTERIOR,
    "lower_molar": LOWER & MOLAR,
    "lower_premolar": LOWER & PREMOLAR,
    "lower_anterior": LOWER & ANTERIOR,
}
#: Default biomarker set, in the column order of :func:`periodontal_biomarkers`.
DEFAULT_BIOMARKERS: tuple[str, ...] = (
    *(f"cal_{r}" for r in REGIONS), "pd_molar", "pd_nonmolar", "missing_teeth",
)


def _region_mean(a: np.ndarray, teeth: np.ndarray, present: np.ndarray) -> np.ndarray:
    sub = a[:, teeth][:, :, list(INTERDENTAL)].copy()
    sub[~present[:, teeth]] = np.nan
    cnt = (~np.isnan(sub)).sum(axis=(1, 2))
    tot = np.nansum(sub, axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = tot / cnt
    out[cnt == 0] = np.nan
    return out


def periodontal_biomarkers(pd_mm: np.ndarray, cal_mm: np.ndarray, present: np.ndarray | None = None) -> pd.DataFrame:
    """Biomarker table (one row per person, columns :data:`DEFAULT_BIOMARKERS`) from (n, 28, 6) PD/CAL arrays.

    ``present`` (n, 28) marks natural teeth; by default a tooth is present when any site has a PD or CAL value.
    """
    pdv = np.asarray(pd_mm, dtype=float)
    cal = np.asarray(cal_mm, dtype=float)
    if pdv.ndim != 3 or pdv.shape[1:] != (28, 6) or cal.shape != pdv.shape:
        raise ValueError(f"pd and cal must both have shape (n, 28, 6); got {pdv.shape} and {cal.shape}")
    if present is None:
        present = ~(np.isnan(pdv).all(axis=2) & np.isnan(cal).all(axis=2))
    present = np.asarray(present, dtype=bool)
    if present.shape != pdv.shape[:2]:
        raise ValueError("present must have shape (n, 28)")
    cols = {f"cal_{r}": _region_mean(cal, t, present) for r, t in REGIONS.items()}
    cols["pd_molar"] = _region_mean(pdv, MOLAR, present)
    cols["pd_nonmolar"] = _region_mean(pdv, ~MOLAR, present)
    cols["missing_teeth"] = (28 - present.sum(axis=1)).astype(float)
    return pd.DataFrame(cols)[list(DEFAULT_BIOMARKERS)]


def cdc_aap_level(pd_mm: np.ndarray, cal_mm: np.ndarray) -> np.ndarray:
    """CDC/AAP surveillance case definition (Eke et al., J Periodontol 2012): 0 none, 1 mild, 2 moderate, 3 severe.

    Interdental sites only; "not on the same tooth" = threshold met on at least two different teeth. As in the
    author's acesperio package, the mild CAL >= 3 mm criterion is also read as "on two different teeth" (Eke et al.
    write "2 interproximal sites"; the stricter reading is disclosed in the README).
    """
    pa, ca = np.asarray(pd_mm, dtype=float), np.asarray(cal_mm, dtype=float)
    if pa.ndim != 3 or pa.shape[1:] != (28, 6) or ca.shape != pa.shape:
        raise ValueError(f"pd and cal must both have shape (n, 28, 6); got {pa.shape} and {ca.shape}")
    ip = list(INTERDENTAL)
    p = np.nan_to_num(pa[:, :, ip], nan=-np.inf)
    c = np.nan_to_num(ca[:, :, ip], nan=-np.inf)

    def teeth(a, t):
        return (a >= t).any(axis=2).sum(axis=1)

    def sites(a, t):
        return (a >= t).sum(axis=(1, 2))

    severe = (teeth(c, 6) >= 2) & (sites(p, 5) >= 1)
    moderate = (teeth(c, 4) >= 2) | (teeth(p, 5) >= 2)
    mild = (teeth(c, 3) >= 2) & ((teeth(p, 4) >= 2) | (sites(p, 5) >= 1))
    out = np.zeros(p.shape[0], dtype=int)
    out[mild] = 1
    out[moderate] = 2
    out[severe] = 3
    return out


__all__ = ["DEFAULT_BIOMARKERS", "REGIONS", "cdc_aap_level", "periodontal_biomarkers"]
