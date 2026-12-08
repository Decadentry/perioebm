"""NHANES 2009-2014 loader for perioebm (periodontal exam, dentition, demographics, smoking, diabetes, HbA1c).

NHANES public-use files are produced by the US National Center for Health Statistics (CDC/NCHS) and are in the
public domain. ``scripts/download_nhanes.py`` downloads them; they are never redistributed in this repository.

Inclusion (the same rules as the author's acesperio package, after Tay et al., J Clin Periodontol 2025): age >= 30
years, dental (dentition) exam done, periodontal exam not excluded (status complete or partial), and no charting
refusal (tooth count missing, or a quadrant with permanent teeth but no PD or no CAL data). For the event-based
model only dentate people with interdental CAL on at least two teeth are kept (edentulous people have no
periodontal measurements).

Natural teeth (for edentulism and opposing pairs) are teeth coded 2 (permanent tooth present) in the dentition
exam, plus root fragments (code 5) that were probed; third molars are not counted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .teeth import INTERDENTAL, QUADRANT, SITES, TEETH_UNIVERSAL

CYCLES = {"F": "2009-2010", "G": "2011-2012", "H": "2013-2014"}
FILES = ("OHXPER", "DEMO", "OHXDEN", "SMQ", "DIQ", "GHB")
_TC28 = [f"OHX{u:02d}TC" for u in TEETH_UNIVERSAL]
_TC32 = [f"OHX{u:02d}TC" for u in range(1, 33)]


def _arr(per: pd.DataFrame, kind: str) -> np.ndarray:
    out = np.full((len(per), 28, 6), np.nan)
    for j, u in enumerate(TEETH_UNIVERSAL):
        for s, site in enumerate(SITES):
            col = f"OHX{u:02d}{kind}{site}"
            if col in per:
                v = per[col].to_numpy(dtype=float).round(0)
                v[v == 99] = np.nan
                out[:, j, s] = v
    return out


def _num(s: pd.Series, bad=(7, 9, 77, 99, 777, 999)) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce").round(0)
    return v.where(~v.isin(bad))


def load_cycle(
    raw_dir: str | Path, letter: str, min_age: int = 30
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """One cycle; returns (pd, cal, present, info, flow counts)."""
    raw = Path(raw_dir)
    rd = {name: pd.read_sas(raw / f"{name}_{letter}.xpt") for name in FILES}
    demo = rd["DEMO"][["SEQN", "RIDAGEYR", "RIAGENDR", "WTMEC2YR", "SDMVSTRA", "SDMVPSU"]]
    flow = {"cycle": CYCLES[letter], "participants": len(demo)}
    m = demo[demo["RIDAGEYR"] >= min_age]
    flow[f"age_{min_age}_plus"] = len(m)
    m = m.merge(rd["OHXDEN"][["SEQN", "OHDDESTS", *_TC32]], on="SEQN", how="left")
    m = m.merge(rd["OHXPER"], on="SEQN", how="left")
    m = m[(m["OHDDESTS"].round(0) == 1)]
    flow["dentition_exam_done"] = len(m)
    m = m[m["OHDPDSTS"].round(0).isin([1, 2])]
    flow["periodontal_exam_not_excluded"] = len(m)
    m = m.reset_index(drop=True)
    tc = m[_TC28].round(0).to_numpy()
    pdv, cal = _arr(m, "PC"), _arr(m, "LA")
    probed = ~(np.isnan(pdv).all(axis=2) & np.isnan(cal).all(axis=2))
    present = (tc == 2) | ((tc == 5) & probed)
    tc_missing = np.isnan(tc).any(axis=1)
    refusal = tc_missing.copy()
    for q in (1, 2, 3, 4):
        cols = QUADRANT == q
        has_teeth = (tc[:, cols] == 2).any(axis=1)
        no_pd = np.isnan(pdv[:, cols, :]).all(axis=(1, 2))
        no_cal = np.isnan(cal[:, cols, :]).all(axis=(1, 2))
        refusal |= has_teeth & (no_pd | no_cal)
    flow["excluded_charting_refusal"] = int(refusal.sum())
    cal_teeth = (~np.isnan(cal[:, :, list(INTERDENTAL)])).any(axis=2).sum(axis=1)
    few = ~refusal & (cal_teeth < 2)
    flow["excluded_edentulous_or_fewer_than_2_teeth_with_cal"] = int(few.sum())
    keep = ~refusal & ~few
    flow["analytic"] = int(keep.sum())
    m = m[keep].reset_index(drop=True)
    pdv, cal, present = pdv[keep], cal[keep], present[keep]

    smq = rd["SMQ"][["SEQN", "SMQ020", "SMQ040", "SMD650"]]
    diq = rd["DIQ"][["SEQN", "DIQ010"]]
    ghb = rd["GHB"][["SEQN", "LBXGH"]]
    x = m[["SEQN"]].merge(smq, on="SEQN", how="left").merge(diq, on="SEQN", how="left").merge(ghb, on="SEQN", how="left")
    ever = _num(x["SMQ020"])
    now = _num(x["SMQ040"])
    smoker = pd.Series(np.nan, index=x.index, dtype=float)
    smoker[(ever == 2) | (now == 3)] = 0
    smoker[(ever == 1) & now.isin([1, 2])] = 1
    cigs = pd.to_numeric(x["SMD650"], errors="coerce")
    cigs = cigs.where(cigs < 777)
    d = _num(x["DIQ010"])
    diabetes = d.map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0})
    info = pd.DataFrame({
        "id": m["SEQN"].astype(int).to_numpy(),
        "cycle": CYCLES[letter],
        "age": m["RIDAGEYR"].round(0).astype(int).to_numpy(),
        "sex": m["RIAGENDR"].round(0).map({1.0: "male", 2.0: "female"}).to_numpy(),
        "smoker": smoker.to_numpy(),
        "cigs_per_day": cigs.to_numpy(),
        "diabetes": diabetes.to_numpy(),
        "hba1c": pd.to_numeric(x["LBXGH"], errors="coerce").to_numpy(),
        "weight": m["WTMEC2YR"].to_numpy(dtype=float),
        "strata": m["SDMVSTRA"].round(0).astype(int).to_numpy(),
        "psu": m["SDMVPSU"].round(0).astype(int).to_numpy(),
    })
    return pdv, cal, present, info, flow


def load(raw_dir: str | Path, letters: str = "FGH", min_age: int = 30):
    """All requested cycles. Returns (pd, cal, present, info, flow table)."""
    up = str(letters).upper()
    if not up or any(c not in CYCLES for c in up) or len(set(up)) != len(up):
        raise ValueError(f"cycles must be distinct letters from {''.join(CYCLES)}")
    raw = Path(raw_dir)
    missing = [f"{n}_{c}.xpt" for c in up for n in FILES if not (raw / f"{n}_{c}.xpt").exists()]
    if missing:
        raise FileNotFoundError(f"missing NHANES files in {raw}: {', '.join(missing)} (run scripts/download_nhanes.py)")
    parts = [load_cycle(raw, c, min_age) for c in up]
    info = pd.concat([p[3] for p in parts], ignore_index=True)
    info["weight"] = info["weight"] / len(up)
    return (
        np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]), info, pd.DataFrame([p[4] for p in parts]),
    )


__all__ = ["CYCLES", "FILES", "load", "load_cycle"]
