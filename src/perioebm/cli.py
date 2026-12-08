"""Command-line interface: ``perioebm demo | fit | nhanes``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .ebm import EBM, kendall_tau
from .simulate import simulate

NOTICE = "Research and education use only; not a medical device."


def _demo(a: argparse.Namespace) -> int:
    rng = np.random.default_rng(a.seed)
    true = rng.permutation(a.events)
    x, c, p, stage = simulate(a.n // 3, a.n - a.n // 3, true, a.effect, 0.0, rng)
    m = EBM([f"b{i}" for i in range(a.events)], seed=a.seed).fit(x, c, p)
    out = {"true_sequence": [f"b{i}" for i in true], "estimated_sequence": m.ordered_names(),
           "kendall_tau": kendall_tau(true, m.sequence),
           "patients_stage_within_one": float(np.mean(np.abs(m.stage(x[p]) - stage[p]) <= 1)), "notice": NOTICE}
    print(json.dumps(out, indent=2))
    return 0


def _fit(a: argparse.Namespace) -> int:
    path = Path(a.csv)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        print(f"error: cannot read {path}: {e}", file=sys.stderr)
        return 2
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed:")]]
    if a.group not in df.columns:
        print(f"error: group column {a.group!r} not in CSV (columns: {', '.join(df.columns)})", file=sys.stderr)
        return 2
    if a.biomarkers:
        cols = [c.strip() for c in a.biomarkers.split(",") if c.strip()]
    else:
        cols = [c for c in df.columns if c not in (a.group, a.id)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"error: biomarker columns not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        x = df[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as e:
        print(f"error: biomarker columns must be numeric ({e})", file=sys.stderr)
        return 2
    g = df[a.group].astype(str).str.strip().str.lower()
    c, p = (g == a.control_label.lower()).to_numpy(), (g == a.patient_label.lower()).to_numpy()
    dirs = [1] * len(cols)
    if a.decreasing:
        for name in [n.strip() for n in a.decreasing.split(",") if n.strip()]:
            if name not in cols:
                print(f"error: --decreasing names an unknown biomarker {name!r}", file=sys.stderr)
                return 2
            dirs[cols.index(name)] = -1
    try:
        m = EBM(cols, dirs, seed=a.seed).fit(x, c, p)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    res = m.to_dict()
    res["n_controls"], res["n_patients"], res["notice"] = int(c.sum()), int(p.sum()), NOTICE
    if a.stages:
        post = m.stage_posterior(x)
        st = pd.DataFrame({"stage": post.argmax(axis=1), "expected_stage": post @ np.arange(post.shape[1])})
        if a.id and a.id in df.columns:
            st.insert(0, a.id, df[a.id].to_numpy())
        try:
            st.to_csv(a.stages, index=False)
        except OSError as e:
            print(f"error: cannot write {a.stages}: {e}", file=sys.stderr)
            return 2
        res["stages_written_to"] = a.stages
    print(json.dumps(res, indent=2))
    return 0


def _nhanes(a: argparse.Namespace) -> int:
    from .biomarkers import DEFAULT_BIOMARKERS, cdc_aap_level, periodontal_biomarkers
    from .nhanes import load

    try:
        pdv, cal, present, info, _ = load(a.raw, a.cycles)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cols = list(DEFAULT_BIOMARKERS[:8])
    x = periodontal_biomarkers(pdv, cal, present)[cols].to_numpy()
    lvl = cdc_aap_level(pdv, cal)
    m = EBM(cols, seed=a.seed).fit(x, lvl == 0, lvl >= 2)
    res = m.to_dict()
    res.update({"cycles": a.cycles, "n": int(len(x)), "stage_counts": np.bincount(m.stage(x), minlength=9).tolist(),
                "notice": NOTICE})
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="perioebm", description=f"Event-based models of periodontal progression. {NOTICE}")
    ap.add_argument("--version", action="version", version=f"perioebm {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="simulate data with a known sequence and recover it")
    d.add_argument("--n", type=int, default=900)
    d.add_argument("--events", type=int, default=6)
    d.add_argument("--effect", type=float, default=2.0)
    d.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("fit", help="fit an EBM to a CSV with biomarker columns and a group column")
    f.add_argument("csv")
    f.add_argument("--group", default="group", help="column with control/patient labels (others are staged only)")
    f.add_argument("--control-label", default="control")
    f.add_argument("--patient-label", default="patient")
    f.add_argument("--biomarkers", default="",
                   help="comma-separated columns (default: all except group, id and pandas index columns; "
                        "name them explicitly if the CSV has other ID columns)")
    f.add_argument("--decreasing", default="", help="comma-separated biomarkers that fall with disease")
    f.add_argument("--id", default="id")
    f.add_argument("--stages", default="", help="write per-person stages to this CSV")
    f.add_argument("--seed", type=int, default=0)
    n = sub.add_parser("nhanes", help="primary NHANES 2009-2014 model (needs scripts/download_nhanes.py)")
    n.add_argument("--raw", default="data/raw")
    n.add_argument("--cycles", default="FGH")
    n.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        if a.n < 30 or not 2 <= a.events <= 20 or a.effect <= 0:
            print("error: need --n >= 30, 2 <= --events <= 20 and --effect > 0", file=sys.stderr)
            return 2
        return _demo(a)
    if a.cmd == "fit":
        return _fit(a)
    return _nhanes(a)


if __name__ == "__main__":
    raise SystemExit(main())
