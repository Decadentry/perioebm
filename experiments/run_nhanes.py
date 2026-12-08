"""All NHANES 2009-2014 analyses and the simulation study behind the README and technical note.

Usage: python experiments/run_nhanes.py [data/raw]   (download first: python scripts/download_nhanes.py)
Writes results/*.json and docs/figures/*.png. About 3 minutes on 2 CPU cores.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perioebm import EBM, kendall_tau, positional_variance, simulate  # noqa: E402
from perioebm.biomarkers import DEFAULT_BIOMARKERS, cdc_aap_level, periodontal_biomarkers  # noqa: E402
from perioebm.nhanes import load  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
PRIMARY = list(DEFAULT_BIOMARKERS[:8])  # 6 regional CAL + 2 PD; missing teeth only in a sensitivity analysis
N_BOOT = 100
N_FOLDS = 10
SEED = 2026


def dump(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    with open(RES / name, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    print("wrote", RES / name)


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def main(raw: str = "data/raw") -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pdv, cal, present, info, flow = load(ROOT / raw if not Path(raw).is_absolute() else raw)
    Xdf = periodontal_biomarkers(pdv, cal, present)
    lvl = cdc_aap_level(pdv, cal)
    ctrl, pat = lvl == 0, lvl >= 2
    X = Xdf[PRIMARY].to_numpy()
    cycles = info["cycle"].to_numpy()

    dump("cohort.json", {
        "flow": flow.to_dict(orient="records"),
        "n_analytic": int(len(info)),
        "cdc_aap_counts": {k: int((lvl == i).sum()) for i, k in enumerate(["none", "mild", "moderate", "severe"])},
        "controls": "CDC/AAP no periodontitis", "patients": "CDC/AAP moderate or severe",
        "n_controls": int(ctrl.sum()), "n_patients": int(pat.sum()), "n_mild_staged_only": int((lvl == 1).sum()),
        "missing_fraction": {k: round(float(v), 4) for k, v in Xdf.isna().mean().items()},
        "age_mean_sd": {g: [float(info.age[m].mean()), float(info.age[m].std())]
                        for g, m in (("controls", ctrl), ("patients", pat))},
        "by_cycle": {
            cy: {"n": int((cycles == cy).sum()),
                 "cdc_aap_counts": {k: int(((lvl == i) & (cycles == cy)).sum())
                                    for i, k in enumerate(["none", "mild", "moderate", "severe"])},
                 "mean_site_pd_mm": round(float(np.nanmean(pdv[cycles == cy][present[cycles == cy]])), 3),
                 "mean_site_cal_mm": round(float(np.nanmean(cal[cycles == cy][present[cycles == cy]])), 3)}
            for cy in sorted(set(cycles))
        },
        "biomarker_means_by_cdc_aap": {
            k: {c: round(float(v), 3) for c, v in Xdf[lvl == i].mean().items()}
            for i, k in enumerate(["none", "mild", "moderate", "severe"])
        },
    })

    # 1. main fit + MCMC
    m = EBM(PRIMARY, n_starts=20, seed=SEED).fit(X, ctrl, pat)
    samples, n_acc = m.mcmc(X, ctrl, pat, n_iter=30000, burn_in=5000, thin=10, return_acceptance=True)
    pvd_mcmc = positional_variance(samples, m.sequence)
    post = m.stage_posterior(X)
    st = post.argmax(axis=1)
    est = post @ np.arange(post.shape[1])
    uniq, cnt = np.unique([tuple(s) for s in samples], axis=0, return_counts=True)
    top = uniq[np.argmax(cnt)]
    age = info["age"].to_numpy(dtype=float)
    smoker = info["smoker"].to_numpy(dtype=float)
    diab = info["diabetes"].to_numpy(dtype=float)
    male = (info["sex"] == "male").to_numpy(dtype=float)
    ok = ~np.isnan(smoker) & ~np.isnan(diab)
    Z = np.column_stack([(age - 50) / 10, male, smoker, diab])[ok]
    beta = ols(est[ok], Z)
    boots = []
    idx_ok = np.flatnonzero(ok)
    for _ in range(500):
        b = rng.choice(len(idx_ok), len(idx_ok))
        boots.append(ols(est[ok][b], Z[b]))
    boots = np.array(boots)
    coef = {name: {"estimate": float(beta[i + 1]), "ci95": [float(np.percentile(boots[:, i + 1], 2.5)),
                                                            float(np.percentile(boots[:, i + 1], 97.5))]}
            for i, name in enumerate(["age_per_10y", "male", "current_smoker", "diabetes"])}
    bands = [(30, 39), (40, 49), (50, 59), (60, 69), (70, 80)]
    by_band = {}
    for lo, hi in bands:
        sel = (age >= lo) & (age <= hi)
        by_band[f"{lo}-{hi}"] = {
            grp: {"n": int((sel & g).sum()), "mean_expected_stage": float(est[sel & g].mean()) if (sel & g).any() else None}
            for grp, g in (("never_or_former", smoker == 0), ("current", smoker == 1))
        }
    rho_age = stats.spearmanr(st, age)
    rho_cdc = stats.spearmanr(st, lvl)
    rho_mt = stats.spearmanr(st, Xdf["missing_teeth"].to_numpy())
    stage_by_cdc = {k: np.bincount(st[lvl == i], minlength=len(PRIMARY) + 1).tolist()
                    for i, k in enumerate(["none", "mild", "moderate", "severe"])}
    dump("main.json", {
        **m.to_dict(),
        "biomarkers": PRIMARY,
        "mcmc": {"iterations": 30000, "burn_in": 5000, "thin": 10, "samples": int(len(samples)),
                 "proposal": "random pairwise swaps, Metropolis", "accepted_proposals": int(n_acc),
                 "share_of_samples_equal_to_ml_sequence": float(np.mean([(s == m.sequence).all() for s in samples])),
                 "most_frequent_sequence": [PRIMARY[i] for i in top],
                 "positional_variance": pvd_mcmc.round(4).tolist()},
        "stage_counts": np.bincount(st, minlength=len(PRIMARY) + 1).tolist(),
        "stage_counts_by_cdc_aap": stage_by_cdc,
        "spearman_stage_age": {"rho": float(rho_age.statistic), "p": float(rho_age.pvalue)},
        "spearman_stage_cdc_aap_all_levels": {"rho": float(rho_cdc.statistic), "p": float(rho_cdc.pvalue)},
        "spearman_stage_missing_teeth_not_used_in_fit": {"rho": float(rho_mt.statistic), "p": float(rho_mt.pvalue)},
        "mild_mean_expected_stage": float(est[lvl == 1].mean()),
        "mean_expected_stage_by_cdc_aap": {k: float(est[lvl == i].mean())
                                           for i, k in enumerate(["none", "mild", "moderate", "severe"])},
        "age_note": "NHANES top-codes age at 80 years",
        "expected_stage_regression": {
            "n": int(ok.sum()), "model": "OLS expected stage ~ age/10 + male + current smoker + diabetes",
            "intercept_at_age_50": float(beta[0]), "coefficients": coef,
            "ci": "percentile bootstrap over persons, 500 resamples (not survey-design based)",
        },
        "expected_stage_by_age_band_and_smoking": by_band,
    })

    # 2. bootstrap (mixtures + sequence re-fitted)
    bseq = []
    n = len(X)
    for b in range(N_BOOT):
        i = rng.choice(n, n)
        mb = EBM(PRIMARY, n_starts=5, seed=SEED + b).fit(X[i], ctrl[i], pat[i])
        bseq.append(mb.sequence)
    bseq = np.array(bseq)
    taus = [kendall_tau(m.sequence, s) for s in bseq]
    dump("bootstrap.json", {
        "n_bootstrap": N_BOOT,
        "positional_variance": positional_variance(bseq, m.sequence).round(4).tolist(),
        "share_identical_to_ml": float(np.mean([(s == m.sequence).all() for s in bseq])),
        "kendall_tau_to_ml": {"mean": float(np.mean(taus)), "min": float(np.min(taus)),
                              "p05": float(np.percentile(taus, 5))},
        "position_of_event": {PRIMARY[e]: {"ml": int(np.where(m.sequence == e)[0][0]),
                                           "bootstrap_mode": int(np.bincount(np.argsort(bseq, axis=1)[:, e]).argmax()),
                                           "share_at_ml_position": float(np.mean(np.argsort(bseq, axis=1)[:, e]
                                                                                 == np.where(m.sequence == e)[0][0]))}
                              for e in range(len(PRIMARY))},
    })

    # 3. per-cycle fits ("multi-study" consistency) + cross-cycle staging
    cyc = {}
    models = {}
    for cy in sorted(set(cycles)):
        s = cycles == cy
        mc = EBM(PRIMARY, n_starts=20, seed=SEED).fit(X[s], ctrl[s], pat[s])
        models[cy] = mc
        cyc[cy] = {"n_controls": int((ctrl & s).sum()), "n_patients": int((pat & s).sum()),
                   "sequence": mc.ordered_names(), "kendall_tau_to_pooled": kendall_tau(m.sequence, mc.sequence)}
    names = sorted(models)
    pair = {f"{a} vs {b}": kendall_tau(models[a].sequence, models[b].sequence)
            for i, a in enumerate(names) for b in names[i + 1:]}
    s_tr = cycles != "2013-2014"
    s_te = cycles == "2013-2014"
    m_tr = EBM(PRIMARY, n_starts=20, seed=SEED).fit(X[s_tr], ctrl[s_tr], pat[s_tr])
    st_cross = m_tr.stage(X[s_te])
    st_own = models["2013-2014"].stage(X[s_te])
    dump("cycles.json", {
        "per_cycle": cyc, "pairwise_kendall_tau": pair,
        "cross_cycle_staging": {
            "train": "2009-2012", "test": "2013-2014", "train_sequence": m_tr.ordered_names(),
            "spearman_test_stage_cross_vs_own_fit": float(stats.spearmanr(st_cross, st_own).statistic),
            "exact_stage_agreement": float(np.mean(st_cross == st_own)),
            "within_one_stage": float(np.mean(np.abs(st_cross - st_own) <= 1)),
            "spearman_cross_stage_vs_cdc_aap": float(stats.spearmanr(st_cross, lvl[s_te]).statistic),
        },
    })

    # 4. cross-validation: out-of-fold staging
    folds = rng.permutation(n) % N_FOLDS
    oof = np.empty(n, dtype=int)
    ftau = []
    for f in range(N_FOLDS):
        tr = folds != f
        mf = EBM(PRIMARY, n_starts=5, seed=SEED + f).fit(X[tr], ctrl[tr], pat[tr])
        oof[~tr] = mf.stage(X[~tr])
        ftau.append(kendall_tau(m.sequence, mf.sequence))
    dump("cv.json", {
        "folds": N_FOLDS, "kendall_tau_fold_vs_full": {"mean": float(np.mean(ftau)), "min": float(np.min(ftau))},
        "spearman_oof_vs_in_sample_stage": float(stats.spearmanr(oof, st).statistic),
        "exact_agreement_oof_vs_in_sample": float(np.mean(oof == st)),
        "spearman_oof_stage_vs_age": float(stats.spearmanr(oof, age).statistic),
        "spearman_oof_stage_vs_cdc_aap": float(stats.spearmanr(oof, lvl).statistic),
    })

    # 5. sensitivity analyses
    sens = {}
    full = list(DEFAULT_BIOMARKERS)
    Xm = Xdf[full].to_numpy().copy()
    Xm[:, -1] = np.log1p(Xm[:, -1])
    ms = EBM(full, n_starts=20, seed=SEED).fit(Xm, ctrl, pat)
    sens["plus_log_missing_teeth"] = {"sequence": ms.ordered_names(),
                                      "kendall_tau_periodontal_events_to_primary": kendall_tau(
                                          m.sequence, np.array([e for e in ms.sequence if e < 8]))}
    ms = EBM(PRIMARY, n_starts=20, seed=SEED).fit(X, ctrl, lvl == 3)
    sens["patients_severe_only"] = {"n_patients": int((lvl == 3).sum()), "sequence": ms.ordered_names(),
                                    "kendall_tau_to_primary": kendall_tau(m.sequence, ms.sequence)}
    healthy = (smoker == 0) & (diab == 0)
    ms = EBM(PRIMARY, n_starts=20, seed=SEED).fit(X, ctrl & healthy, pat & healthy)
    sens["nonsmokers_without_diabetes"] = {"n_controls": int((ctrl & healthy).sum()),
                                           "n_patients": int((pat & healthy).sum()), "sequence": ms.ordered_names(),
                                           "kendall_tau_to_primary": kendall_tau(m.sequence, ms.sequence)}
    young = age < 50
    ms = EBM(PRIMARY, n_starts=20, seed=SEED).fit(X, ctrl & young, pat)
    sens["controls_under_50"] = {"n_controls": int((ctrl & young).sum()), "sequence": ms.ordered_names(),
                                 "kendall_tau_to_primary": kendall_tau(m.sequence, ms.sequence)}
    cal_only = PRIMARY[:6]
    ms = EBM(cal_only, n_starts=20, seed=SEED).fit(Xdf[cal_only].to_numpy(), ctrl, pat)
    sens["cal_regions_only"] = {"sequence": ms.ordered_names(),
                                "kendall_tau_to_primary_cal_events": kendall_tau(
                                    np.array([e for e in m.sequence if e < 6]), ms.sequence)}
    ms = EBM(PRIMARY, n_starts=20, seed=SEED, fix_normal=False).fit(X, ctrl, pat)
    sens["free_em_mixtures"] = {"sequence": ms.ordered_names(), "kendall_tau_to_primary": kendall_tau(m.sequence, ms.sequence)}
    dump("sensitivity.json", sens)

    # 6. simulation: recovery of a known sequence
    sim = []
    true = np.random.default_rng(7).permutation(8)
    for fix in (True, False):
        for n_pat in (100, 300, 1000, 3000):
            for effect in (1.0, 2.0):
                for rho in (0.0, 0.5):
                    tt, acc, failed = [], [], 0
                    for r in range(20):
                        g = np.random.default_rng(1000 * r + n_pat)
                        xs, cs, ps, ts = simulate(n_pat // 2, n_pat, true, effect, rho, g)
                        try:
                            ms = EBM([f"b{i}" for i in range(8)], n_starts=5, seed=r, fix_normal=fix).fit(xs, cs, ps)
                        except ValueError:  # a late event can leave patients' sample mean below controls' at small n
                            failed += 1
                            continue
                        tt.append(kendall_tau(true, ms.sequence))
                        acc.append(float(np.mean(np.abs(ms.stage(xs[ps]) - ts[ps]) <= 1)))
                    sim.append({"mixture": "fixed normal (default)" if fix else "free EM",
                                "n_patients": n_pat, "n_controls": n_pat // 2, "effect_sd": effect,
                                "noise_correlation": rho, "reps": 20, "fits_failed": failed,
                                "kendall_tau_mean": float(np.mean(tt)) if tt else None,
                                "kendall_tau_min": float(np.min(tt)) if tt else None,
                                "share_exact": float(np.mean(np.array(tt) == 1)) if tt else None,
                                "patient_stage_within_one_mean": float(np.mean(acc)) if acc else None})
    dump("simulation.json", {"n_events": 8, "true_sequence": true.tolist(), "grid": sim})

    figures(m, pvd_mcmc, np.array(json.load(open(RES / "bootstrap.json"))["positional_variance"]), age, est, smoker)
    print(f"done in {time.time() - t0:.0f} s")


def figures(m, pvd_mcmc, pvd_boot, age, est, smoker) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    labels = [s.replace("cal_", "CAL ").replace("pd_", "PD ").replace("_", " ") for s in m.ordered_names()]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.imshow(pvd_boot, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(range(1, len(labels) + 1))
    ax.set_xlabel("Event position")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Positional variance, 100 bootstrap re-fits\nNHANES 2009-2014 (rows: ML sequence)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "positional_variance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for grp, sel, col in (("never/former smoker", smoker == 0, "#1f77b4"), ("current smoker", smoker == 1, "#d62728")):
        xs = np.arange(30, 80, 5)  # last band 75-80 (age top-coded at 80)
        ys = [est[sel & (age >= a) & (age < a + 5)].mean() for a in xs]
        ax.plot(xs + 2.5, ys, "o-", color=col, label=grp)
    ax.set_xlabel("Age (years, 5-year bands; 80 = 80 or older)")
    ax.set_ylabel("Mean expected EBM stage (0-8)")
    ax.legend(frameon=False)
    ax.set_title("EBM stage by age and smoking, NHANES 2009-2014", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "stage_by_age_smoking.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
