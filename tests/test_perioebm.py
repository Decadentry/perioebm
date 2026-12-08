import itertools
import json

import numpy as np
import pandas as pd
import pytest

from perioebm import EBM, cdc_aap_level, fit_event_mixture, kendall_tau, periodontal_biomarkers, positional_variance, simulate
from perioebm.cli import main
from perioebm.ebm import event_data, greedy_sequence, mcmc_sequences
from perioebm.mixture import EventMixture


def test_simulate_shapes_and_stages():
    x, c, p, st = simulate(50, 100, np.array([2, 0, 1]), rng=np.random.default_rng(1))
    assert x.shape == (150, 3) and c.sum() == 50 and p.sum() == 100
    assert (st[c] == 0).all() and st[p].min() >= 1 and st[p].max() <= 3


@pytest.mark.parametrize("bad", [np.array([0, 0, 1]), np.array([1, 2, 3])])
def test_simulate_rejects_non_permutation(bad):
    with pytest.raises(ValueError):
        simulate(5, 5, bad)


def test_mixture_recovers_components():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)])
    c = np.r_[np.ones(2000, bool), np.zeros(2000, bool)]
    m = fit_event_mixture(x, c, ~c)
    assert abs(m.mu0) < 0.2 and abs(m.mu1 - 3) < 0.2 and abs(m.w1 - 0.5) < 0.1
    assert m.mu1 > m.mu0


def test_mixture_direction_and_errors():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(5, 1, 300), rng.normal(2, 1, 300)])
    c = np.r_[np.ones(300, bool), np.zeros(300, bool)]
    with pytest.raises(ValueError, match="direction"):
        fit_event_mixture(x, c, ~c)
    m = fit_event_mixture(x, c, ~c, direction=-1)
    assert m.direction * m.mu1 < m.direction * m.mu0
    with pytest.raises(ValueError):
        fit_event_mixture(x, np.zeros(600, bool), ~c)
    with pytest.raises(ValueError):
        fit_event_mixture(x, c, ~c, direction=0)


def test_missing_values_carry_no_information():
    m = EventMixture(0, 1, 2, 1, 0.5)
    l0, l1 = m.log_likelihoods(np.array([np.nan, 1.0]))
    assert l0[0] == 0 and l1[0] == 0 and np.isfinite(l0[1])
    assert np.isnan(m.prob_abnormal(np.array([np.nan]))[0])


def test_greedy_equals_brute_force_on_small_problem():
    rng = np.random.default_rng(5)
    x, c, p, _ = simulate(60, 120, np.array([3, 1, 0, 4, 2]), effect=1.0, rng=rng)
    m = EBM([f"b{i}" for i in range(5)], n_starts=10).fit(x, c, p)
    data = event_data(x, m.mixtures)
    best = max(itertools.permutations(range(5)), key=lambda s: data.loglik(np.array(s)))
    assert data.loglik(np.array(best)) == pytest.approx(m.loglik, abs=1e-6)


def test_recovers_known_sequence_with_strong_signal():
    true = np.array([4, 2, 0, 5, 1, 3])
    x, c, p, st = simulate(400, 1200, true, effect=3.0, rng=np.random.default_rng(2))
    m = EBM([f"b{i}" for i in range(6)]).fit(x, c, p)
    assert kendall_tau(true, m.sequence) == 1.0
    assert np.mean(np.abs(m.stage(x) - st) <= 1) > 0.9
    post = m.stage_posterior(x)
    assert post.shape == (1600, 7) and np.allclose(post.sum(axis=1), 1)
    assert m.ordered_names()[0] == "b4"


def test_stage_loglik_matches_direct_product():
    m = EventMixture(0, 1, 2, 1, 0.5)
    x = np.array([[0.5, 2.5, -1.0]])
    data = event_data(x, [m, m, m])
    seq = np.array([2, 0, 1])
    sl = data.stage_loglik(seq)
    l0, l1 = m.log_likelihoods(x[0])
    for k in range(4):
        abn = set(seq[:k].tolist())
        direct = sum(l1[i] if i in abn else l0[i] for i in range(3))
        assert sl[0, k] == pytest.approx(direct)


def test_kendall_tau_and_positional_variance():
    assert kendall_tau([0, 1, 2], [0, 1, 2]) == 1
    assert kendall_tau([0, 1, 2], [2, 1, 0]) == -1
    with pytest.raises(ValueError):
        kendall_tau([0, 1], [0, 1, 2])
    pv = positional_variance(np.array([[0, 1, 2], [1, 0, 2]]))
    assert np.allclose(pv.sum(axis=1), 1) and pv[2, 2] == 1 and pv[0, 0] == 0.5


def test_mcmc_returns_permutations():
    x, c, p, _ = simulate(50, 100, np.array([1, 0, 2]), rng=np.random.default_rng(3))
    m = EBM(["a", "b", "c"]).fit(x, c, p)
    data = event_data(x, m.mixtures)
    s = mcmc_sequences(data, m.sequence, n_iter=500, burn_in=100, thin=5)
    assert s.shape == (80, 3) and all(sorted(r) == [0, 1, 2] for r in s)
    s2 = m.mcmc(x, c, p, n_iter=300, burn_in=0, thin=10)
    assert s2.shape == (30, 3)
    seq, ll = greedy_sequence(data, n_starts=2)
    assert ll == pytest.approx(data.loglik(seq))


def test_ebm_input_validation():
    with pytest.raises(ValueError):
        EBM(["a"])
    with pytest.raises(ValueError):
        EBM(["a", "a"])
    with pytest.raises(ValueError):
        EBM(["a", "b"], directions=[1])
    m = EBM(["a", "b"])
    with pytest.raises(RuntimeError):
        m.stage(np.zeros((2, 2)))
    x = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError):
        m.fit(x[:, :1], np.ones(10, bool), np.zeros(10, bool))
    with pytest.raises(ValueError):
        m.fit(x, np.ones(10, bool), np.ones(10, bool))
    bad = x.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        m.fit(bad, np.r_[np.ones(5, bool), np.zeros(5, bool)], np.r_[np.zeros(5, bool), np.ones(5, bool)])


def _chart(cal_value, pd_value=2.0, n=1):
    pdv = np.full((n, 28, 6), pd_value)
    cal = np.full((n, 28, 6), cal_value)
    return pdv, cal


def test_biomarkers_regions_and_missing():
    pdv, cal = _chart(2.0)
    cal[0, :7, :] = 6.0  # upper right quadrant (FDI 17..11)
    present = np.ones((1, 28), bool)
    present[0, 21:28] = False  # lower right quadrant missing
    pdv[0, 21:28] = np.nan
    cal[0, 21:28] = np.nan
    b = periodontal_biomarkers(pdv, cal, present)
    assert b.loc[0, "missing_teeth"] == 7
    # upper molars: 17,16 (6 mm) and 26,27 (2 mm)
    assert b.loc[0, "cal_upper_molar"] == pytest.approx(4.0)
    assert b.loc[0, "cal_lower_anterior"] == pytest.approx(2.0)
    pdv2, cal2 = _chart(np.nan)
    pdv2[:] = np.nan
    b2 = periodontal_biomarkers(pdv2, cal2, np.zeros((1, 28), bool))
    assert b2.iloc[0, :8].isna().all() and b2.loc[0, "missing_teeth"] == 28
    with pytest.raises(ValueError):
        periodontal_biomarkers(np.zeros((1, 28, 5)), np.zeros((1, 28, 5)))


def test_cdc_aap_levels():
    pdv, cal = _chart(1.0)
    assert cdc_aap_level(pdv, cal)[0] == 0
    pdv, cal = _chart(1.0)
    cal[0, 0, 0] = cal[0, 1, 0] = 6
    pdv[0, 0, 0] = 5
    assert cdc_aap_level(pdv, cal)[0] == 3
    pdv, cal = _chart(1.0)
    cal[0, 0, 0] = cal[0, 0, 2] = 6  # same tooth only -> not severe/moderate
    assert cdc_aap_level(pdv, cal)[0] == 0
    pdv, cal = _chart(1.0)
    cal[0, 0, 1] = cal[0, 1, 1] = 6  # mid-facial sites do not count
    assert cdc_aap_level(pdv, cal)[0] == 0


def test_cli_demo(capsys):
    assert main(["demo", "--n", "300", "--events", "4", "--effect", "3"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kendall_tau"] > 0.5 and "not a medical device" in out["notice"]
    assert main(["demo", "--n", "5"]) == 2


def test_cli_fit_roundtrip(tmp_path, capsys):
    x, c, p, _ = simulate(100, 200, np.array([1, 0, 2]), effect=3, rng=np.random.default_rng(4))
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    df.insert(0, "id", range(len(df)))
    df["group"] = np.where(c, "control", "patient")
    f = tmp_path / "d.csv"
    df.to_csv(f, index=False)
    st = tmp_path / "st.csv"
    assert main(["fit", str(f), "--stages", str(st)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sequence"] == ["b", "a", "c"] and out["n_controls"] == 100
    s = pd.read_csv(st)
    assert list(s.columns) == ["id", "stage", "expected_stage"] and len(s) == 300


def test_cli_fit_errors(tmp_path, capsys):
    assert main(["fit", str(tmp_path / "none.csv")]) == 2
    f = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "group": ["control", "patient"]}).to_csv(f, index=False)
    assert main(["fit", str(f)]) == 2
    assert main(["fit", str(f), "--group", "nope"]) == 2
    assert main(["fit", str(f), "--biomarkers", "a,zz"]) == 2
    assert main(["fit", str(f), "--biomarkers", "a", "--decreasing", "q"]) == 2
    assert main(["fit", str(f), "--biomarkers", "a"]) == 2  # one biomarker / too few people
    err = capsys.readouterr().err
    assert "error" in err and "Traceback" not in err


def test_cli_nhanes_missing_files(tmp_path, capsys):
    assert main(["nhanes", "--raw", str(tmp_path)]) == 2
    assert "download_nhanes" in capsys.readouterr().err
    assert main(["nhanes", "--raw", str(tmp_path), "--cycles", "FF"]) == 2


def test_fixed_normal_keeps_control_estimates():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 500), rng.normal(0, 1, 400), rng.normal(2, 1, 100)])
    c = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    m = fit_event_mixture(x, c, ~c, fix_normal=True)
    assert m.mu0 == pytest.approx(x[:500].mean()) and m.sd0 == pytest.approx(x[:500].std())
    assert m.mu1 > x[500:].mean() + 0.2  # abnormal component sits above the diluted patient mean
    e = EBM(["a", "b"], fix_normal=False)
    assert e.fix_normal is False


def test_review_fixes_units_invariance_and_validation(tmp_path, capsys):
    rng = np.random.default_rng(0)
    x, c, p, _ = simulate(300, 600, np.array([2, 0, 3, 1]), 2.0, 0, rng)
    s1 = EBM(list("abcd")).fit(x, c, p).sequence
    x2 = x.copy()
    x2[:, 0] *= 1e-4
    assert (EBM(list("abcd")).fit(x2, c, p).sequence == s1).all()
    with pytest.raises(ValueError, match="'a'"):
        EBM(list("abcd")).fit(np.c_[np.full(900, 1.0), x[:, 1:]], c, p)
    with pytest.raises(ValueError):
        fit_event_mixture(np.r_[x[:-1, 0], np.inf], c, p)
    with pytest.raises(ValueError):
        fit_event_mixture(x[:, 0], c, p, min_sd=0)
    with pytest.raises(ValueError):
        kendall_tau([0, 1, 2], [0, 1, 5])
    with pytest.raises(ValueError):
        kendall_tau([0], [0])
    with pytest.raises(ValueError):
        EBM(["a", "b"], directions=[1, 0])
    with pytest.raises(ValueError):
        cdc_aap_level(np.zeros((2, 28)), np.zeros((2, 28)))
    f = tmp_path / "e.csv"
    f.write_text("")
    assert main(["fit", str(f)]) == 2
    df = pd.DataFrame(x[:, :3], columns=["a", "b", "c"])
    df["group"] = np.where(c, "control", "patient")
    g = tmp_path / "i.csv"
    df.to_csv(g)  # with pandas index column
    assert main(["fit", str(g), "--stages", str(tmp_path / "no" / "x.csv")]) == 2
    assert main(["fit", str(g), "--decreasing", " "]) == 0
    out = capsys.readouterr().out
    assert "Unnamed" not in out
