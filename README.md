# perioebm

[![tests](https://github.com/Decadentry/perioebm/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/perioebm/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25073786.svg)](https://doi.org/10.5281/zenodo.25073786)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Event-based modelling of periodontal disease progression from cross-sectional full-mouth charts.**
An open, tested Python implementation of the Gaussian-mixture event-based model (EBM), applied to periodontal
data (a PubMed search on 8 Dec 2026 for `"event-based model" AND (periodontitis OR periodontal OR dental OR oral)`
found no periodontal application): which tooth regions and measures become abnormal first, and at
which stage each person sits. The analysis mirrors the multi-study design of Wijeratne et al. (Front Big Data
2021) with the three NHANES cycles 2009-2010, 2011-2012 and 2013-2014.

> Research and education use only. Not a medical device and not for individual diagnosis or treatment decisions.

## Quickstart

```bash
pip install -e ".[dev,experiments]"
python -m pytest -q
perioebm demo                       # simulate data with a known sequence and recover it
python scripts/download_nhanes.py   # NHANES 2009-2014 (public domain), ~100 MB into data/raw/
perioebm nhanes                     # primary model on NHANES
python experiments/run_nhanes.py    # every number below (about 3 minutes on 2 cores)
```

Your own data: a CSV with one row per person, numeric biomarker columns and a `group` column
(`control`, `patient`, anything else = staged only):

```bash
perioebm fit my_data.csv --stages stages.csv            # biomarkers = all columns except group/id
perioebm fit my_data.csv --biomarkers a,b,c --decreasing c
```

```python
from perioebm import EBM, periodontal_biomarkers, cdc_aap_level
X = periodontal_biomarkers(pd_mm, cal_mm)          # (n, 28, 6) charts -> 9 biomarkers
lvl = cdc_aap_level(pd_mm, cal_mm)                  # CDC/AAP 0-3
m = EBM(list(X.columns[:8])).fit(X.iloc[:, :8].to_numpy(), lvl == 0, lvl >= 2)
m.ordered_names(), m.stage(X.iloc[:, :8].to_numpy())
```

## What it does

- **Model.** Each biomarker has a normal and an abnormal Gaussian component. By default the normal component is
  estimated on controls and the abnormal component is refined by EM on controls + patients (`fix_normal=True`).
  A sequence of N events defines stages 0..N; the maximum-likelihood sequence is found by greedy ascent from
  random starts (checked against brute force in the tests); MCMC over pairwise swaps and bootstrap re-fits give
  uncertainty; every person gets a stage posterior. Missing values carry no information.
- **Periodontal biomarkers** (`periodontal_biomarkers`): mean interdental CAL in six regions (upper/lower molars,
  premolars, anterior teeth; third molars excluded), mean interdental PD at molars and at other teeth, and the
  number of missing teeth. `cdc_aap_level` implements the CDC/AAP case definition (Eke et al. 2012).
- **Validation tools**: positional variance, Kendall tau between sequences, out-of-fold staging, and
  `simulate()` for recovery studies (including correlated noise that breaks the EBM's independence assumption).

## Results on NHANES 2009-2014

Adults aged >= 30 with a periodontal exam and interdental CAL on at least two teeth: **n = 10,621**
(`results/cohort.json`). Controls = CDC/AAP no periodontitis (5,179); patients = CDC/AAP moderate or severe (4,955);
487 mild cases are staged but not used for fitting. Primary model: 8 events (6 regional CAL + 2 PD).

**Most likely sequence** (`results/main.json`): PD molar -> CAL upper molar -> CAL lower molar -> CAL lower
premolar -> CAL lower anterior -> PD non-molar -> CAL upper premolar -> CAL upper anterior.

![positional variance](docs/figures/positional_variance.png)

How certain is it?

| Check | Result | File |
|---|---|---|
| MCMC (mixtures fixed) | 0 of 30,000 swap proposals accepted: the chain never left the ML sequence, so it carries no useful uncertainty here | main.json |
| Bootstrap (100 re-fits incl. mixtures) | 49% identical; mean Kendall tau 0.81 (min 0.57); upper premolar second to last in 99%, upper anterior last in 100% | bootstrap.json |
| 10-fold CV | fold sequences vs full: mean tau 0.79 (min 0.64); out-of-fold vs in-sample stage: Spearman 0.97, 86% exact | cv.json |
| Per cycle ("multi-study") | tau to pooled: 2009-10 0.36, 2011-12 0.93, 2013-14 0.93; pairwise 0.29, 0.29, 0.86 | cycles.json |
| Fit 2009-12, stage 2013-14 | vs own 2013-14 fit: Spearman 0.89, 67% exact, 84% within one stage | cycles.json |
| CAL regions only (6 events) | upper molar -> lower molar -> lower premolar -> lower anterior -> upper premolar -> upper anterior; same order as the CAL events of the primary model (tau 1.0) | sensitivity.json |

With the mixtures held fixed and n = 10,134 fitted people, the likelihood is so peaked that MCMC never moves; the
bootstrap, which re-fits the mixtures, is the measure of uncertainty we report (figure above).

The **CAL part of the sequence is robust** (molars first, then lower premolars and lower anterior teeth, upper
premolars and upper anterior teeth last). The **position of the PD events is not**: PD molar is first and PD
non-molar sixth in the pooled, 2011-12, 2013-14 and severe-only fits; both PD events come first in the
non-smokers-without-diabetes and missing-teeth fits, and both come last in the 2009-10 fit, the 2009-12 training
fit and the fit with controls under 50 (`cycles.json`, `sensitivity.json`). PD also changes across cycles in a way
CAL does not (`cohort.json`): mean site PD 1.64, 1.48 and 1.37 mm in 2009-10, 2011-12 and 2013-14 (CAL 1.55, 1.79,
1.67 mm), and CDC/AAP mild cases 352, 99 and 36. We therefore read the PD position as unresolved, not as a finding.

**Stage associations** (`main.json`). Consistency check (not independent validation, because CDC/AAP is computed
from the same CAL/PD and defined the groups): Spearman with the CDC/AAP level 0.78; mean expected stage 0.87 (none),
1.71 (mild, not used for fitting), 5.20 (moderate), 7.52 (severe). Measures not used in the fit: Spearman with age
0.23 and with the number of missing teeth 0.37. In an OLS model of the expected stage (0-8), each decade of
age adds 0.60 (95% bootstrap CI 0.57-0.64), current smoking 1.95 (1.80-2.12), diabetes 0.76 (0.58-0.93) and male
sex 1.08 (0.96-1.18). In this cross-sectional sample, current smokers aged 30-39 have the mean expected stage of
never/former smokers aged 50-59 (3.07 vs 3.06); this is an association, not an estimate of earlier onset. The
expected stage piles up at 0 and 8 (5,289 and 2,308 people at those ML stages), so the OLS coefficients are a
coarse summary.

![stage by age](docs/figures/stage_by_age_smoking.png)

**Simulation** (`results/simulation.json`, 8 events, 20 replicates per cell): with a 2 SD effect, mean Kendall tau
to the true sequence rises from 0.52 (100 patients; 17 of 20 fits succeeded) to 0.93 (3,000 patients; 20 of 20) and the exact sequence is recovered in
70% of replicates at 3,000 patients; with a 1 SD effect, tau is only 0.41-0.58 even at 3,000 patients. The default
fixed-normal mixture beat free EM in 13 of 16 cells (2 SD, 3,000 patients, independent noise: 0.93 vs 0.64), which
is why it is the default. At 100 patients some fits fail (a late event leaves the patients' mean below the
controls'), and correlated noise did not consistently harm sequence recovery but lowered staging accuracy.

## Departures from the reference EBM

- Normal component fixed at the control mean/SD; EM refines only the abnormal component and weight
  (`fix_normal=True`; free EM of both components is available and was worse in simulation). Young et al. (2014)
  fit both components with constraints.
- Standard deviations are floored at 5% of the pooled SD of controls + patients (unit-invariant).
- Greedy search uses 20 random starts for the main and per-cycle fits, 5 for bootstrap and CV re-fits.
- Bootstrap and CV keep the CDC/AAP group labels fixed and resample persons (not the NHANES design).
- Cross-cycle stage agreement compares stages from two models whose sequences differ, so stage k does not always
  mean the same events.
- CDC/AAP mild: the CAL >= 3 mm criterion is applied on two different teeth (Eke et al. say "2 interproximal
  sites"); this is slightly stricter.

## Comparison with the source paper

Wijeratne et al. fitted a Gaussian-mixture EBM separately in three Huntington's disease studies (N = 532) and
found a broadly consistent order across studies. We use the same model family and the same idea of comparing
independent cohorts, on a different disease, with population survey data and larger samples. We reproduce no
number from the paper (different disease and data). Our cross-cycle agreement is lower than one might hope:
the CAL order holds, but the PD events move, which shows why the multi-study check matters.

## Limitations

- Cross-sectional data: the sequence is a population ordering inferred from different people, not observed
  within-person change; the TEBM (Wijeratne et al. 2023) needs longitudinal data that NHANES lacks.
- Controls and patients come from the CDC/AAP definition, which itself uses CAL and PD: the model orders
  measurements that partly define the groups. Of the 487 mild cases (not used in fitting), 403 sit at stage 0 or 1.
- Regional means of integer-mm measurements are coarse; tooth loss removes the most affected teeth (the
  missing-teeth sensitivity analysis is in `sensitivity.json`).
- Conditional independence of regions given stage is unrealistic (neighbouring regions correlate).
- Unweighted analysis (no NHANES survey weights): the sequence describes the examined sample, not prevalence.
- Bootstrap and regression CIs resample persons, not the NHANES design (strata/PSUs).
- A region with no measurable teeth is treated as uninformative, although tooth loss is concentrated in severe
  cases (mean missing teeth 7.7 in severe vs 3.2 in no periodontitis, `cohort.json`).
- NHANES top-codes age at 80; the oldest band is 70-80+.

## Intended use

Research and teaching on disease progression modelling and periodontal epidemiology. Not for clinical use.

## Data

NHANES 2009-2014 (CDC/NCHS), public domain, downloaded by `scripts/download_nhanes.py` and never redistributed.
Please cite NCHS and follow the NCHS data-use restrictions.

## How to cite

Technical note (PDF, CC BY 4.0): [10.5281/zenodo.25073831](https://doi.org/10.5281/zenodo.25073831).

See `CITATION.cff`. Software DOI: [10.5281/zenodo.25073786](https://doi.org/10.5281/zenodo.25073786) (v1.0.0; all versions: [10.5281/zenodo.25073785](https://doi.org/10.5281/zenodo.25073785)). Please also cite the source paper:

Wijeratne PA, Johnson EB, Gregory S, Georgiou-Karistianis N, Paulsen JS, Scahill RI, Tabrizi SJ, Alexander DC.
A multi-study model-based evaluation of the sequence of imaging and clinical biomarker changes in Huntington's
disease. *Front Big Data* 2021;4:662200. https://doi.org/10.3389/fdata.2021.662200

## Acknowledgements

The method follows Fonteijn et al. (NeuroImage 2012), Young et al. (Brain 2014) and Wijeratne et al. (2021, 2023).
This is an independent implementation (no code from the authors' packages) and is not affiliated with or
endorsed by them. Code: MIT, (c) 2026 Hossein Boustani Hezarani / Decadentry.
