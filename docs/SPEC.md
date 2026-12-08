# perioebm - specification (S1, 8 Dec 2026)

## Problem
Periodontitis is staged clinically (CDC/AAP case definitions, 2018 EFP/AAP stages), but there is no data-driven
description of the order in which tooth regions and measures become abnormal across a population. Event-based
models (EBMs) estimate such an order from cross-sectional data and stage every person along it. They are well
established in neurodegeneration but, as far as a PubMed search on 8 Dec 2026 showed, have not been applied to
periodontal charts.

## Source papers
- Wijeratne PA, Johnson EB, Gregory S, Georgiou-Karistianis N, Paulsen JS, Scahill RI, Tabrizi SJ, Alexander DC.
  A multi-study model-based evaluation of the sequence of imaging and clinical biomarker changes in Huntington's
  disease. Front Big Data 2021;4:662200. doi:10.3389/fdata.2021.662200 (PMID 34423286, PMC8374237, CC BY).
  Gaussian-mixture EBM fitted separately in three observational studies; consistency of the sequence across
  studies; stage related to clinical stage, age and genetic burden.
- Context only: Wijeratne PA et al. The temporal event-based model. Imaging Neurosci 2023;1:1-19.
  doi:10.1162/imag_a_00010 (longitudinal extension; not implemented because NHANES is cross-sectional).
- Method: Fonteijn HM et al. NeuroImage 2012 (EBM); Young AL et al. Brain 2014 (Gaussian-mixture EBM, MCMC).

## Method in our words
Each biomarker has a "normal" and an "abnormal" Gaussian component (initialised on controls and patients, refined
by EM on both). A sequence S of N events defines N+1 stages; the likelihood of a person at stage k multiplies the
abnormal densities of the first k events and the normal densities of the rest; stages get a uniform prior. The
maximum-likelihood S is found by greedy ascent from random starts; MCMC over pairwise swaps (fixed mixtures)
and bootstrap re-fits (mixtures and sequence re-estimated) give uncertainty. Missing values carry no information.

## What we add (edges)
Open, tested Python package with CLI; the first periodontal application (regional interdental CAL and PD by tooth
region, NHANES 2009-2014); the paper's multi-study design mirrored by the three NHANES cycles (per-cycle fits,
pairwise Kendall tau, cross-cycle staging); 10-fold out-of-fold staging; stage associations with age, smoking and
diabetes; sensitivity analyses (tooth loss as an event, severe-only patients, healthy subgroup, younger controls,
CAL-only); a simulation study of sequence recovery, including deliberate violation of conditional independence.

## Data and licence
NHANES 2009-2014 (CDC/NCHS, public domain; downloaded by scripts/download_nhanes.py, never redistributed).
Adults >= 30 years with a full-mouth periodontal exam and interdental CAL on >= 2 teeth. Controls = CDC/AAP no
periodontitis; patients = CDC/AAP moderate or severe; mild cases are staged but not used to fit.
Code MIT, independent implementation (no code from the authors' packages).

## Metrics
Sequence: positional variance (MCMC, bootstrap), Kendall tau between cycles / folds / sensitivity fits.
Stage: Spearman with age and with CDC/AAP level (including mild, not used for fitting), out-of-fold agreement,
regression of expected stage on age, sex, smoking and diabetes (bootstrap CI). Simulation: Kendall tau to the
true sequence, share of patients staged within one stage of the truth.

## Acceptance criteria
Tests pass on Python 3.10-3.12; ruff clean; greedy search equals brute force on a 5-event problem; the simulation
recovers a strong-signal sequence exactly; every number in README/technical note comes from results/*.json.

## Repository
Name `perioebm`. Description: "Event-based modelling of periodontal disease progression from cross-sectional
charts (open Python, NHANES 2009-2014)". Topics: dental-ai, oral-health, periodontitis, disease-progression,
event-based-model, nhanes, python, reproducible-research.
