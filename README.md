# Replication and Frequency-Split Extension of *Missing Financial Data*

**Kirill Sirik** · Princeton University · ECO480 Final Project · May 2026

[**📄 Full report (PDF)**](report/ECO480_Final_Report_KS.pdf) · Replicated paper: Bryzgalova, Lerner, Lettau & Pelger (2024), [*Missing Financial Data*](https://doi.org/10.1093/rfs/hhae036), *Review of Financial Studies*

This project replicates the core empirical findings of Bryzgalova et al. (2024) and extends their imputation methodology with a **frequency-split hyperparameter design**. The original paper proposes a regularized factor model that combines cross-sectional and time-series information to impute missing firm characteristics, substantially outperforming conventional approaches. Using the authors' public replication repository and clean WRDS/CRSP returns on a truncated 2016–2020 panel (60 months, 22,351 permnos, 45 characteristics), I replicate the qualitative model ranking and approximate magnitudes of all core results. The extension allows separate latent dimension *K* and regularization *γ* for monthly versus slower (quarterly) characteristics, motivated by differences in signal dimensionality, persistence, and missingness structure.

## Key results

**Replication**

- Under logit masking, global BF-XS achieves aggregate RMSE **0.19 vs. 0.31** for median imputation — a **40% error reduction** — and the full method ranking exactly matches the paper (global BF-XS > local B-XS > B-XS > XS > B > previous value > median).
- Replicated values fall within **0.01–0.02** of the paper's published numbers despite the truncated public panel (aggregate 0.19 vs. 0.18; quarterly 0.15 vs. 0.16; monthly 0.25 vs. 0.23).
- R² reaches **0.77** for quarterly characteristics under logit masking; missing-in-middle RMSE is 0.11 vs. 0.31 for median imputation (**65% reduction**).
- The deliberately contaminated public returns were replaced with clean WRDS/CRSP monthly returns, matching **99.98%** of cells (247,743 of 247,783).

**Frequency-split extension**

- Monthly characteristics get (K=30, γ=0.005/L); quarterly characteristics get (K=10, γ=0.05/L), chosen from economic priors with no grid search. Setting both groups to the baseline (20, 0.01/L) reproduces the baseline exactly, confirming implementation correctness.
- Out-of-sample **monthly RMSE improves 0.248 → 0.241 (−2.8%)** in aggregate for global BF-XS, with interior volatility quintiles improving **10.7–13.8%** (Q2: 0.214 → 0.191; Q3: 0.160 → 0.138).
- Missing-at-end monthly RMSE improves **0.167 → 0.154 (−7.8%)** for local B-XS.
- Downstream out-of-sample **IPCA Sharpe ratios improve substantially** — e.g. ≈0.04 (baseline imputed) vs. ≈0.25 (freq-split imputed) at K=4 factors, with gains at six of seven factor counts — while quarterly characteristics are left essentially unchanged (0.151 vs. 0.153).

<p align="center">
  <img src="docs/figures/project_figure14_freqsplit_out_of_sample.png" width="55%" alt="Out-of-sample IPCA Sharpe ratios: fully observed vs. baseline imputed vs. frequency-split imputed">
</p>
<p align="center"><em>Out-of-sample IPCA Sharpe ratios by number of factors K: portfolios built on frequency-split imputations (green) recover much more of the fully-observed benchmark (orange) than the baseline imputation (blue).</em></p>

<p align="center">
  <img src="docs/figures/metrics_by_char_vol_sort-project_freqsplit_figure11_out_of_sample_logit.png" width="90%" alt="Out-of-sample RMSE by characteristic, baseline vs. frequency-split">
</p>
<p align="center"><em>Out-of-sample RMSE per characteristic (sorted by volatility), baseline vs. frequency-split, under logit masking.</em></p>

## My code vs. the authors' code

Most of `src/` is the authors' public replication package, reused with attribution. The two files marked **mine** implement everything new in this project:

| File | Author | Description |
|------|--------|-------------|
| `src/run_data_imputations_freqsplit.py` | **Me** | Frequency-split imputation: runs the factor regression separately with (K=30, γ=0.005/L) for the 16 monthly characteristics and (K=10, γ=0.05/L) for the 29 quarterly ones, then splices the blocks into one panel |
| `src/project_core_findings_runner.py` | **Me** | CLI evaluation driver (`--baseline` / `--augmentation`) that regenerates every table and figure in the report |
| All other files | Authors | From the public replication package of Bryzgalova et al. (2024) |

## Repository structure

```
├── README.md
├── requirements.txt
├── report/
│   └── ECO480_Final_Report_KS.pdf              # Final report (10 pages)
│
├── src/
│   ├── run_data_imputations_freqsplit.py       # MINE — frequency-split imputation
│   ├── project_core_findings_runner.py         # MINE — evaluation: all tables + figures
│   │
│   ├── run_data_imputations.py                 # Authors — baseline imputation runner
│   ├── imputation_model_simplified.py          # Authors — core PCA + ridge + TS model
│   ├── imputation_metrics.py                   # Authors — RMSE/R² computation
│   ├── imputation_utils.py                     # Authors — load/save imputations
│   ├── missing_data_utils.py                   # Authors — shared utilities
│   ├── data_loading.py                         # Authors — data loading
│   ├── generate_masked_data.py                 # Authors — masking scheme generation
│   ├── logit_models_and_masking.py             # Authors — logit missingness model
│   ├── pull_wrds_monthly_returns.py            # WRDS return retrieval
│   ├── replace_returns_in_npz_preserve_mask.py # Return replacement script
│   │
│   ├── models/                                 # Authors — IPCA model (Figures 2 & 4)
│   ├── plots_and_tables/                       # Authors — plotting utilities
│   ├── run_section_5_plots.ipynb               # Authors — baseline figure generation
│   └── run_section_6_plots.ipynb               # Authors — IPCA figure generation
│
├── outputs/                                    # All generated tables and figures
│   ├── section5/                               # Baseline replication outputs
│   ├── section6/                               # Baseline IPCA outputs
│   └── project_core/                           # Frequency-split extension outputs
│
└── docs/figures/                               # PNG versions of key figures (for this README)
```

## Report table/figure → output file mapping

| Report element | Output file |
|---|---|
| Table 1 (Aggregate RMSE) | `outputs/section5/AggregateImputationErrorsFullDataset.tex` |
| Table 2 (Replication check) | Derived in the report from Table 1 values |
| Table 3 (Quintile RMSE) | `outputs/section5/ImputationErrorsByCharQuintileFullDS.tex` |
| Table 4 (Missing in middle) | `outputs/section5/ImputationErrorsByMissingTypeMiddle.tex` |
| Table 5 (Extension aggregate) | `outputs/project_core/project_table3_freqsplit.tex` |
| Table 6 (Extension quintiles) | `outputs/project_core/project_table4_freqsplit.tex` |
| Table 7 (Extension missing-end) | `outputs/project_core/project_table5_end_freqsplit.tex` |
| Figure 1 (Char-level RMSE) | `outputs/section5/metrics_by_char_vol_sort-table_1_out_of_sample_logit.pdf` |
| Figure 2 (Baseline IPCA Sharpe) | `outputs/section6/ipca_sharpes_{in_sample,outof_sample}.pdf` |
| Figure 3 (Freq-split char RMSE) | `outputs/section5/metrics_by_char_vol_sort-project_freqsplit_figure11_out_of_sample_logit.pdf` |
| Figure 4 (Freq-split IPCA Sharpe) | `outputs/project_core/project_figure14_freqsplit_{in_sample,out_of_sample}.pdf` |

## How to run

### Prerequisites

- Python 3.8+ and `pip install -r requirements.txt`
- The authors' public replication data (`raw_rank_trunk_chars.npz`) placed in `../data/`
- WRDS access for clean CRSP monthly returns

### Pipeline

```bash
cd src

# 1. Pull clean returns from WRDS and replace contaminated ones
python pull_wrds_monthly_returns.py
python replace_returns_in_npz_preserve_mask.py

# 2. Generate masked evaluation data
python generate_masked_data.py

# 3. Run baseline imputations (~1 hour)
python run_data_imputations.py

# 4. Run frequency-split imputations (~1 hour)
python run_data_imputations_freqsplit.py

# 5. Generate all tables and figures
python project_core_findings_runner.py --baseline --augmentation
```

## Key design decision

The frequency split does **not** estimate two separate factor models. The 45×45 covariance matrix and loadings are estimated jointly; only *K* and *γ* differ at the factor-regression step, and each stock's regression still uses all of its observed characteristics (monthly and quarterly). Setting both groups to (20, 0.01/L) reproduces the baseline exactly — a built-in correctness check.

## Data availability

**The data are proprietary and are not included in this repository.** The characteristics panel (`raw_rank_trunk_chars.npz`) comes from the authors' replication package for Bryzgalova et al. (2024) and is subject to its licensing terms; the clean monthly returns come from CRSP via [WRDS](https://wrds-www.wharton.upenn.edu/), which requires a subscription. Only code, generated tables/figures, and the report are published here.

## Acknowledgements

Completed as the final project for ECO480 at Princeton University. All of the work represents my own, in accordance with University regulations. Claude was used on parts of this project, as permitted by the course syllabus. Baseline model and pipeline code © the authors of Bryzgalova, Lerner, Lettau & Pelger (2024), from their public replication package; reused here for academic, non-commercial purposes with attribution.
