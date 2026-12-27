# Replication Guide

## Statistical replication

Run from the repository root. The statistical analysis uses the three CSV files in [data/processed](../data/processed/). No account, browser, model download, or network connection is needed for these steps.

| Component | Version used |
| --- | --- |
| R | 4.4.1 |
| data.table | 1.16.2 |
| Matrix | 1.7-0 |
| ggplot2 | 4.0.1 |
| scales | 1.4.0 |
| gtable | 0.3.6 |

Use a UTF-8 locale. Plotting requires an R build with Cairo graphics. The plots use Times New Roman and, for the Chinese labels, Songti SC. The manuscript trees include vector PDFs so the papers can be compiled without rerunning the plots.

```sh
Rscript scripts/analysis/run_analysis.R
Rscript scripts/analysis/plot_figures_en.R
Rscript scripts/analysis/plot_figures_cn.R
```

[run_analysis.R](analysis/run_analysis.R) reads IDs and topics as character strings and checks sample size, unique IDs, outlets, monthly coverage, coding ranges, and the regression denominator. It overwrites nine CSVs in [results/tables](../results/tables/). The [English](analysis/plot_figures_en.R) and [Chinese](analysis/plot_figures_cn.R) plotting scripts each write four PDFs and four 600-dpi PNGs in [results/figures](../results/figures/) and refresh the corresponding manuscript figures.

| Manuscript location | Output |
| --- | --- |
| Table 1 / 表 2.1 | [Sample descriptives](../results/tables/table1_sample_descriptives.csv) |
| Table 2 / 表 2.2 | [Coding validation](../results/tables/table2_coding_validation.csv) |
| Figure 1 / 图 3.1 | [Monthly means](../results/tables/rq1_monthly_trends.csv) and [trend tests](../results/tables/rq1_mann_kendall_tests.csv) |
| Table 3 / 表 3.1 | [Model estimates and contrasts](../results/tables/table3_negative_binomial_regression.csv) |
| Figure 2 / 图 3.2 | [Predictions and 95% confidence limits](../results/tables/figure2_predicted_likes_curve.csv) |
| Figures B1 and B2 | [Outlet-month observations](../results/tables/rq1_outlet_monthly.csv) |
| Tables B1 and B2 | [Emotional intensity](../results/tables/tableB1_outlet_emotion_mk.csv) and [information gaps](../results/tables/tableB2_outlet_gap_mk.csv) |

## Reading the results

**Coding checks.** Table 2 uses the separate blind validation pairs. For linearly weighted κ, the script compares the seven possible mean ratings on a 0–6 integer grid. The other two intensity measures use continuous scores. For information gaps the positive class is 1. The rounded results are κ = .644, MAE = 0.112, *r* = .824, precision = .790, recall = .826, and F1 = .808.

**Time trends.** The script first averages within each of 665 outlet-months, then averages the seven outlets equally in each month. The trend tests use all 95 months. Comparisons of individual years in the text use January through November to match the final year. Mann–Kendall tests account for ties and use a continuity correction. Sen's annual slope is in score units for intensity and percentage points for proportions. Benjamini–Hochberg corrections cover the three overall trends together and the 14 outlet-level tests together. Red lines in the panels are linear fits for visualization.

**Regression.** Both models use an NB2 distribution with a log link. The controls are outlet, publication month, topic, log of one plus caption length, and valence. The script uses a finite-sample correction for the month-clustered covariance matrix and 94 degrees of freedom for inference. In the coefficient table, `e` is three times intensity minus one and `gap` is the final binary gap measure. Model 2 adds their interaction. The two `RQ3_contrast` rows give the gap comparisons at 1/3 and 2/3. The predicted values average over observed controls and are stored in likes. The figure displays them in units of 10,000.

The TeX tables contain rounded values. After changing the inputs or model, compare the new CSVs with the manuscript tables before recompiling. The [manuscript guide](../docs/manuscript/README.md) covers both builds.

## Collection and coding source

The [crawler](crawler/) and [coding](coding/) folders document how the analytic data were assembled. They are separate from the three R commands above.

- `crawler/collect.py`, `monthly.py`, and the JavaScript files document public profile collection. `clean_central_seven.py` assigns months and filters captions.
- `coding/seven.py`, `ml_panel.py`, and `features.py` cover sampling, data preparation, and features. `seven_models.py`, `ml_encode.py`, and `ml_export.py` cover model fitting and output. `seven_validate.py` contains the original evaluation logic.
- `coding/gap_mixed.py` and the related `gap_*.py` modules document candidate selection, review, and validation of information gaps.
- [requirements.txt](coding/requirements.txt) lists Python packages used by the coding scripts. The default local BGE model directory is `scripts/coding/models/bge/`. No model checkpoint is distributed.

The upstream workflow also depends on historical databases, local configuration, annotated batches, and model files that are outside this release. Its Python and JavaScript sources were syntax-checked. The verified reproduction starts from the processed CSV files and covers the statistics, figures, and manuscripts.
