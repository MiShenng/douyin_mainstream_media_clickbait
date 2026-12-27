# Source Inventory

| Stage | Public files | What they document |
| --- | --- | --- |
| Public posts | [Collection notes](../data/raw/README.md) and [collection source](../scripts/crawler/) | Public Douyin profiles, month assignment, and filtering |
| Coding | [Coding source](../scripts/coding/) and [rules](../scripts/coding/rules.json) | Feature preparation, training, classification, and review |
| Analytic sample | [Video-level CSV](../data/processed/douyin_central_media_186284.csv) | 186,284 distinct posts from seven accounts, 2019-01 through 2026-11 |
| Validation | [Intensity pairs](../data/processed/validation_emotion.csv) and [gap pairs](../data/processed/validation_gap.csv) | Reference and prediction columns preserved from the two blind evaluations |
| Statistical analysis | [R entry point](../scripts/analysis/run_analysis.R) and [result tables](../results/tables/) | Descriptive statistics, validation metrics, trends, NB2 regressions, and contrasts |
| Illustration | [English plots](../scripts/analysis/plot_figures_en.R), [Chinese plots](../scripts/analysis/plot_figures_cn.R), and [figure files](../results/figures/) | Two main figures and two outlet-level panels per language |
| Papers | [Chinese and English editions](manuscript/README.md) | PDFs, editable LaTeX sources, bibliographies, and figure assets |

## Validation provenance

The intensity pairs are the `test2026` rows of the original double-coding prediction check. The two source fields, `ref_emotion` and `emotion`, are published as `reference` and `prediction`. The information-gap pairs come from the blind mixed-method audit. They preserve `A缺口` as the reference and `混合` as the prediction. These two-column extracts make the validation table reproducible without copying working annotation batches.

## Release boundary

The public release contains the analysis snapshot and the source needed to examine its construction. It excludes unpublished working databases, browser state, private configuration, student identifiers, checkpoints, and temporary build products. The [replication guide](../scripts/README.md) distinguishes the verified statistical steps from upstream collection and training.
