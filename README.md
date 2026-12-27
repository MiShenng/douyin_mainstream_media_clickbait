# Clickbait Strategies and Audience Engagement in Short-Video News

This repository contains the video-level data, statistical analysis, figures, and Chinese and English manuscripts for a longitudinal study of seven Chinese news outlets on Douyin.

> **中国主流媒体短视频新闻的标题党策略及其传播表现——基于抖音平台的纵向分析**
>
> *Clickbait Strategies and Audience Engagement in Short-Video News: A Longitudinal Analysis of Chinese Mainstream Media on Douyin*
>
> Zihao Li · School of Journalism and Communication, Lanzhou University

[English manuscript (APA 7)](docs/manuscript/en/clickbait_douyin_apa_en.pdf) · [中文论文（兰州大学课程论文版）](docs/manuscript/cn/clickbait_douyin_cn.pdf) · [LaTeX sources](docs/manuscript/) · [Data dictionary](data/processed/README.md) · [Replication guide](scripts/README.md)

## Study Overview

On Douyin, viewers can watch a news video without first clicking a headline. What role does the accompanying text play in a feed where the video is already visible?

We treat each video's caption as its headline. **Emotional intensity** measures how strongly the caption expresses emotion, on a scale from 0 to 1. An **information gap** occurs when a caption directs attention to a specific fact but leaves the question about that fact unanswered. Appendix A of each manuscript gives examples linked to the original posts.

The study addresses three questions.

1. How did emotional intensity and the prevalence of information gaps change from January 2019 through November 2026?
2. How did each feature relate to the cumulative number of likes a video received?
3. Did the association between information gaps and likes vary with emotional intensity?

## Main Results

**Headline strategies changed at different rates.** Average emotional intensity fell by an estimated 0.024 points per year. The share of captions with an information gap showed no statistically significant trend (*p* = .307). The share combining both strategies fell from 5.93% in 2019 to 3.29% in 2026 when comparing January through November of each year.

![Monthly mean emotional intensity and information gap share across seven outlets, 2019–2026](results/figures/figure1_trends_en.png)

*Figure 1.* Each point gives the seven outlets equal weight for one month. The red lines show linear fits. [Monthly data](results/tables/rq1_monthly_trends.csv) · [Trend tests](results/tables/rq1_mann_kendall_tests.csv)

**The relationship between information gaps and likes depended on emotional intensity.** In the main-effects model, an increase of 1/3 on the intensity scale was associated with 40.3% more expected likes. The estimated main effect of an information gap was close to zero (*p* = .994). The interaction model gives the following comparisons between captions with and without a gap at the same intensity.

| Emotional intensity | Ratio of expected likes | Difference | *p* |
| --- | ---: | ---: | ---: |
| 1/3 | 1.067 | +6.7% | .217 |
| 2/3 | 1.346 | +34.6% | .003 |

![Predicted cumulative likes by emotional intensity for captions with and without an information gap](results/figures/figure2_interaction_en.png)

*Figure 2.* Predictions average over the observed distribution of controls. Shading shows 95% confidence intervals. [Predicted values](results/tables/figure2_predicted_likes_curve.csv) · [Regression estimates](results/tables/table3_negative_binomial_regression.csv)

## Main Contributions

- Separating emotional expression from the withholding of information reveals two distinct trends that a single clickbait score could obscure.
- Comparing captions at the same emotional intensity helps explain why the average association between information gaps and likes is weak.
- The findings raise an editorial question. Does a caption give viewers enough information to evaluate the emotional judgment it conveys?

## Data

The [analytic dataset](data/processed/douyin_central_media_186284.csv) covers **186,284 videos** from *People's Daily*, Xinhua News Agency, CCTV News, *Guangming Daily*, *Economic Daily*, *China Youth Daily*, and China News Service. Each outlet is represented in all 95 months. The regressions use the 183,589 videos with a recorded like count.

| Material | Coverage | Purpose |
| --- | ---: | --- |
| [Video-level table](data/processed/douyin_central_media_186284.csv) | 186,284 videos | Descriptives, trends, regressions, and figures |
| [Emotional intensity validation](data/processed/validation_emotion.csv) | 616 pairs | Agreement, error, and correlation in Table 2 |
| [Information gap validation](data/processed/validation_gap.csv) | 3,360 pairs | Precision, recall, and F1 in Table 2 |

The validation files contain reference and prediction pairs from the coding workflow. Their rows do not add observations to the video sample. See the [data dictionary](data/processed/README.md) for the month estimates, missing like counts, and coding flags.

## Reproduce the Results

Run the following commands from the repository root in a UTF-8 environment with R, data.table, Matrix, ggplot2, scales, and gtable installed.

```sh
Rscript scripts/analysis/run_analysis.R
Rscript scripts/analysis/plot_figures_en.R
Rscript scripts/analysis/plot_figures_cn.R
```

These commands rebuild [nine result tables and series](results/tables/) and [four figures in each language](results/figures/). The plotting scripts also refresh the PDFs used by LaTeX. The statistical analysis runs offline from the three public CSV files. See the [replication guide](scripts/README.md) for software versions, model specifications, and the scope of the upstream code. The [manuscript guide](docs/manuscript/README.md) gives the XeLaTeX and Biber commands.

## Repository Structure

```text
.
├── data/
│   ├── raw/              # Collection and access notes
│   └── processed/        # Video records, validation pairs, and dictionary
├── docs/
│   ├── manuscript/       # Chinese LZU and English APA manuscripts
│   └── source_inventory.md
├── scripts/
│   ├── crawler/          # Collection and cleaning source
│   ├── coding/           # Annotation, feature extraction, and model code
│   └── analysis/         # Statistical replication and plotting
└── results/
    ├── tables/           # CSV estimates, monthly series, and predictions
    └── figures/          # English and Chinese PDFs and PNGs
```

## Data Access and Ethics

The public table retains the news outlets' published captions, Douyin video IDs, and direct links so readers can check the sample. Like counts reflect the collection snapshot and may differ from current displays. These observational associations do not establish that changing the wording of a caption causes a change in likes.

The release excludes raw videos, comment threads, viewer records, browser sessions, credentials, and model weights. Please use the material for scholarly verification and respect the original publishers' rights and applicable platform terms. See [collection notes](data/raw/README.md) and the [source inventory](docs/source_inventory.md).

## AI Use Disclosure

Large language models supplied coding labels. Codex reviewed selected captions without question marks for possible information gaps. The reported validation statistics measure agreement with the project's reference labels. Codex also assisted with code, repository preparation, English translation, and typesetting.
