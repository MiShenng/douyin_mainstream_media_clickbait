# Clickbait Strategies and Audience Engagement in Short-Video News

This repository contains the data, code, and manuscripts for a course paper I completed at Lanzhou University.

> **中国主流媒体短视频新闻的标题党策略及其传播表现——基于抖音平台的纵向分析**
>
> *Clickbait Strategies and Audience Engagement in Short-Video News: A Longitudinal Analysis of Chinese Mainstream Media on Douyin*
>
> Zihao Li · School of Journalism and Communication, Lanzhou University

[English manuscript (APA 7)](docs/manuscript/en/clickbait_douyin_apa_en.pdf) · [中文论文（兰州大学课程论文版）](docs/manuscript/cn/clickbait_douyin_cn.pdf) · [LaTeX sources](docs/manuscript/)

## Study Overview

I originally planned to replicate the WeChat study by Zhou et al. (2026). When WeChat blocked my crawler, I turned to Douyin. On Douyin, viewers can watch a news video without clicking a headline. What role does the caption play when the video is already on screen?

> Zhou, J., Wang, J., & Wu, Y. (2026). The evolution of mainstream media clickbait on WeChat (2015–2024): A longitudinal analysis of issue distribution, intermedia homogenization, and engagement efficacy. *Digital Journalism, 14*(9), 1617–1640. [https://doi.org/10.1080/21670811.2026.2725694](https://doi.org/10.1080/21670811.2026.2725694)

I treated each video’s caption as its headline and asked three questions.

1. How did emotional intensity and the prevalence of information gaps change from January 2019 to November 2026?
2. How did each feature relate to the number of likes a video received?
3. Did the association between information gaps and likes vary with emotional intensity?

## Main Results

**Changes over time.** Average emotional intensity fell by an estimated 0.024 points per year. The share of captions with an information gap showed no significant trend (*p* = .307). Comparing January through November of each year, the share combining both strategies fell from 5.93% in 2019 to 3.29% in 2026.

<p align="center">
  <a href="results/figures/figure1_trends_en.png">
    <img src="results/figures/figure1_trends_en.png" width="50%" alt="Monthly averages across seven outlets show declining emotional intensity and a relatively stable share of captions with an information gap.">
  </a>
</p>

**Video likes.** In the [main-effects model](results/tables/table3_negative_binomial_regression.csv), an increase of 1/3 on the 0–1 emotional intensity scale was associated with 40.3% more expected likes. The estimated association between information gaps and likes was close to zero (*p* = .994).

**Interaction.** At an intensity of 1/3, videos whose captions contained an information gap had 6.7% more expected likes than those without a gap (*p* = .217). At 2/3, the difference rose to 34.6% (*p* = .003).

<p align="center">
  <a href="results/figures/figure2_interaction_en.png">
    <img src="results/figures/figure2_interaction_en.png" width="50%" alt="Predicted likes for captions with and without an information gap diverge as emotional intensity increases. Shading shows 95% confidence intervals.">
  </a>
</p>

[Monthly averages](results/tables/rq1_monthly_trends.csv) · [Trend tests](results/tables/rq1_mann_kendall_tests.csv) · [Predicted likes](results/tables/figure2_predicted_likes_curve.csv)

<p align="center">
  <a href="results/figures/figureB1_outlet_emotion_en.png">
    <img src="results/figures/figureB1_outlet_emotion_en.png" width="50%" alt="Figure B1. Monthly mean emotional intensity across seven news outlets, 2019–2026.">
  </a>
</p>

<p align="center">
  <a href="results/figures/figureB2_outlet_gap_en.png">
    <img src="results/figures/figureB2_outlet_gap_en.png" width="50%" alt="Figure B2. Monthly share of captions with an information gap across seven news outlets, 2019–2026.">
  </a>
</p>

## Main Contributions

- Tracking the two strategies separately shows how emotional language became more restrained while the frequency of information gaps changed little.
- The weak overall association between information gaps and likes masks a larger difference among highly emotional captions.
- For editors, the findings raise a question about journalistic ethics. Does the caption give viewers enough information to judge whether its emotional language is warranted?

Next, I’d like to collect the video covers and see how often they reveal the detail the caption leaves out.

## Data

The [analytic dataset](data/processed/douyin_central_media_186284.csv) covers **186,284 videos** from *People's Daily*, Xinhua News Agency, CCTV News, *Guangming Daily*, *Economic Daily*, *China Youth Daily*, and China News Service. All seven outlets appear in each of the 95 months. The regressions use the 183,589 videos with recorded like counts.

[**Data by outlet**](data/processed/by_outlet/) · Separate video records, monthly statistics, and Appendix B figures for all seven outlets.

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

## AI Use Disclosure

I used AI to write the code and organize this repository. Large language models coded the captions, and Codex reviewed selected captions without question marks.
