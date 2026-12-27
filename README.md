# Clickbait and Audience Engagement on Douyin

This repository contains the public replication materials for a longitudinal study of Chinese news on Douyin.

> **中国主流媒体短视频新闻的标题党策略及其传播表现——基于抖音平台的纵向分析**
>
> *Clickbait Strategies and Audience Engagement in Short-Video News: A Longitudinal Analysis of Chinese Mainstream Media on Douyin*
>
> Zihao Li · School of Journalism and Communication, Lanzhou University

[English PDF](docs/manuscript/en/clickbait_douyin_apa_en.pdf) · [中文 PDF](docs/manuscript/cn/clickbait_douyin_cn.pdf) · [LaTeX sources](docs/manuscript/)

## Study Overview

This study examines how seven Chinese news outlets used emotional language and information gaps in **186,284 Douyin video captions** from January 2019 to November 2026. We tracked both strategies over time and used negative binomial regression to examine how each related to video likes.

## Main Results

- Emotional intensity declined over time. The share of captions with an information gap remained relatively stable.
- An increase of 1/3 on the 0–1 emotional intensity scale was associated with 40.3% more expected likes.
- The estimated difference in likes between videos with and without an information gap rose from +6.7% at an intensity of 1/3 (*p* = .217) to +34.6% at 2/3 (*p* = .003).

## Data

The [video-level dataset](data/processed/douyin_central_media_186284.csv) includes public captions, video IDs, Douyin links, like counts, and coding labels. The regression models use 183,589 videos with recorded likes.

[Data dictionary and validation samples](data/processed/README.md) · [Data access and ethics](data/raw/README.md)

## Reproduce the Results

Run these commands from the repository root.

```bash
Rscript scripts/analysis/run_analysis.R
Rscript scripts/analysis/plot_figures_en.R
Rscript scripts/analysis/plot_figures_cn.R
```

[Replication guide](scripts/README.md) · [Statistical results](results/tables/)

## AI Use Disclosure

Large language models assisted with caption coding. Codex helped review selected captions, write scripts, translate the manuscript, and organize the repository.
