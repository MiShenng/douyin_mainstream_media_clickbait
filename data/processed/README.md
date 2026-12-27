# Data Dictionary

All files are UTF-8 CSVs. Read `video_id` as text to retain every digit. In a spreadsheet, import the CSV and explicitly set that column to text before loading it. The same applies to the categorical topic code.

[Data by outlet](by_outlet/) provides separate video and monthly CSVs for each of the seven news outlets.

## Video records

[`douyin_central_media_186284.csv`](douyin_central_media_186284.csv) has one row per retained video, 186,284 unique IDs, and 24 columns. The original publication language is Chinese.

| Column | Definition |
| --- | --- |
| `video_id` | Douyin video identifier, stored as a string for analysis. |
| `url` | Public link constructed from the video ID. |
| `account` | Publishing outlet in Chinese. [Table 1](../../results/tables/table1_sample_descriptives.csv) supplies English names. |
| `month` | Analysis month, YYYY-MM. The 95 months run from 2019-01 through 2026-11. |
| `month_source` | Month assignment from profile grouping (`group`, 163,561), the video ID (`id_proxy`, 22,685), or a page date (`page`, 38). |
| `proxy_boundary` | 1 for an ID-based date on the first or last day of a month (1,714 cases), 0 otherwise. These cases may be sensitive to month assignment. |
| `caption` | Cleaned public post text used as the news headline. Different videos may share identical captions. |
| `title_length` | Character count of the cleaned caption. The regressions use `log1p(title_length)`. |
| `like_display` | Numeric cumulative like count derived from the recorded display. Missing values are excluded from the regressions. |
| `profile_count_raw` | Original count as displayed, which can include an abbreviated unit. |
| `emotion` | Expected emotional intensity on a 0–1 scale. For predicted level probabilities *p₀* through *p₃*, the score is (*p₁* + 2*p₂* + 3*p₃*) / 3. |
| `emotion_mode` | Most probable intensity level, 0 to 3. Appendix A defines each level. |
| `has_emotion` | 1 when the predicted probability of level 0 is below .5, 0 otherwise. |
| `valence` | Categorical valence code (O, P, N, or M). Entered as a factor in each regression. |
| `gap_mixed` | Final binary information-gap indicator after model scoring and selective review. This is the primary gap measure. |
| `gap_auto` | Automated gap classification before selective review. |
| `gap_twostage` | Earlier two-stage gap classification retained for comparison. |
| `joint_mixed` | Binary co-occurrence indicator, `has_emotion × gap_mixed`, used for monthly trends. |
| `interaction_mixed` | Raw product `emotion × gap_mixed`. Model 2 uses the rescaled intensity term described below. |
| `topic` | Topic assignment, entered as a categorical control with 25 observed values. |
| `question_mark` | Binary flag for the presence of a question mark in the caption. |
| `review_no` | Index for the selective review of captions. Zero denotes no review. There are 21,526 positive indices. |
| `in_model_fit` | Membership flag for the coding model fitting set (17,387 rows). |
| `in_mixed_audit` | Membership flag for the mixed information-gap audit (3,360 rows). |

### Denominators

The descriptives and monthly trends use all 186,284 videos. The 2,695 missing like counts remain missing. Both regressions use 183,589 observations. A sample-wide percentage weights each video equally. A monthly trend point gives each outlet one-seventh of the weight irrespective of posting volume.

Model 2 uses `e = 3 × emotion − 1` and `e × gap_mixed`. Its gap coefficient thus compares captions at intensity 1/3. At intensity 2/3 the contrast combines the gap and interaction coefficients.

## Table 2 validation pairs

Each file contains two numeric columns, `reference` and `prediction`. The row order is local to that file. Do not join these files to the main table by row number.

- [`validation_emotion.csv`](validation_emotion.csv) contains 616 pairs from the held-out 2026 test split. The reference is the normalized mean of two intensity ratings. The prediction is continuous. Weighted κ uses seven bins, while mean absolute error and Pearson's correlation use the original values.
- [`validation_gap.csv`](validation_gap.csv) contains 3,360 pairs from the blind information-gap audit. The reference is the first coding pass (A) and the prediction is the mixed procedure's decision at validation time. There are 181 true positives, 48 false positives, 38 false negatives, and 3,093 true negatives.

The reference labels come from the project's model-assisted coding process. These metrics describe agreement with those labels. The files preserve the evaluation snapshot separately from subsequent full-corpus scoring.
