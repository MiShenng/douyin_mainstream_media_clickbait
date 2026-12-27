# Data by News Outlet

Each outlet has one CSV with a row per video and one with a row per month. All seven outlets cover January 2019 through November 2026.

| News outlet | Videos | Videos with recorded likes | CSV files |
| --- | ---: | ---: | --- |
| People's Daily · 人民日报 | 12,668 | 12,477 | [Videos](peoples_daily/videos.csv) · [Monthly](peoples_daily/monthly.csv) |
| Xinhua News Agency · 新华社 | 50,099 | 48,208 | [Videos](xinhua/videos.csv) · [Monthly](xinhua/monthly.csv) |
| CCTV News · 央视新闻 | 18,838 | 18,431 | [Videos](cctv_news/videos.csv) · [Monthly](cctv_news/monthly.csv) |
| Guangming Daily · 光明日报 | 8,719 | 8,701 | [Videos](guangming_daily/videos.csv) · [Monthly](guangming_daily/monthly.csv) |
| Economic Daily · 经济日报 | 11,787 | 11,775 | [Videos](economic_daily/videos.csv) · [Monthly](economic_daily/monthly.csv) |
| China Youth Daily · 中国青年报 | 27,179 | 27,136 | [Videos](china_youth_daily/videos.csv) · [Monthly](china_youth_daily/monthly.csv) |
| China News Service · 中国新闻网 | 56,994 | 56,861 | [Videos](china_news_service/videos.csv) · [Monthly](china_news_service/monthly.csv) |
| **All seven outlets** | **186,284** | **183,589** | [Videos](../douyin_central_media_186284.csv) · [Monthly](../../../results/tables/rq1_outlet_monthly.csv) |

The video files retain all 24 fields in the [data dictionary](../README.md). Import `video_id` as text to preserve every digit. These files split the original sample by outlet. Combining them with the full dataset would double-count the videos.

Each monthly file contains 95 observations. `n` counts videos and `likes` counts videos with a recorded like count. `emotion` is the monthly mean intensity. `gap` and `joint` are the shares of captions with an information gap and with both strategies, respectively. Multiply these shares by 100 for percentages.

## Monthly Trends by Outlet

The seven outlet panels and the equal-weighted mean reproduce Appendix B. Select either figure to see it at full size.

<p align="center">
  <a href="../../../results/figures/figureB1_outlet_emotion_en.png"><img src="../../../results/figures/figureB1_outlet_emotion_en.png" width="50%" alt="Figure B1. Monthly emotional intensity by news outlet, 2019–2026."></a>
</p>

[Figure B1 · Emotional intensity](../../../results/figures/figureB1_outlet_emotion_en.pdf) · [Trend tests](../../../results/tables/tableB1_outlet_emotion_mk.csv)

<p align="center">
  <a href="../../../results/figures/figureB2_outlet_gap_en.png"><img src="../../../results/figures/figureB2_outlet_gap_en.png" width="50%" alt="Figure B2. Monthly percentage of captions with an information gap by news outlet, 2019–2026."></a>
</p>

[Figure B2 · Information gaps](../../../results/figures/figureB2_outlet_gap_en.pdf) · [Trend tests](../../../results/tables/tableB2_outlet_gap_mk.csv)
