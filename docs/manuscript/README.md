# Manuscripts

| Edition | PDF | LaTeX | Bibliography |
| --- | --- | --- | --- |
| 中文 · 兰州大学课程论文 | [中文稿](cn/clickbait_douyin_cn.pdf) | [main_cn.tex](cn/main_cn.tex) | [references.bib](cn/references.bib) |
| English · APA 7 | [English manuscript](en/clickbait_douyin_apa_en.pdf) | [main_en.tex](en/main_en.tex) | [references.bib](en/references.bib) |

The Chinese edition uses the bundled [LZU thesis style](cn/lzu-thesis.sty), a bilingual cover, Chinese and English abstracts, and the [Chinese appendices](cn/论文附录/论文附录.tex). The English edition uses US Letter paper, one-inch margins, 12-point Times New Roman, double-spaced body text, and APA author–date citations. Both include the coding examples and the outlet-level trend analyses.

## Build both editions

Use a full TeX Live installation with XeLaTeX, latexmk, Biber, ctex, biblatex-gb7714-2015, and biblatex-apa. The builds were checked with TeX Live 2026 on macOS. Install Times New Roman locally. The Chinese style selects available Chinese fonts, including the Fandol families provided with TeX Live. No font files are bundled.

From the repository root, run each build in its own directory.

```sh
(cd docs/manuscript/cn && latexmk -xelatex -interaction=nonstopmode -halt-on-error -jobname=clickbait_douyin_cn main_cn.tex)
(cd docs/manuscript/en && latexmk -xelatex -interaction=nonstopmode -halt-on-error -jobname=clickbait_douyin_apa_en main_en.tex)
```

The figures are already included. To regenerate them, run the [R workflow](../../scripts/README.md) before building. The two bibliographies use the same 24 source records, with quotation markup adapted to each edition. Preserve both files when moving or compiling individual editions.

中文正文表 2.2 和英文 Table 2 均采用左右分组的修订版。情绪强度组报告线性加权 κ、平均绝对误差和 Pearson 相关系数。信息缺口组报告精确率、召回率和正类 F1。各项指标均可从[验证数据](../../data/processed/README.md)重新计算。
