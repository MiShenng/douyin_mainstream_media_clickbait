# Generate Chinese manuscript figures from results/tables/.
# Run from repository root after scripts/analysis/run_analysis.R:
#   Rscript scripts/analysis/plot_figures_cn.R

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

tab_dir <- file.path("results", "tables")
fig_dir <- file.path("results", "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

red <- "#E10000"
cn <- "Songti SC"
latin <- "Times New Roman"
accounts_cn <- c("人民日报", "新华社", "央视新闻", "光明日报", "经济日报", "中国青年报", "中国新闻网", "七家媒体等权均值")

cn_theme <- function(size = 9) {
  theme_classic(base_size = size, base_family = latin) +
    theme(
      plot.background = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      axis.line = element_line(colour = "#767676", linewidth = 0.21),
      axis.ticks = element_line(colour = "#555555", linewidth = 0.21),
      axis.ticks.length = grid::unit(1.1, "mm"),
      panel.grid.major = element_line(colour = "#D2D2D2", linewidth = 0.23, linetype = "13", lineend = "round"),
      panel.grid.minor = element_blank(),
      panel.border = element_blank(),
      axis.text = element_text(family = latin, colour = "black", size = size * 0.94),
      axis.title = element_text(family = cn, colour = "black", size = size),
      axis.title.y = element_text(margin = margin(r = 5)),
      axis.title.x = element_text(margin = margin(t = 5)),
      strip.background = element_rect(fill = "white", colour = "black", linewidth = 0.28),
      strip.text = element_text(family = cn, colour = "black", size = size, margin = margin(1.7, 2, 1.7, 2)),
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.title = element_blank(),
      legend.text = element_text(family = cn, size = size),
      plot.margin = margin(4, 5, 3, 4)
    )
}

save_cn <- function(p, stem, w, h) {
  grDevices::cairo_pdf(file.path(fig_dir, paste0(stem, ".pdf")), width = w, height = h, family = latin, bg = "white")
  print(p)
  dev.off()
  grDevices::png(file.path(fig_dir, paste0(stem, ".png")), width = w, height = h, units = "in", res = 600, bg = "white", type = "cairo")
  print(p)
  dev.off()
}

add_time <- function(d) {
  d <- copy(d)
  d[, time := as.integer(substr(month, 1, 4)) + (as.integer(substr(month, 6, 7)) - 1) / 12]
  d
}

monthly <- fread(file.path(tab_dir, "rq1_monthly_trends.csv"), encoding = "UTF-8")
cell <- fread(file.path(tab_dir, "rq1_outlet_monthly.csv"), encoding = "UTF-8")
curve <- fread(file.path(tab_dir, "figure2_predicted_likes_curve.csv"), encoding = "UTF-8")

z1 <- melt(add_time(monthly), id.vars = c("time", "month"), measure.vars = c("emotion", "gap"))
z1[, panel := factor(variable, levels = c("emotion", "gap"), labels = c("情绪强度均值", "信息缺口占比（%）"))]
z1[variable == "gap", value := 100 * value]
fit1 <- z1[, .(time = range(time), y = predict(lm(value ~ time), data.frame(time = range(time)))), by = panel]
p1 <- ggplot(z1, aes(time, value)) +
  geom_point(aes(shape = "月度观测值"), size = 1.22, colour = "black", stroke = 0.28) +
  geom_line(data = fit1, aes(time, y, linetype = "线性拟合值"), colour = red, linewidth = 0.43, inherit.aes = FALSE) +
  scale_shape_manual(values = 16) + scale_linetype_manual(values = "solid") +
  scale_x_continuous(breaks = 2019:2026, expand = expansion(mult = c(0.062, 0.032))) +
  scale_y_continuous(breaks = scales::breaks_pretty(n = 5), expand = expansion(mult = c(0.06, 0.08))) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") + labs(x = NULL, y = NULL) + cn_theme()
save_cn(p1, "figure1_trends_cn", 6.35, 3.45)

z2 <- copy(curve)
z2[, group := factor(gap, levels = c(0, 1), labels = c("无信息缺口", "有信息缺口"))]
dots2 <- z2[abs(emotion * 10 - round(emotion * 10)) < 1e-7]
p2 <- ggplot(z2, aes(emotion, estimate / 10000, group = group)) +
  geom_ribbon(aes(ymin = lo / 10000, ymax = hi / 10000, fill = group), alpha = 0.09, colour = NA, show.legend = FALSE) +
  geom_line(aes(linetype = group, colour = group), linewidth = 0.49) +
  geom_point(data = dots2, aes(shape = group), fill = "white", size = 1.66, stroke = 0.37, colour = "black") +
  scale_shape_manual(values = c(21, 16)) + scale_colour_manual(values = c("black", red)) +
  scale_linetype_manual(values = c("dashed", "solid")) + scale_fill_manual(values = c("black", red)) +
  scale_x_continuous(limits = c(0, 0.8), breaks = seq(0, 0.8, 0.1), labels = function(x) sprintf("%.1f", x), expand = expansion(mult = 0.018)) +
  scale_y_continuous(limits = c(0, NA), breaks = scales::breaks_pretty(n = 6), expand = expansion(mult = c(0, 0.05))) +
  labs(x = "情绪强度", y = "预测累计点赞数（万）") + cn_theme(9.4)
save_cn(p2, "figure2_interaction_cn", 6.35, 4.05)

# --- Appendix Figures B1 & B2: Outlet-Level Monthly Panels ---
build_panel_cn <- function(metric) {
  zp <- add_time(rbind(
    cell[, .(account, month, emotion, gap)],
    monthly[, .(account = "七家媒体等权均值", month, emotion, gap)]
  ))
  zp[, account := factor(account, levels = accounts_cn)]
  zp[, v := get(metric) * if (metric == "gap") 100 else 1]
  fitp <- zp[, .(time = range(time), y = predict(lm(v ~ time), data.frame(time = range(time)))), by = account]
  ggplot(zp, aes(time, v)) +
    geom_point(aes(shape = "月度观测值"), size = 0.85, stroke = 0.18, colour = "black") +
    geom_line(data = fitp, aes(time, y, linetype = "线性拟合"), colour = red, linewidth = 0.36, inherit.aes = FALSE) +
    scale_shape_manual(values = 16) +
    scale_linetype_manual(values = "solid") +
    guides(linetype = guide_legend(order = 1), shape = guide_legend(order = 2, override.aes = list(size = 1.55))) +
    facet_wrap(~account, ncol = 4) +
    scale_x_continuous(breaks = c(2019, 2022, 2025), expand = expansion(mult = c(0.11, 0.04))) +
    scale_y_continuous(breaks = scales::breaks_pretty(n = 4), expand = expansion(mult = c(0.04, 0.07))) +
    labs(x = NULL, y = if (metric == "gap") "信息缺口占比（%）" else "平均情绪强度") +
    cn_theme(7.8) +
    theme(panel.spacing.x = grid::unit(2.8, "mm"))
}

save_cn(build_panel_cn("emotion"), "figureB1_outlet_emotion_cn", 6.5, 4.2)
save_cn(build_panel_cn("gap"), "figureB2_outlet_gap_cn", 6.5, 4.2)

cn_dir <- file.path("docs", "manuscript", "cn", "论文图表")
dir.create(file.path(cn_dir, "分账号拟合"), recursive = TRUE, showWarnings = FALSE)
files <- c(figure1_trends_cn = "图1_标题策略的历时变化.pdf",
           figure2_interaction_cn = "图2_情绪强度与信息缺口的交互效应.pdf",
           figureB1_outlet_emotion_cn = "分账号拟合/附图1_各媒体情绪强度.pdf",
           figureB2_outlet_gap_cn = "分账号拟合/附图2_各媒体信息缺口.pdf")
stopifnot(all(file.copy(file.path(fig_dir, paste0(names(files), ".pdf")),
                        file.path(cn_dir, files), overwrite = TRUE)))
message("Chinese figures written to ", fig_dir)
