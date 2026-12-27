# Generate publication-quality English vector PDFs & 600-DPI PNGs for the APA manuscript.
# Run from repository root after scripts/analysis/run_analysis.R:
#   Rscript scripts/analysis/plot_figures_en.R

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

tab_dir <- file.path("results", "tables")
fig_dir <- file.path("results", "figures")
apa_fig_dir <- file.path("docs", "manuscript", "en", "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(apa_fig_dir, recursive = TRUE, showWarnings = FALSE)

red <- "#E10000"
latin <- "Times New Roman"

outlets_order_en <- c(
  "People's Daily", "Xinhua News Agency", "CCTV News", "Guangming Daily",
  "Economic Daily", "China Youth Daily", "China News Service", "Equal-Weighted Mean"
)

apa_theme <- function(size = 9.5) {
  theme_classic(base_size = size, base_family = latin) +
    theme(
      plot.background = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      axis.line = element_line(colour = "#666666", linewidth = 0.24),
      axis.ticks = element_line(colour = "#555555", linewidth = 0.24),
      axis.ticks.length = grid::unit(1.1, "mm"),
      panel.grid.major = element_line(colour = "#D6D6D6", linewidth = 0.23, linetype = "13", lineend = "round"),
      panel.grid.minor = element_blank(),
      panel.border = element_blank(),
      axis.text = element_text(family = latin, colour = "black", size = size * 0.92),
      axis.title = element_text(family = latin, colour = "black", size = size),
      axis.title.y = element_text(margin = margin(r = 6)),
      axis.title.x = element_text(margin = margin(t = 6)),
      strip.background = element_rect(fill = "white", colour = "black", linewidth = 0.30),
      strip.text = element_text(family = latin, colour = "black", size = size * 0.95, margin = margin(2.2, 3, 2.2, 3)),
      strip.placement = "outside",
      panel.spacing.x = grid::unit(4.2, "mm"),
      panel.spacing.y = grid::unit(3.4, "mm"),
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.justification = "center",
      legend.key = element_rect(fill = "white", colour = NA),
      legend.title = element_blank(),
      legend.key.width = grid::unit(9.5, "mm"),
      legend.key.height = grid::unit(3.5, "mm"),
      legend.text = element_text(family = latin, size = size * 0.94),
      legend.margin = margin(2, 0, 0, 0),
      legend.box.spacing = grid::unit(2, "mm"),
      legend.spacing.x = grid::unit(3, "mm"),
      plot.margin = margin(4, 5, 3, 4)
    )
}

save_both <- function(p, stem, w, h) {
  render_grob <- function() {
    on.exit(dev.off())
    grid::grid.newpage()
    layout <- ggplotGrob(p)
    strip <- layout$layout[grepl("^strip-t", layout$layout$name), ]
    if (nrow(strip)) layout <- gtable::gtable_add_rows(layout, grid::unit(1.4, "mm"), pos = max(strip$b))
    grid::grid.draw(layout)
  }
  for (dest in c(fig_dir, apa_fig_dir)) {
    grDevices::cairo_pdf(file.path(dest, paste0(stem, ".pdf")), width = w, height = h, family = latin, bg = "white")
    render_grob()
  }
  grDevices::png(file.path(fig_dir, paste0(stem, ".png")), width = w, height = h, units = "in", res = 600, bg = "white", type = "cairo")
  render_grob()
}

add_time <- function(d) {
  d <- copy(d)
  d[, time := as.integer(substr(month, 1, 4)) + (as.integer(substr(month, 6, 7)) - 1) / 12]
  d
}

monthly <- fread(file.path(tab_dir, "rq1_monthly_trends.csv"), encoding = "UTF-8")
cell <- fread(file.path(tab_dir, "rq1_outlet_monthly.csv"), encoding = "UTF-8")
curve <- fread(file.path(tab_dir, "figure2_predicted_likes_curve.csv"), encoding = "UTF-8")

# --- Figure 1: Monthly Longitudinal Trends ---
z1 <- melt(add_time(monthly), id.vars = c("time", "month"), measure.vars = c("emotion", "gap"))
z1[, panel := factor(variable, levels = c("emotion", "gap"),
                     labels = c("Mean Emotional Intensity", "Information Gap Share (%)"))]
z1[variable == "gap", value := 100 * value]
fit1 <- z1[, .(time = range(time), y = predict(lm(value ~ time), data.frame(time = range(time)))), by = panel]

p1 <- ggplot(z1, aes(time, value)) +
  geom_point(aes(shape = "Monthly Observation"), size = 1.25, colour = "black", stroke = 0.28) +
  geom_line(data = fit1, aes(time, y, linetype = "Linear Fit"), colour = red, linewidth = 0.46, inherit.aes = FALSE) +
  scale_shape_manual(values = 16) +
  scale_linetype_manual(values = "solid") +
  guides(linetype = guide_legend(order = 1), shape = guide_legend(order = 2, override.aes = list(size = 1.75))) +
  scale_x_continuous(breaks = 2019:2026, expand = expansion(mult = c(0.06, 0.035))) +
  scale_y_continuous(breaks = scales::breaks_pretty(n = 5), expand = expansion(mult = c(0.06, 0.08))) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") +
  labs(x = NULL, y = NULL) +
  apa_theme(9.5) +
  theme(axis.text.x = element_text(size = 7.8))

save_both(p1, "figure1_trends_en", 6.5, 3.5)

# --- Figure 2: Interaction Effect on Predicted Likes ---
z2 <- copy(curve)
z2[, group := factor(gap, levels = c(0, 1), labels = c("Without Information Gap", "With Information Gap"))]
dots2 <- z2[abs(emotion * 10 - round(emotion * 10)) < 1e-7]

p2 <- ggplot(z2, aes(emotion, estimate / 10000, group = group)) +
  geom_ribbon(aes(ymin = lo / 10000, ymax = hi / 10000, fill = group), alpha = 0.09, colour = NA, show.legend = FALSE) +
  geom_line(aes(linetype = group, colour = group), linewidth = 0.50) +
  geom_point(data = dots2, aes(shape = group), fill = "white", size = 1.7, stroke = 0.38, colour = "black") +
  scale_shape_manual(values = c(21, 16)) +
  scale_colour_manual(values = c("black", red)) +
  scale_linetype_manual(values = c("dashed", "solid")) +
  scale_fill_manual(values = c("black", red)) +
  scale_x_continuous(limits = c(0, 0.8), breaks = seq(0, 0.8, 0.1), labels = function(x) sprintf("%.1f", x), expand = expansion(mult = 0.018)) +
  scale_y_continuous(limits = c(0, NA), breaks = scales::breaks_pretty(n = 6), expand = expansion(mult = c(0, 0.05))) +
  labs(x = "Emotional Intensity", y = "Predicted Cumulative Likes (10,000s)", colour = NULL, linetype = NULL, shape = NULL) +
  apa_theme(9.6) +
  theme(legend.key.width = grid::unit(13, "mm"))

save_both(p2, "figure2_interaction_en", 6.3, 4.0)

# --- Appendix Figures B1 & B2: Outlet-Level Monthly Panels ---
build_panel_en <- function(metric) {
  zp <- add_time(rbind(
    cell[, .(outlet_en, month, emotion, gap)],
    monthly[, .(outlet_en = "Equal-Weighted Mean", month, emotion, gap)]
  ))
  zp[, outlet_en := factor(outlet_en, levels = outlets_order_en)]
  zp[, v := get(metric) * if (metric == "gap") 100 else 1]
  fitp <- zp[, .(time = range(time), y = predict(lm(v ~ time), data.frame(time = range(time)))), by = outlet_en]
  ggplot(zp, aes(time, v)) +
    geom_point(aes(shape = "Monthly Observation"), size = 0.85, stroke = 0.18, colour = "black") +
    geom_line(data = fitp, aes(time, y, linetype = "Linear Fit"), colour = red, linewidth = 0.36, inherit.aes = FALSE) +
    scale_shape_manual(values = 16) +
    scale_linetype_manual(values = "solid") +
    guides(linetype = guide_legend(order = 1), shape = guide_legend(order = 2, override.aes = list(size = 1.55))) +
    facet_wrap(~outlet_en, ncol = 4) +
    scale_x_continuous(breaks = c(2019, 2022, 2025), expand = expansion(mult = c(0.11, 0.04))) +
    scale_y_continuous(breaks = scales::breaks_pretty(n = 4), expand = expansion(mult = c(0.04, 0.07))) +
    labs(x = NULL, y = if (metric == "gap") "Information Gap Share (%)" else "Mean Emotional Intensity") +
    apa_theme(7.8) +
    theme(panel.spacing.x = grid::unit(2.8, "mm"))
}

save_both(build_panel_en("emotion"), "figureB1_outlet_emotion_en", 6.5, 4.2)
save_both(build_panel_en("gap"), "figureB2_outlet_gap_en", 6.5, 4.2)

message("English APA figures generated in ", fig_dir, " and ", apa_fig_dir)
