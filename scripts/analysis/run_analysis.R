# Self-contained statistical replication entry point.
# Run from repository root:
#   Rscript scripts/analysis/run_analysis.R

suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
})
setDTthreads(2)

data_path <- file.path("data", "processed", "douyin_central_media_186284.csv")
out_dir <- file.path("results", "tables")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

accounts_cn <- c("人民日报", "新华社", "央视新闻", "光明日报", "经济日报", "中国青年报", "中国新闻网")
accounts_en <- c(
  "人民日报" = "People's Daily",
  "新华社" = "Xinhua News Agency",
  "央视新闻" = "CCTV News",
  "光明日报" = "Guangming Daily",
  "经济日报" = "Economic Daily",
  "中国青年报" = "China Youth Daily",
  "中国新闻网" = "China News Service",
  "合计" = "Total"
)

# --- Mann-Kendall trend test with ties & continuity correction + Sen's slope ---
mk_sen <- function(values) {
  pos <- which(is.finite(values))
  y <- round(values[pos], 12L)
  n <- length(y)
  if (n < 12L) return(c(S = NA_real_, z = NA_real_, p = NA_real_, slope = NA_real_))
  dy <- outer(y, y, "-")
  keep <- lower.tri(dy)
  s <- sum(sign(dy[keep]))
  slope <- median(dy[keep] / outer(pos, pos, "-")[keep])
  ties <- tabulate(match(y, unique(y)))
  term <- function(k) k * (k - 1) * (2 * k + 5)
  variance <- (term(n) - sum(term(ties))) / 18
  z <- if (variance > 0) (s - sign(s)) / sqrt(variance) else NA_real_
  c(S = s, z = z, p = 2 * pnorm(-abs(z)), slope = slope)
}

# --- NB2 log-link observed information & CR1 month-clustered covariance ---
information <- function(x, y, b, lt) {
  s <- exp(lt)
  m <- as.numeric(exp(x %*% b))
  r <- m + s
  u <- s * (y - m) / r
  h <- s * (digamma(y + s) - digamma(s) + log(s / r) + (m - y) / r)
  w <- s * m * (s + y) / r^2
  a <- as.matrix(crossprod(x, Diagonal(x = w) %*% x))
  v <- -as.numeric(crossprod(x, u * m / r))
  j <- -sum(h + s^2 * (trigamma(y + s) - trigamma(s) + 1 / s - 1 / r - (m - y) / r^2))
  list(u = u, h = h, g = c(as.numeric(crossprod(x, u)), sum(h)), I = rbind(cbind(a, v), c(v, j)))
}

fit_counts <- function(x, y, cluster) {
  n <- nrow(x)
  p <- ncol(x)
  group <- as.integer(factor(cluster))
  groups <- max(group)
  stopifnot(n > p + 1L, groups > 1L, length(y) == n, all(is.finite(y)), all(y >= 0))
  xx <- as.matrix(crossprod(x))
  b <- as.numeric(solve(xx, as.numeric(crossprod(x, log1p(y)))))
  lt <- log(0.7)
  ll <- function(bb, l) sum(dnbinom(y, mu = as.numeric(exp(x %*% bb)), size = exp(l), log = TRUE))
  for (it in seq_len(70)) {
    h <- information(x, y, b, lt)
    score <- max(abs(h$g)) / n
    if (is.finite(score) && score < 1e-7) break
    step <- if (it > 3) tryCatch(chol2inv(chol(h$I)) %*% h$g, error = function(e) NULL)
    if (is.null(step)) {
      k <- seq_len(p)
      step <- c(solve(h$I[k, k], h$g[k]), if (it <= 3) 0 else h$g[p + 1] / max(n / 10, abs(h$I[p + 1, p + 1])))
    }
    step <- as.numeric(step)
    before <- ll(b, lt)
    alpha <- min(1, 2 / max(abs(step)))
    repeat {
      next_b <- b + alpha * step[1:p]
      next_lt <- lt + alpha * step[p + 1]
      after <- ll(next_b, next_lt)
      if (is.finite(after) && after >= before - 1e-7) break
      alpha <- alpha / 2
      if (alpha < 1e-9) stop("NB line search failed")
    }
    b <- next_b
    lt <- next_lt
  }
  if (score >= 1e-7) stop("NB score did not converge")
  sums <- sparseMatrix(i = group, j = seq_len(n), x = h$u, dims = c(groups, n))
  U <- cbind(as.matrix(sums %*% x), as.numeric(rowsum(h$h, group)))
  bread <- chol2inv(chol(h$I))
  vc <- crossprod(U %*% bread) * (groups / (groups - 1)) * (n - 1) / (n - ncol(U))
  dimnames(vc) <- list(c(colnames(x), "lt"), c(colnames(x), "lt"))
  list(b = setNames(b, colnames(x)), vc = vc, theta = exp(lt), groups = groups, max_score = score)
}

# --- Load & validate analytic dataset ---
message("Loading analytic dataset: ", data_path)
raw <- fread(data_path, colClasses = list(character = c("video_id", "topic")), encoding = "UTF-8", na.strings = "")
stopifnot(nrow(raw) == 186284L, !anyNA(raw$video_id), !anyDuplicated(raw$video_id),
          setequal(raw$account, accounts_cn),
          setequal(raw$month, format(seq(as.Date("2019-01-01"), as.Date("2026-11-01"), by = "month"), "%Y-%m")),
          all(raw$emotion >= 0 & raw$emotion <= 1), all(raw$gap_mixed %in% 0:1),
          all(raw$joint_mixed == raw$gap_mixed * raw$has_emotion),
          sum(!is.na(raw$like_display)) == 183589L)

d <- raw[, .(
  video_id, account, month,
  like_display = as.numeric(like_display),
  valence, emotion = as.numeric(emotion),
  gap = as.integer(gap_mixed),
  joint = as.integer(joint_mixed),
  topic = as.character(topic),
  title_length = as.numeric(title_length),
  has_emotion = as.integer(has_emotion),
  question_mark = as.integer(question_mark)
)]

# --- 1. Table 1: Sample Distribution & Descriptive Statistics ---
desc_fn <- function(g) {
  g[, .(
    total_captions = .N,
    valid_likes_n = sum(!is.na(like_display)),
    median_likes = median(like_display, na.rm = TRUE),
    mean_emotion = mean(emotion),
    gap_n = sum(gap),
    gap_share_pct = 100 * mean(gap)
  )]
}
tab1 <- rbind(
  d[, desc_fn(.SD), by = account][match(accounts_cn, account)],
  desc_fn(d)[, account := "合计"],
  use.names = TRUE
)
tab1[, outlet_en := accounts_en[account]]
setcolorder(tab1, c("account", "outlet_en"))
fwrite(tab1, file.path(out_dir, "table1_sample_descriptives.csv"), bom = TRUE)

# Table 2 uses independent validation pairs, not the full-sample fitted values.
em <- fread(file.path(dirname(data_path), "validation_emotion.csv"))
ig <- fread(file.path(dirname(data_path), "validation_gap.csv"))
stopifnot(nrow(em) == 616L, nrow(ig) == 3360L,
          all(em$reference >= 0 & em$reference <= 1),
          all(em$prediction >= 0 & em$prediction <= 1),
          all(ig$reference %in% 0:1), all(ig$prediction %in% 0:1))

# Match seven_validate.py: two 0-3 ratings yield seven possible mean scores.
a <- round(em$reference * 6)
b <- floor(em$prediction * 6 + 0.5)
expected <- outer(tabulate(a + 1, 7), tabulate(b + 1, 7)) / length(a)^2
kappa <- 1 - mean(abs(a - b)) / sum(expected * abs(outer(0:6, 0:6, "-")))
tp <- ig[, sum(reference == 1 & prediction == 1)]
precision <- tp / sum(ig$prediction)
recall <- tp / sum(ig$reference)
tab2 <- rbind(
  data.table(variable = "情绪强度", n = nrow(em),
             metric = c("线性加权 κ", "平均绝对误差", "Pearson 相关系数"),
             value = c(kappa, mean(abs(em$prediction - em$reference)), cor(em$reference, em$prediction))),
  data.table(variable = "信息缺口", n = nrow(ig),
             metric = c("精确率", "召回率", "正类 F1"),
             value = c(precision, recall, 2 * precision * recall / (precision + recall)))
)
stopifnot(all(is.finite(tab2$value)))
fwrite(tab2, file.path(out_dir, "table2_coding_validation.csv"), bom = TRUE)

# --- 2. RQ1: Monthly Series & Mann-Kendall Trend Tests ---
cell <- d[, .(
  n = .N,
  likes = sum(!is.na(like_display)),
  emotion = mean(emotion),
  gap = mean(gap),
  joint = mean(joint)
), by = .(month, account)][order(account, month)]
cell[, outlet_en := accounts_en[account]]
fwrite(cell, file.path(out_dir, "rq1_outlet_monthly.csv"), bom = TRUE)

monthly <- cell[, .(
  n = sum(n),
  likes = sum(likes),
  accounts = .N,
  emotion = mean(emotion),
  gap = mean(gap),
  joint = mean(joint)
), by = month][order(month)]
monthly[, year := as.integer(substr(month, 1, 4))]
stopifnot(nrow(monthly) == 95L, all(monthly$accounts == 7L))
fwrite(monthly, file.path(out_dir, "rq1_monthly_trends.csv"), bom = TRUE)

mk_overall <- rbindlist(lapply(c("emotion", "gap", "joint"), function(k) {
  s <- mk_sen(monthly[[k]])
  scale_mult <- if (k == "emotion") 12 else 1200
  data.table(
    metric = k,
    months = nrow(monthly),
    sen_annual_slope = scale_mult * unname(s["slope"]),
    z = unname(s["z"]),
    p_raw = unname(s["p"])
  )
}))
mk_overall[, p_bh := p.adjust(p_raw, "BH")]
fwrite(mk_overall, file.path(out_dir, "rq1_mann_kendall_tests.csv"), bom = TRUE)

# --- 3. Appendix Tables B1 & B2: Outlet-Level Mann-Kendall Tests ---
outlet_mk <- function(metric_col, mult) {
  res <- rbindlist(lapply(accounts_cn, function(acc) {
    sub <- cell[account == acc][order(month)]
    s <- mk_sen(sub[[metric_col]])
    data.table(
      account = acc,
      outlet_en = accounts_en[acc],
      sen_annual_slope = mult * unname(s["slope"]),
      z = unname(s["z"]),
      p_raw = unname(s["p"])
    )
  }))
  res
}
# The two Appendix B tables form one family of 14 outlet-level tests.
outlet_tests <- rbindlist(list(emotion = outlet_mk("emotion", 12),
                               gap = outlet_mk("gap", 1200)), idcol = "metric")
stopifnot(nrow(outlet_tests) == 14L, all(is.finite(outlet_tests$p_raw)))
outlet_tests[, p_bh := p.adjust(p_raw, "BH")]
fwrite(outlet_tests[metric == "emotion", !"metric"], file.path(out_dir, "tableB1_outlet_emotion_mk.csv"), bom = TRUE)
fwrite(outlet_tests[metric == "gap", !"metric"], file.path(out_dir, "tableB2_outlet_gap_mk.csv"), bom = TRUE)

# --- 4. RQ2 & RQ3: Negative Binomial Regression & Predicted Interaction Curve ---
message("Fitting NB2 regression models (RQ2 & RQ3) with month-clustered SEs...")
reg_d <- d[!is.na(like_display)]
reg_d[, e := 3 * emotion - 1]

fitted <- lapply(c("RQ2", "RQ3"), function(rq) {
  rhs <- c(if (rq == "RQ2") "e+gap" else "e*gap", "account", "month", "topic", "log1p(title_length)", "valence")
  X <- sparse.model.matrix(reformulate(rhs), data = reg_d)
  obj <- fit_counts(X, reg_d$like_display, reg_d$month)
  co <- obj$b
  vc <- obj$vc[names(co), names(co), drop = FALSE]
  nameset <- intersect(c("e", "gap", "e:gap"), names(co))
  crit <- qt(0.975, obj$groups - 1)
  se <- sqrt(diag(vc)[nameset])
  est <- co[nameset]
  tab <- data.table(
    model = rq, term = nameset,
    b = unname(est), cluster_se = unname(se),
    irr = exp(unname(est)), ci_lo = exp(est - crit * se), ci_hi = exp(est + crit * se),
    p = 2 * pt(-abs(est / se), obj$groups - 1),
    n = nrow(X), clusters = obj$groups, theta = obj$theta
  )
  if (rq == "RQ2") return(list(table = tab))

  # Conditional gap contrasts at emotion = 1/3 (e = 0) and emotion = 2/3 (e = 1)
  contrasts <- rbindlist(lapply(list(
    list(label = "gap_at_emotion_1_3", w = c(gap = 1)),
    list(label = "gap_at_emotion_2_3", w = c(gap = 1, "e:gap" = 1))
  ), function(item) {
    ids <- names(item$w)
    beta <- sum(co[ids] * item$w)
    s_err <- sqrt(drop(t(item$w) %*% vc[ids, ids, drop = FALSE] %*% item$w))
    data.table(
      model = "RQ3_contrast", term = item$label,
      b = beta, cluster_se = s_err,
      irr = exp(beta), ci_lo = exp(beta - crit * s_err), ci_hi = exp(beta + crit * s_err),
      p = 2 * pt(-abs(beta / s_err), obj$groups - 1),
      n = nrow(X), clusters = obj$groups, theta = obj$theta
    )
  }))

  # Marginal standardization curve over empirical control distribution
  off <- co
  off[nameset] <- 0
  mu <- exp(as.numeric(X %*% off))
  gradient <- as.numeric(crossprod(X, mu)) / sum(mu)
  names(gradient) <- names(co)
  grid <- CJ(gap = 0:1, emotion = sort(unique(c((0:160) / 200, 1 / 3, 2 / 3))))
  D <- matrix(gradient, nrow = nrow(grid), ncol = length(co), byrow = TRUE, dimnames = list(NULL, names(co)))
  D[, "e"] <- 3 * grid$emotion - 1
  D[, "gap"] <- grid$gap
  D[, "e:gap"] <- D[, "e"] * D[, "gap"]
  logavg <- log(mean(mu)) + as.numeric(D[, nameset] %*% co[nameset])
  se_grid <- sqrt(rowSums((D %*% vc) * D))
  grid[, c("estimate", "lo", "hi") := .(exp(logavg), exp(logavg - crit * se_grid), exp(logavg + crit * se_grid))]
  list(table = rbind(tab, contrasts), curve = grid)
})

reg_table <- rbindlist(lapply(fitted, "[[", "table"))
fwrite(reg_table, file.path(out_dir, "table3_negative_binomial_regression.csv"), bom = TRUE)
fwrite(fitted[[2]]$curve, file.path(out_dir, "figure2_predicted_likes_curve.csv"), bom = TRUE)

message("Replication complete. All tables written to: ", out_dir)
print(reg_table[, .(model, term, b = round(b, 4), cluster_se = round(cluster_se, 4), irr = round(irr, 3), p = signif(p, 3))])
