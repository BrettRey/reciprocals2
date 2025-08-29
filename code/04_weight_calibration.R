# 04_weight_calibration.R — robust w-hat from simulation percentiles (fixed)

# Inputs:  out/sim_recovery_percentiles.csv  (from 01_fake_data_recovery.R)
# Outputs: out/weight_calibration.txt, out/weight_calibration.png

suppressPackageStartupMessages({ library(tidyverse); library(ggplot2) })
dir.create("out", showWarnings = FALSE)

# ---- 1) Load + validate -----------------------------------------------------
raw <- readr::read_csv(
  "out/sim_recovery_percentiles.csv",
  col_types = readr::cols(.default = readr::col_guess()),
  progress = FALSE, trim_ws = TRUE
)

names(raw) <- names(raw) |> stringr::str_replace_all("\\s+", "") |> tolower()

required <- c("weight","metric","empirical","percentile")
if (!all(required %in% names(raw))) {
  stop("CSV must contain columns: ", paste(required, collapse = ", "),
       ". Saw: ", paste(names(raw), collapse = ", "))
}

# Coerce types safely without elementwise type tests
raw <- raw |>
  mutate(
    # always create w from weight
    w = suppressWarnings(as.numeric(weight)),
    empirical  = suppressWarnings(as.numeric(empirical)),
    metric     = as.character(metric)
  )

# If percentile is character (e.g. "50%"), convert once; else just numeric-coerce
if (is.character(raw$percentile)) {
  raw$percentile <- readr::parse_number(raw$percentile) /
    ifelse(stringr::str_detect(raw$percentile, "%"), 100, 1)
} else {
  raw$percentile <- suppressWarnings(as.numeric(raw$percentile))
}

targets <- c("ridge_prob_each","ridge_prob_one","mean_affinity")

if (!any(raw$metric %in% targets)) {
  stop("No rows match target metrics: ", paste(targets, collapse = ", "),
       ". Available metrics: ", paste(sort(unique(raw$metric)), collapse = ", "))
}

perc <- raw |>
  filter(metric %in% targets) |>
  select(w, metric, empirical, percentile) |>
  arrange(metric, w)

# require ≥2 finite (w, percentile) points per metric
check <- perc |>
  group_by(metric) |>
  summarise(n_finite = sum(is.finite(w) & is.finite(percentile)), .groups="drop")

if (any(check$n_finite < 2)) {
  bad <- check$metric[check$n_finite < 2]
  stop("Insufficient points (<2 finite w/percentile) for metrics: ",
       paste(bad, collapse = ", "),
       ". Fix the CSV generation upstream.")
}


# echo input actually used
write.csv(perc, "out/weight_calibration_input.csv", row.names = FALSE)

# ---- 2) Invert percentile -> w at 0.5 (sorted by percentile) ----------------
w_at_0p5_extrap <- function(w, p) {
  ok <- is.finite(w) & is.finite(p); w <- w[ok]; p <- p[ok]
  if (length(w) < 2) return(NA_real_)
  o <- order(p); p <- p[o]; w <- w[o]
  dup <- !duplicated(data.frame(p = p, w = w)); p <- p[dup]; w <- w[dup]
  if (length(p) < 2) return(NA_real_)
  if (min(p) <= 0.5 && max(p) >= 0.5) {
    return(approx(x = p, y = w, xout = 0.5, ties = "ordered")$y)
  }
  idx <- order(abs(p - 0.5))[1:2]
  p1 <- p[idx[1]]; p2 <- p[idx[2]]; w1 <- w[idx[1]]; w2 <- w[idx[2]]
  if (!is.finite(p2 - p1) || (p2 - p1) == 0) return(NA_real_)
  w1 + (0.5 - p1) * (w2 - w1) / (p2 - p1)
}

w_table <- perc |>
  group_by(metric) |>
  summarise(
    w_hat = w_at_0p5_extrap(w, percentile),
    method = case_when(
      min(percentile, na.rm = TRUE) <= 0.5 & max(percentile, na.rm = TRUE) >= 0.5 ~ "interpolation",
      min(percentile, na.rm = TRUE) >  0.5                                        ~ "extrapolation (low)",
      max(percentile, na.rm = TRUE) <  0.5                                        ~ "extrapolation (high)",
      TRUE                                                                        ~ "unknown"
    ),
    .groups = "drop"
  )

if (all(is.na(w_table$w_hat))) stop("All per-metric ŵ are NA; cannot proceed.")

# ---- 3) Two consensuses -----------------------------------------------------
consensus_median <- median(w_table$w_hat, na.rm = TRUE)

# SSE-minimising consensus: piecewise-linear per metric, optimise w in [0,1]
interp_fun <- function(rows) {
  function(wq) {
    wr <- rows$w; pr <- rows$percentile
    ok <- is.finite(wr) & is.finite(pr); wr <- wr[ok]; pr <- pr[ok]
    if (length(wr) < 2) return(NA_real_)
    o <- order(wr); wr <- wr[o]; pr <- pr[o]
    if (min(wr) <= wq && wq <= max(wr)) {
      approx(x = wr, y = pr, xout = wq, ties = "ordered")$y
    } else if (wq < min(wr)) {
      i <- order(wr)[1:2]; w1 <- wr[i[1]]; w2 <- wr[i[2]]; p1 <- pr[i[1]]; p2 <- pr[i[2]]
      p1 + (wq - w1) * (p2 - p1) / (w2 - w1)
    } else {
      i <- order(wr, decreasing = TRUE)[1:2]; w1 <- wr[i[1]]; w2 <- wr[i[2]]; p1 <- pr[i[1]]; p2 <- pr[i[2]]
      p1 + (wq - w1) * (p2 - p1) / (w2 - w1)
    }
  }
}

per_metric_fun <- purrr::map(split(perc, perc$metric), interp_fun)

obj <- function(wq) {
  vals <- vapply(per_metric_fun, function(f) f(wq), numeric(1))
  if (all(is.na(vals))) return(Inf)                  # ensure optimize() is well-defined
  mean((vals - 0.5)^2, na.rm = TRUE) + sum(is.na(vals)) * 1e-3  # small NA penalty
}

consensus_sse <- optimize(obj, interval = c(0, 1))$minimum

# ---- 4) Write results -------------------------------------------------------
sink("out/weight_calibration.txt")
cat("w-hat by metric (target percentile = 0.50)\n")
for (i in seq_len(nrow(w_table))) {
  cat(sprintf("  %-16s : %.3f   [%s]\n",
              w_table$metric[i], w_table$w_hat[i], w_table$method[i]))
}
cat(sprintf("\nConsensus w-hat (median of per-metric hats): %.3f\n", consensus_median))
cat(sprintf("Consensus w-hat (min SSE across metrics):   %.3f\n", consensus_sse))
sink()

# ---- 5) Plot with per-metric hats + both consensuses ------------------------
plt <- perc |>
  ggplot(aes(w, percentile, color = metric)) +
  geom_hline(yintercept = 0.5, linetype = 2) +
  geom_point(size = 3) +
  geom_line() +
  geom_vline(data = filter(w_table, is.finite(w_hat)),
             aes(xintercept = w_hat, color = metric),
             linetype = 3, show.legend = FALSE) +
  geom_vline(xintercept = consensus_median, linetype = 3) +
  geom_vline(xintercept = consensus_sse,  linetype = 3, alpha = .6) +
  scale_x_continuous(breaks = sort(unique(perc$w))) +
  labs(title = "Calibration to percentiles across mixture weights",
       x = "Mixture weight w (pronoun share)",
       y = "Empirical percentile within simulated distribution") +
  theme_minimal()

ggsave("out/weight_calibration.png", plt, width = 7, height = 4.8, dpi = 300, bg = "white")
