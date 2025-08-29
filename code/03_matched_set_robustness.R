# Robustness check: Do reciprocals remain intermediate across different comparison sets?
#
# A critical question: Does our finding depend on which specific pronouns and
# determinatives we compare against? We test this by:
# 1. Defining a "canonical" comparison set (the clearest examples)
# 2. Creating many alternative comparison sets through random sampling
# 3. Using permutation tests to assess significance for each set
#
# Key innovation: We use the SAME permuted matrices for all subsets, ensuring
# fair comparison across different item selections. This reveals whether our
# result is robust or depends on cherry-picked comparisons.

suppressPackageStartupMessages({
  library(tidyverse)  # Data manipulation
  library(Matrix)     # Sparse matrices
  library(proxy)      # Distance metrics
  library(vegan)      # Ecological statistics (for quasiswap permutation)
  library(gridExtra)   # For arranging multiple plots
})

set.seed(2025)
dir.create("out", showWarnings = FALSE)

# ========== Load feature matrix ==========
data <- read.csv("matrix_clean.csv", stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(all(c("lemma", "class") %in% names(data)))

items <- data$lemma
categories <- factor(data$class, levels = c("determinative", "pronoun"))

feature_matrix <- as.matrix(data[, setdiff(names(data), c("lemma", "class"))])
storage.mode(feature_matrix) <- "numeric"
feature_matrix[is.na(feature_matrix)] <- 0
rownames(feature_matrix) <- items

# Identify our groups
all_pronouns <- items[categories == "pronoun"]
all_determinatives <- items[categories == "determinative"]
reciprocals <- intersect(c("each_other", "one_another"), items)
stopifnot(length(reciprocals) == 2)

# Identify fused determinatives (e.g., somebody, everything)
# These are our comparison baseline as they incorporate pronominal elements
fused_column <- names(data)[grepl("fused", names(data), ignore.case = TRUE)][1]
if (!is.na(fused_column)) {
  is_fused <- data[[fused_column]] == 1
} else {
  is_fused <- rep(FALSE, nrow(data))
}
all_fused <- items[categories == "determinative" & is_fused]
stopifnot(length(all_fused) >= 6)  # Need enough for meaningful subsets

# ========== Helper functions ==========

# Convert distance object to labeled matrix
as_labeled_matrix <- function(dist_obj) {
  mat <- as.matrix(dist_obj)
  labels <- attr(dist_obj, "Labels")
  rownames(mat) <- colnames(mat) <- labels
  mat
}

# Core metric: How much closer are reciprocals to pronouns vs fused determinatives?
# Positive values = more pronoun-like; negative = more determinative-like
compute_delta <- function(distance_matrix, reciprocal_items, pronoun_items, fused_items) {
  
  # For each reciprocal, compute its affinity
  reciprocal_affinities <- vapply(reciprocal_items, function(recip) {
    # Mean distance to pronouns
    dist_to_pronouns <- mean(distance_matrix[recip, pronoun_items], na.rm = TRUE)
    # Mean distance to fused determinatives  
    dist_to_fused <- mean(distance_matrix[recip, fused_items], na.rm = TRUE)
    # Difference (positive = closer to pronouns)
    dist_to_pronouns - dist_to_fused
  }, numeric(1))
  
  # Average across reciprocals
  mean(reciprocal_affinities)
}

# Two-sided p-value around the permutation mean
# This tests whether observed value differs from what permutation predicts
compute_two_sided_p <- function(observed_value, null_distribution) {
  null_mean <- mean(null_distribution)
  
  # How extreme is our observation relative to the null mean?
  observed_deviation <- abs(observed_value - null_mean)
  null_deviations <- abs(null_distribution - null_mean)
  
  # P-value: proportion of null values at least as extreme
  # Add 1 to numerator and denominator (conservative adjustment)
  p_value <- (sum(null_deviations >= observed_deviation) + 1) / (length(null_distribution) + 1)
  
  list(null_mean = null_mean, p_value = p_value)
}

# ========== Design comparison subsets ==========
# We'll test multiple ways of selecting comparison items

# How many items per class in each subset?
subset_size <- min(6, 
                   length(setdiff(all_fused, reciprocals)), 
                   length(setdiff(all_pronouns, reciprocals)))

# Canonical subset: alphabetically first items (reproducible selection)
canonical_fused <- head(sort(setdiff(all_fused, reciprocals)), subset_size)
canonical_pronouns <- head(sort(setdiff(all_pronouns, reciprocals)), subset_size)

# Random rotation subsets: different selections of items
n_rotations <- 100
rotated_fused <- replicate(n_rotations, 
                          sample(setdiff(all_fused, reciprocals), subset_size), 
                          simplify = FALSE)
rotated_pronouns <- replicate(n_rotations, 
                            sample(setdiff(all_pronouns, reciprocals), subset_size), 
                            simplify = FALSE)

# ========== Prepare data for permutation testing ==========
# Extract only the rows we'll actually use (more efficient)

# Helper to get indices
get_indices <- function(item_names) match(item_names, items)

reciprocal_indices <- get_indices(reciprocals)
canonical_fused_idx <- get_indices(canonical_fused)
canonical_pronoun_idx <- get_indices(canonical_pronouns)
rotated_fused_idx <- lapply(rotated_fused, get_indices)
rotated_pronoun_idx <- lapply(rotated_pronouns, get_indices)

# All rows we need
all_used_indices <- unique(c(
  reciprocal_indices,
  canonical_fused_idx,
  canonical_pronoun_idx,
  unlist(rotated_fused_idx),
  unlist(rotated_pronoun_idx)
))

# Subset the feature matrix
feature_subset <- feature_matrix[all_used_indices, , drop = FALSE]
subset_items <- rownames(feature_subset)

# ========== Generate permuted matrices ==========
# The quasiswap algorithm maintains row and column sums while randomizing
# This is crucial: it preserves how many features each item has AND
# how often each feature appears, testing only the association pattern

n_permutations <- 5000  # Number of permuted datasets
burnin <- 1500         # Initial swaps to ensure randomization

cat(sprintf("Generating %d permuted matrices (this may take a moment)...\n", 
            n_permutations))
cat("Using quasiswap: preserves both row sums (item feature counts) and\n")
cat("column sums (feature frequencies) while breaking item-feature associations.\n\n")

permutation_results <- vegan::permatswap(
  feature_subset, 
  method = "quasiswap",     # Maintains exact row and column totals
  mtype = "prab",           # Presence-absence data
  fixedmar = "both",        # Fix both margins (rows and columns)
  times = n_permutations,
  burnin = burnin
)

# Map indices to the subset matrix
map_to_subset <- function(original_indices) {
  match(items[original_indices], subset_items)
}

reciprocal_subset_idx <- map_to_subset(reciprocal_indices)
canonical_fused_subset <- map_to_subset(canonical_fused_idx)
canonical_pronoun_subset <- map_to_subset(canonical_pronoun_idx)
rotated_fused_subset <- lapply(rotated_fused_idx, map_to_subset)
rotated_pronoun_subset <- lapply(rotated_pronoun_idx, map_to_subset)

# ========== Compute observed statistics ==========
observed_distances <- proxy::dist(feature_subset, method = "Jaccard")
observed_dist_matrix <- as_labeled_matrix(observed_distances)

# Delta for canonical subset
observed_delta_canonical <- compute_delta(observed_dist_matrix,
                                         reciprocal_subset_idx,
                                         canonical_pronoun_subset,
                                         canonical_fused_subset)

# Delta for each rotation
observed_delta_rotations <- vapply(seq_len(n_rotations), function(k) {
  compute_delta(observed_dist_matrix,
               reciprocal_subset_idx,
               rotated_pronoun_subset[[k]],
               rotated_fused_subset[[k]])
}, numeric(1))

# ========== Compute null distributions ==========
# For each permuted matrix, compute delta for ALL subsets
# This ensures fair comparison: same permutations test all subsets

cat("Computing null distributions across all subsets...\n")

null_delta_canonical <- numeric(n_permutations)
null_delta_rotations <- matrix(NA_real_, 
                              nrow = n_permutations, 
                              ncol = n_rotations)

progress_bar <- txtProgressBar(min = 0, max = n_permutations, style = 3)

for (perm in seq_len(n_permutations)) {
  # Get permuted matrix
  permuted_matrix <- permutation_results$perm[[perm]]
  
  # Compute distances
  permuted_distances <- proxy::dist(permuted_matrix, method = "Jaccard")
  permuted_dist_matrix <- as_labeled_matrix(permuted_distances)
  
  # Delta for canonical subset under this permutation
  null_delta_canonical[perm] <- compute_delta(permuted_dist_matrix,
                                             reciprocal_subset_idx,
                                             canonical_pronoun_subset,
                                             canonical_fused_subset)
  
  # Delta for each rotation under this permutation
  for (k in seq_len(n_rotations)) {
    null_delta_rotations[perm, k] <- compute_delta(permuted_dist_matrix,
                                                  reciprocal_subset_idx,
                                                  rotated_pronoun_subset[[k]],
                                                  rotated_fused_subset[[k]])
  }
  
  # Save intermediate results periodically
  if (perm %% 200 == 0) {
    saveRDS(list(canonical = null_delta_canonical[1:perm],
                rotations = null_delta_rotations[1:perm, , drop = FALSE]),
           file = sprintf("out/permutation_checkpoint_%05d.rds", perm))
  }
  
  setTxtProgressBar(progress_bar, perm)
}
close(progress_bar)

# ========== Statistical testing ==========
# Compute p-values for each subset

canonical_test <- compute_two_sided_p(observed_delta_canonical, null_delta_canonical)

rotation_tests <- lapply(seq_len(n_rotations), function(k) {
  compute_two_sided_p(observed_delta_rotations[k], null_delta_rotations[, k])
})

# ========== Compile results ==========
results_canonical <- tibble(
  fused_items = paste(canonical_fused, collapse = "; "),
  pronoun_items = paste(canonical_pronouns, collapse = "; "),
  observed_delta = observed_delta_canonical,
  null_mean = canonical_test$null_mean,
  p_value = canonical_test$p_value,
  subset_type = "canonical"
)

results_rotations <- tibble(
  fused_items = vapply(rotated_fused, paste, character(1), collapse = "; "),
  pronoun_items = vapply(rotated_pronouns, paste, character(1), collapse = "; "),
  observed_delta = observed_delta_rotations,
  null_mean = vapply(rotation_tests, `[[`, numeric(1), "null_mean"),
  p_value = vapply(rotation_tests, `[[`, numeric(1), "p_value"),
  subset_type = "rotation"
)

all_results <- bind_rows(results_canonical, results_rotations)
write.csv(all_results, "out/matched_subset_robustness.csv", row.names = FALSE)

# ========== Document the canonical subset ==========
sink("out/matched_subset_manifest.txt")
cat("CANONICAL COMPARISON SETS\n")
cat("=" , strrep("=", 40), "\n\n")
cat("Fused determinatives used for comparison:\n")
cat(paste0("  • ", canonical_fused, collapse = "\n"))
cat("\n\n")
cat("Pronouns used for comparison:\n")
cat(paste0("  • ", canonical_pronouns, collapse = "\n"))
cat("\n")
sink()

# ========== Diagnostic plots ==========
cat("\nCreating diagnostic plots...\n")

# Plot 1: Observed delta vs p-value for all subsets
plot_significance <- ggplot(all_results, 
                           aes(observed_delta, p_value, color = subset_type)) +
  geom_point(alpha = 0.7, size = 2) +
  geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
  geom_hline(yintercept = 0.10, linetype = "dotted", color = "orange") +
  scale_color_manual(values = c(canonical = "blue", rotation = "gray40")) +
  labs(x = "Observed Δ (positive = pronoun-like)",
       y = "Two-sided p-value",
       title = "Robustness across different comparison sets",
       subtitle = "Each point represents a different subset selection") +
  theme_minimal()

# Plot 2: Distribution of p-values across rotations
rotation_p_values <- filter(all_results, subset_type == "rotation")$p_value
canonical_p <- results_canonical$p_value

plot_p_distribution <- ggplot(data.frame(p = rotation_p_values), aes(p)) +
  geom_histogram(bins = 30, fill = "gray70", color = "black", linewidth = 0.2) +
  geom_vline(xintercept = canonical_p, 
            linetype = "dashed", color = "blue", linewidth = 1) +
  geom_vline(xintercept = 0.05, linetype = "dotted", color = "red") +
  labs(x = "p-value",
       y = "Count",
       title = "Distribution of p-values across random subsets",
       subtitle = "Blue dashed = canonical subset; Red dotted = α = 0.05") +
  theme_minimal()

# Save combined plot
png("out/matched_subset_robustness.png", width = 1400, height = 600, res = 150)
gridExtra::grid.arrange(plot_significance, plot_p_distribution, ncol = 2)
dev.off()

# ========== Summary statistics for paper ==========
# Where does the canonical p-value fall in the distribution?
canonical_percentile <- ecdf(rotation_p_values)(canonical_p)

# Robustness metrics
prop_significant_05 <- mean(rotation_p_values < 0.05)
prop_significant_10 <- mean(rotation_p_values < 0.10)

summary_text <- sprintf(
  "ROBUSTNESS SUMMARY\n%s\n\n",
  strrep("=", 50)
) %>%
  paste0(sprintf(
    "Canonical subset:\n  p-value = %.3f\n  Percentile among rotations = %.1f%%\n\n",
    canonical_p,
    100 * canonical_percentile
  )) %>%
  paste0(sprintf(
    "Across %d random subsets:\n", n_rotations
  )) %>%
  paste0(sprintf(
    "  Median p-value = %.3f\n",
    median(rotation_p_values)
  )) %>%
  paste0(sprintf(
    "  Range = [%.3f, %.3f]\n",
    min(rotation_p_values), max(rotation_p_values)
  )) %>%
  paste0(sprintf(
    "  %% with p < 0.05 = %.1f%%\n",
    100 * prop_significant_05
  )) %>%
  paste0(sprintf(
    "  %% with p < 0.10 = %.1f%%\n",
    100 * prop_significant_10
  ))

cat(summary_text)
writeLines(summary_text, "out/matched_subset_robustness.txt")

# ========== Visualize the permutation null distribution ==========
# Show what we're testing against for the canonical subset

null_distribution <- tibble(delta = null_delta_canonical)

plot_null <- ggplot(null_distribution, aes(delta)) +
  geom_histogram(bins = 40, fill = "lightblue", color = "black", linewidth = 0.2) +
  geom_vline(xintercept = mean(null_delta_canonical), 
            linetype = "solid", linewidth = 1) +
  geom_vline(xintercept = observed_delta_canonical, 
            linetype = "dashed", color = "red", linewidth = 1.2) +
  annotate("text", 
          x = observed_delta_canonical, 
          y = Inf, 
          label = "Observed", 
          vjust = 2, hjust = -0.1, color = "red") +
  annotate("text", 
          x = mean(null_delta_canonical), 
          y = Inf, 
          label = "Null mean", 
          vjust = 2, hjust = 1.1) +
  labs(title = "Permutation test: Canonical subset",
       subtitle = sprintf("B = %d permutations preserving marginal totals (quasiswap)", 
                         n_permutations),
       x = "Δ (pronoun affinity)",
       y = "Count") +
  theme_minimal(base_size = 12)

ggsave("out/permutation_null.png", plot_null, 
       width = 7, height = 4.5, dpi = 300, bg = "white")

cat("\nRobustness analysis complete. Results saved to out/\n")
