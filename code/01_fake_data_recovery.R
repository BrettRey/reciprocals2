# Simulation study: Testing whether reciprocals pattern as pronoun-determinative intermediates
# 
# This script tests whether the intermediate status of reciprocals (each_other, one_another)
# could arise by chance if they were actually pure pronouns or pure determinatives.
# We simulate data under different mixture assumptions and compare to observed patterns.
#
# Key idea: If reciprocals truly are 35% pronoun-like, we should be able to recover
# that proportion from various distance and classification metrics.

suppressPackageStartupMessages({
  library(tidyverse)  # Data manipulation
  library(Matrix)     # Sparse matrix operations
  library(proxy)      # Distance metrics
  library(glmnet)     # Regularized logistic regression
  library(ggplot2)    # Visualization
})

dir.create("out", showWarnings = FALSE)

# ========== Load the feature matrix ==========
# Each row is a lemma, columns are binary syntactic features
# The 'class' column contains the gold-standard category (pronoun vs determinative)

dat <- read.csv("matrix_clean.csv", stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(all(c("lemma", "class") %in% names(dat)))

items <- dat$lemma
categories <- factor(dat$class, levels = c("determinative", "pronoun"))

# Extract feature matrix (everything except lemma and class columns)
feature_matrix <- as.matrix(dat[, setdiff(names(dat), c("lemma", "class"))])
storage.mode(feature_matrix) <- "numeric"
feature_matrix[is.na(feature_matrix)] <- 0  # Treat missing as absence
rownames(feature_matrix) <- items

# Identify our target reciprocals
reciprocals <- intersect(c("each_other", "one_another"), items)
if (length(reciprocals) != 2) {
  stop("Both reciprocals must be present in the data")
}

# Quick sanity check: reciprocals should differ in their feature profiles
# (If identical, our analysis premise is questionable)
n_different_features <- sum(feature_matrix["each_other", ] != feature_matrix["one_another", ])
if (n_different_features == 0) {
  warning("Reciprocals have identical feature profiles—unexpected for this analysis")
}
cat(sprintf("Reciprocals differ in %d features\n", n_different_features))

# ========== Define comparison sets ==========
# We'll compare reciprocals to these known groups

pronouns <- items[categories == "pronoun"]
determinatives <- items[categories == "determinative"]

# Identify fused determinatives (e.g., somebody, everything)
# These are theoretically interesting as they incorporate pronominal elements
fused_column <- names(dat)[grepl("fused", names(dat), ignore.case = TRUE)][1]
if (!is.na(fused_column)) {
  is_fused <- dat[[fused_column]] == 1
} else {
  is_fused <- rep(FALSE, nrow(dat))
}
fused_determinatives <- items[categories == "determinative" & is_fused]

if (length(fused_determinatives) < 2) {
  stop("Need at least 2 fused determinatives for meaningful comparison")
}

# ========== Distance-based analysis functions ==========
# We use Jaccard distance: proportion of features where items differ
# (appropriate for binary features; ranges from 0=identical to 1=completely different)

compute_jaccard <- function(matrix) {
  proxy::dist(matrix, method = "Jaccard")
}

# Convert distance object to named matrix for easier manipulation
distance_to_matrix <- function(dist_obj) {
  mat <- as.matrix(dist_obj)
  labels <- attr(dist_obj, "Labels")
  rownames(mat) <- colnames(mat) <- labels
  mat
}

# Calculate mean distance from source item to target set
mean_distance <- function(dist_obj, source_item, target_items) {
  dist_matrix <- distance_to_matrix(dist_obj)
  mean(dist_matrix[source_item, target_items, drop = FALSE])
}

# Key metric: How much closer is a reciprocal to pronouns vs fused determinatives?
# Positive values = more pronoun-like; negative = more determinative-like
pronoun_affinity <- function(dist_obj, reciprocal, pronoun_set, fused_set) {
  dist_to_pronouns <- mean_distance(dist_obj, reciprocal, pronoun_set)
  dist_to_fused <- mean_distance(dist_obj, reciprocal, fused_set)
  dist_to_pronouns - dist_to_fused  # Note: this is backwards from usual
}

# Find k nearest neighbors (useful for local structure analysis)
find_nearest <- function(dist_obj, item, k = 5) {
  dist_matrix <- distance_to_matrix(dist_obj)
  distances <- dist_matrix[item, ]
  # Sort and exclude the item itself
  neighbors <- setdiff(names(sort(distances)), item)
  neighbors[1:k]
}

# ========== Calculate empirical (observed) reference values ==========
# These are what we'll compare our simulations against

observed_distances <- compute_jaccard(feature_matrix)

# How pronoun-like are the reciprocals in the actual data?
empirical_affinity_each <- pronoun_affinity(observed_distances, "each_other", 
                                           pronouns, fused_determinatives)
empirical_affinity_one <- pronoun_affinity(observed_distances, "one_another", 
                                          pronouns, fused_determinatives)
empirical_affinity_mean <- mean(c(empirical_affinity_each, empirical_affinity_one))

# Also get supervised classification probabilities if available
# Ridge regression (L2 penalty) prevents overfitting with many features
ridge_probs_file <- "recip_pred_probs.csv"

if (file.exists(ridge_probs_file)) {
  # Use pre-computed probabilities if available
  ridge_results <- read.csv(ridge_probs_file, stringsAsFactors = FALSE)
  
  # Handle different column naming conventions
  if ("alpha" %in% names(ridge_results)) {
    ridge_probs <- ridge_results %>%
      filter(alpha == 0 | grepl("ridge", as.character(alpha))) %>%
      select(lemma, P_pron)
  } else {
    ridge_probs <- ridge_results %>% select(lemma, P_pron)
  }
  
  empirical_prob_each <- ridge_probs$P_pron[match("each_other", ridge_probs$lemma)]
  empirical_prob_one <- ridge_probs$P_pron[match("one_another", ridge_probs$lemma)]
  
} else {
  # Compute ridge regression probabilities ourselves
  # Train only on non-reciprocals to avoid circularity
  training_items <- !(items %in% reciprocals)
  
  # alpha=0 means pure ridge (L2 penalty); cv selects optimal lambda
  ridge_model <- cv.glmnet(x = feature_matrix[training_items, ],
                           y = categories[training_items],
                           family = "binomial", 
                           alpha = 0,  # 0 = ridge, 1 = lasso
                           nfolds = 10,
                           type.measure = "deviance")
  
  # Predict probabilities for reciprocals
  reciprocal_probs <- predict(ridge_model, 
                              newx = feature_matrix[items %in% reciprocals, ],
                              s = "lambda.min",  # Use optimal lambda
                              type = "response")
  
  empirical_prob_each <- reciprocal_probs[match("each_other", reciprocals)]
  empirical_prob_one <- reciprocal_probs[match("one_another", reciprocals)]
}

cat(sprintf("Empirical P(pronoun) from ridge regression:\n"))
cat(sprintf("  each_other: %.3f\n", empirical_prob_each))
cat(sprintf("  one_another: %.3f\n", empirical_prob_one))

# ========== Estimate feature probabilities for simulation ==========
# We need to know: given a pronoun/determinative, what's the probability
# of each feature being present?

pronoun_feature_probs <- colMeans(feature_matrix[categories == "pronoun", , drop = FALSE])
determ_feature_probs <- colMeans(feature_matrix[categories == "determinative", , drop = FALSE])

# Apply Laplace smoothing to avoid 0/1 probabilities
# This adds one "pseudo-observation" of each outcome
smooth_probabilities <- function(probs, n_observations) {
  (probs * n_observations + 1) / (n_observations + 2)
}

pronoun_feature_probs <- smooth_probabilities(pronoun_feature_probs, 
                                              sum(categories == "pronoun"))
determ_feature_probs <- smooth_probabilities(determ_feature_probs, 
                                            sum(categories == "determinative"))

# ========== Simulation parameters ==========
set.seed(2025)  # For reproducibility

n_simulations <- 500  # Replications per mixture weight
k_neighbors <- 5      # For k-NN analysis

# Test three hypotheses about reciprocal mixture proportions:
# - 35% pronoun (more determinative-like)
# - 50% pronoun (perfectly intermediate)  
# - 65% pronoun (more pronoun-like)
mixture_weights <- c(0.35, 0.50, 0.65)

# ========== Core simulation function ==========
simulate_feature_matrix <- function(pronoun_weight) {
  # Generate synthetic data where reciprocals are a mixture of
  # pronoun and determinative feature probabilities
  
  n_items <- nrow(feature_matrix)
  n_features <- ncol(feature_matrix)
  
  # Initialize probability matrix
  prob_matrix <- matrix(0, n_items, n_features)
  rownames(prob_matrix) <- items
  colnames(prob_matrix) <- colnames(feature_matrix)
  
  # Known pronouns: use pronoun probabilities
  prob_matrix[categories == "pronoun", ] <- 
    matrix(rep(pronoun_feature_probs, each = sum(categories == "pronoun")), 
           ncol = n_features)
  
  # Known determinatives: use determinative probabilities
  prob_matrix[categories == "determinative", ] <- 
    matrix(rep(determ_feature_probs, each = sum(categories == "determinative")), 
           ncol = n_features)
  
  # Reciprocals: weighted mixture
  # P(feature) = w * P(feature|pronoun) + (1-w) * P(feature|determinative)
  reciprocal_probs <- pronoun_weight * pronoun_feature_probs + 
                     (1 - pronoun_weight) * determ_feature_probs
  
  prob_matrix[reciprocals, ] <- 
    matrix(rep(reciprocal_probs, each = length(reciprocals)), 
           ncol = n_features)
  
  # Generate binary features via Bernoulli draws
  simulated <- matrix(rbinom(n_items * n_features, 
                            size = 1, 
                            prob = as.vector(prob_matrix)),
                     nrow = n_items, 
                     ncol = n_features)
  
  rownames(simulated) <- items
  colnames(simulated) <- colnames(feature_matrix)
  
  simulated
}

# ========== Analysis pipeline for one simulation ==========
analyze_simulation <- function(simulated_matrix) {
  # Compute same metrics on simulated data that we computed on real data
  
  distances <- compute_jaccard(simulated_matrix)
  
  # Distance-based pronoun affinity
  affinity_each <- pronoun_affinity(distances, "each_other", 
                                   pronouns, fused_determinatives)
  affinity_one <- pronoun_affinity(distances, "one_another", 
                                  pronouns, fused_determinatives)
  
  # k-NN analysis: what proportion of nearest neighbors are pronouns?
  neighbors_each <- find_nearest(distances, "each_other", k = k_neighbors)
  neighbors_one <- find_nearest(distances, "one_another", k = k_neighbors)
  
  pronoun_share_each <- mean(neighbors_each %in% pronouns)
  pronoun_share_one <- mean(neighbors_one %in% pronouns)
  
  # Supervised classification via ridge regression
  training_items <- !(items %in% reciprocals)
  
  ridge_model <- cv.glmnet(x = simulated_matrix[training_items, ],
                           y = categories[training_items],
                           family = "binomial",
                           alpha = 0,
                           nfolds = 10,
                           type.measure = "deviance")
  
  predicted_probs <- predict(ridge_model,
                            newx = simulated_matrix[items %in% reciprocals, ],
                            s = "lambda.min",
                            type = "response")
  
  # Return all metrics
  tibble(
    delta_each = affinity_each,
    delta_one = affinity_one,
    knn_pronoun_each = pronoun_share_each,
    knn_pronoun_one = pronoun_share_one,
    ridge_prob_each = predicted_probs[match("each_other", reciprocals)],
    ridge_prob_one = predicted_probs[match("one_another", reciprocals)]
  )
}

# Helper for computing quantile-based summaries
summarize_distributions <- function(results_df) {
  results_df %>%
    summarise(across(
      everything(),
      list(mean = mean, 
           q05 = ~quantile(.x, .05),  # 5th percentile
           q50 = median,               # Median
           q95 = ~quantile(.x, .95))   # 95th percentile
    )) %>%
    pivot_longer(cols = everything(),
                names_to = c("metric", ".value"),
                names_pattern = "^(.*)_(mean|q05|q50|q95)$")
}

# Where does empirical value fall in simulated distribution?
compute_percentile <- function(empirical_value, simulated_values) {
  mean(simulated_values <= empirical_value, na.rm = TRUE)
}

# ========== Run simulations for each mixture weight ==========
all_results <- list()
all_summaries <- list()
percentile_results <- list()

for (weight in mixture_weights) {
  
  message(sprintf("\nSimulating with mixture weight = %.2f", weight))
  
  # Run simulations
  simulation_results <- map_dfr(1:n_simulations, 
                               ~analyze_simulation(simulate_feature_matrix(weight)),
                               .id = "replicate")
  simulation_results$weight <- weight
  
  # Create label for file names
  weight_label <- sprintf("w%03d", as.integer(round(weight * 100)))
  
  # Save detailed results
  write.csv(simulation_results, 
           sprintf("out/sim_recovery_metrics_%s.csv", weight_label),
           row.names = FALSE)
  
  # Compute summary statistics
  summary_stats <- simulation_results %>%
    select(-replicate) %>%
    group_by(weight) %>%
    summarize_distributions()
  
  write.csv(summary_stats,
           sprintf("out/sim_recovery_summary_%s.csv", weight_label),
           row.names = FALSE)
  
  # Store for combined output
  all_results[[weight_label]] <- simulation_results
  all_summaries[[weight_label]] <- summary_stats
  
  # Calculate where empirical values fall in simulated distributions
  # This tells us if observed pattern is consistent with this mixture weight
  percentiles <- tibble(
    weight = weight,
    metric = c("ridge_prob_each", "ridge_prob_one", "mean_affinity"),
    empirical = c(empirical_prob_each, 
                 empirical_prob_one,
                 empirical_affinity_mean),
    percentile = c(
      compute_percentile(empirical_prob_each, simulation_results$ridge_prob_each),
      compute_percentile(empirical_prob_one, simulation_results$ridge_prob_one),
      compute_percentile(empirical_affinity_mean, 
                        (simulation_results$delta_each + simulation_results$delta_one) / 2)
    )
  )
  
  percentile_results[[weight_label]] <- percentiles
  
  # Create diagnostic plots
  # These show simulated distributions with empirical values overlaid
  
  plots <- list(
    # Distance-based affinity metrics
    ggplot(simulation_results, aes(delta_each)) + 
      geom_histogram(bins = 40, fill = "steelblue", alpha = 0.7) + 
      labs(title = "Pronoun affinity: each_other",
           x = "Affinity (positive = pronoun-like)",
           y = "Count"),
    
    ggplot(simulation_results, aes(delta_one)) + 
      geom_histogram(bins = 40, fill = "steelblue", alpha = 0.7) + 
      labs(title = "Pronoun affinity: one_another",
           x = "Affinity (positive = pronoun-like)",
           y = "Count"),
    
    ggplot(simulation_results, aes((delta_each + delta_one) / 2)) +
      geom_histogram(bins = 40, fill = "steelblue", alpha = 0.7) +
      geom_vline(xintercept = empirical_affinity_mean, 
                linetype = "dashed", linewidth = 1.2) +
      labs(title = "Mean pronoun affinity (dashed = observed)",
           x = "Affinity (positive = pronoun-like)",
           y = "Count"),
    
    # k-NN pronoun proportions
    ggplot(simulation_results, aes(knn_pronoun_each)) + 
      geom_histogram(bins = 20, fill = "darkgreen", alpha = 0.7) + 
      labs(title = "k-NN pronoun proportion: each_other",
           x = "Proportion of pronoun neighbors",
           y = "Count"),
    
    ggplot(simulation_results, aes(knn_pronoun_one)) + 
      geom_histogram(bins = 20, fill = "darkgreen", alpha = 0.7) + 
      labs(title = "k-NN pronoun proportion: one_another",
           x = "Proportion of pronoun neighbors",
           y = "Count"),
    
    # Ridge regression probabilities
    ggplot(simulation_results, aes(ridge_prob_each)) + 
      geom_histogram(bins = 20, fill = "darkred", alpha = 0.7) +
      geom_vline(xintercept = empirical_prob_each, 
                linetype = "dashed", linewidth = 1.2) +
      labs(title = "Ridge P(pronoun): each_other (dashed = observed)",
           x = "Predicted probability",
           y = "Count"),
    
    ggplot(simulation_results, aes(ridge_prob_one)) + 
      geom_histogram(bins = 20, fill = "darkred", alpha = 0.7) +
      geom_vline(xintercept = empirical_prob_one, 
                linetype = "dashed", linewidth = 1.2) +
      labs(title = "Ridge P(pronoun): one_another (dashed = observed)",
           x = "Predicted probability",
           y = "Count")
  )
  
  # Save plots to file
  png(sprintf("out/sim_recovery_plots_%s.png", weight_label),
      width = 1600, height = 1400, res = 170)
  for (p in plots) print(p)
  dev.off()
}

# ========== Save combined results ==========
combined_results <- bind_rows(all_results)
combined_summaries <- bind_rows(all_summaries)
combined_percentiles <- bind_rows(percentile_results)

write.csv(combined_results, "out/sim_recovery_metrics_all.csv", row.names = FALSE)
write.csv(combined_summaries, "out/sim_recovery_summary_all.csv", row.names = FALSE)
write.csv(combined_percentiles, "out/sim_recovery_percentiles.csv", row.names = FALSE)

# Display key results
cat("\n========== SIMULATION RESULTS ==========\n")
cat("Percentile of empirical values in simulated distributions:\n")
cat("(Values near 0 or 1 suggest data inconsistent with that mixture weight)\n\n")
print(combined_percentiles)
