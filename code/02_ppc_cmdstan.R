# Posterior Predictive Checks: Evaluating model fit through geometric preservation
#
# After fitting a Bayesian model to our feature matrix, we ask: Does the model
# capture the geometric relationships between items? We simulate new data from 
# the fitted model and check whether key structural patterns are preserved.
#
# Two critical tests:
# 1. Procrustes correlation: Do simulated data preserve the overall "shape" of
#    items in semantic space? (Named after the mythical Greek who stretched/cut
#    guests to fit his bed—here we optimally align two configurations)
# 2. k-NN consistency: Do items keep similar neighbors? This is especially 
#    important for reciprocals—if they're truly intermediate, their neighbors
#    should be harder to predict than clear pronouns/determinatives.

suppressPackageStartupMessages({
  library(tidyverse)   # Data manipulation
  library(Matrix)      # Sparse matrices
  library(vegan)       # Procrustes analysis (ecology toolkit with useful geometry)
  library(cmdstanr)    # Interface to Stan probabilistic programming
  library(posterior)   # Processing Bayesian posterior draws
})

set.seed(2025)
dir.create("out", showWarnings = FALSE)

# ========== Check Stan installation ==========
# Stan is a probabilistic programming language for Bayesian inference
# CmdStan is the command-line interface (faster than RStan)

cmdstan_available <- tryCatch({
  version <- try(cmdstanr::cmdstan_version(), silent = TRUE)
  if (inherits(version, "try-error") || is.null(version)) {
    path <- try(cmdstanr::cmdstan_path(), silent = TRUE)
    !(inherits(path, "try-error") || is.null(path)) && dir.exists(path)
  } else {
    TRUE
  }
}, error = function(e) FALSE)

if (!cmdstan_available) {
  stop("CmdStan not installed. Run: cmdstanr::install_cmdstan()")
}

# ========== Load feature matrix ==========
data <- read.csv("matrix_clean.csv", stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(all(c("lemma", "class") %in% names(data)))

items <- data$lemma
categories <- factor(data$class, levels = c("determinative", "pronoun"))

feature_matrix <- as.matrix(data[, setdiff(names(data), c("lemma", "class"))])
storage.mode(feature_matrix) <- "numeric"
feature_matrix[is.na(feature_matrix)] <- 0
rownames(feature_matrix) <- items

n_items <- nrow(feature_matrix)
n_features <- ncol(feature_matrix)

# ========== Feature blocks (optional hierarchical structure) ==========
# Features may be grouped into blocks (morphological, syntactic, semantic, phonological)
# This allows the model to learn that features within blocks may correlate

feature_blocks <- rep(1L, n_features)  # Default: all features in one block

if (file.exists("feature_blocks_by_order.csv")) {
  block_data <- read.csv("feature_blocks_by_order.csv", stringsAsFactors = FALSE)
  names(block_data) <- tolower(names(block_data))
  
  # Match features to their blocks
  block_labels <- factor(
    block_data$block[match(colnames(feature_matrix), block_data$feature)],
    levels = c("morph", "synt", "sem", "phon")
  )
  feature_blocks <- as.integer(block_labels)
  
  # Assign unmatched features to a catch-all block
  if (anyNA(feature_blocks)) {
    max_block <- max(feature_blocks, na.rm = TRUE)
    feature_blocks[is.na(feature_blocks)] <- max_block + 1L
  }
}

n_blocks <- as.integer(max(feature_blocks))

# ========== Prepare data for Stan ==========
# Stan requires "long format": each observation is one item-feature pair
# This allows efficient vectorized computation

data_grid <- expand.grid(item_idx = seq_len(n_items), 
                        feature_idx = seq_len(n_features))

stan_data <- list(
  N = nrow(data_grid),           # Total observations (items × features)
  I = n_items,                    # Number of items
  J = n_features,                 # Number of features  
  B = n_blocks,                   # Number of feature blocks
  
  # Index arrays for long format
  item = as.array(data_grid$item_idx),
  feat = as.array(data_grid$feature_idx),
  block = as.array(feature_blocks[data_grid$feature_idx]),
  
  # Observed data
  y = as.array(as.integer(as.vector(feature_matrix))),
  
  # Item-level covariate: is this item a pronoun? (0/1)
  class_i = as.array(as.integer(categories == "pronoun"))
)

# ========== Bayesian model specification ==========
# We model feature presence as:
# P(feature j present in item i) = logistic(linear predictor)
#
# Linear predictor = 
#   alpha                    # overall baseline
#   + beta_class * isPronoun # pronoun vs determinative effect
#   + u_item[i]             # item-specific deviation
#   + v_feat[j]             # feature-specific deviation  
#   + w_block[b]            # block-level effect
#
# This is a mixed-effects logistic regression with crossed random effects

stan_model_code <- "
data {
  int<lower=1> N;  // Total observations
  int<lower=1> I;  // Number of items
  int<lower=1> J;  // Number of features
  int<lower=1> B;  // Number of blocks
  
  array[N] int<lower=1, upper=I> item;   // Item index for each observation
  array[N] int<lower=1, upper=J> feat;   // Feature index
  array[N] int<lower=1, upper=B> block;  // Block index
  array[N] int<lower=0, upper=1> y;      // Observed: feature present?
  
  array[I] int<lower=0, upper=1> class_i;  // Is item i a pronoun?
}

parameters {
  // Fixed effects
  real alpha;                  // Intercept
  real beta_class;            // Effect of being a pronoun
  
  // Random effects
  vector[I] u_item;           // Item-specific deviations
  vector[J] v_feat;           // Feature-specific deviations
  vector[B] w_block;          // Block-level deviations
  
  // Variance parameters (standard deviations of random effects)
  real<lower=0> sigma_item;   
  real<lower=0> sigma_feat;
  real<lower=0> sigma_block;
}

model {
  // Priors (weakly informative)
  alpha ~ normal(0, 1.5);           // Centered on 0 (50% probability on logit scale)
  beta_class ~ normal(0, 1);        // Moderate effect size expected
  
  // Hierarchical priors for random effects
  u_item ~ normal(0, sigma_item);   // Items vary around their class mean
  v_feat ~ normal(0, sigma_feat);   // Features vary in overall frequency
  w_block ~ normal(0, sigma_block); // Blocks may shift feature probabilities
  
  // Hyperpriors (exponential encourages small variances)
  sigma_item ~ exponential(1);
  sigma_feat ~ exponential(1);
  sigma_block ~ exponential(1);
  
  // Likelihood
  for (n in 1:N) {
    real linear_predictor = alpha 
                          + beta_class * class_i[item[n]]
                          + u_item[item[n]] 
                          + v_feat[feat[n]] 
                          + w_block[block[n]];
    
    y[n] ~ bernoulli_logit(linear_predictor);  // Bernoulli with logit link
  }
}

generated quantities {
  // Posterior predictive: simulate new data from fitted model
  array[N] int y_rep;
  
  for (n in 1:N) {
    real linear_predictor = alpha 
                          + beta_class * class_i[item[n]]
                          + u_item[item[n]] 
                          + v_feat[feat[n]] 
                          + w_block[block[n]];
    
    y_rep[n] = bernoulli_logit_rng(linear_predictor);  // Random generation
  }
}
"

# Write model to temporary file for compilation
temp_model_file <- write_stan_file(stan_model_code)

# ========== Fit the Bayesian model ==========
cat("Compiling Stan model...\n")
model <- cmdstan_model(temp_model_file)

cat("Running MCMC (this may take a few minutes)...\n")
fit <- model$sample(
  data = stan_data,
  seed = 2025,
  chains = 4,              # Run 4 independent Markov chains
  parallel_chains = 4,     # Use parallel processing
  iter_warmup = 500,       # Warm-up iterations (tuning phase)
  iter_sampling = 500,     # Sampling iterations (for inference)
  refresh = 0              # Suppress iteration printing
)

# Save parameter summaries
sink("out/stan_fit_summary.txt")
print(fit$summary(c("alpha", "beta_class", "sigma_item", "sigma_feat", "sigma_block")))
sink()

cat("Model fitting complete.\n")

# ========== Helper functions for geometric analysis ==========

# Compute Jaccard distance for binary matrices
# Jaccard = 1 - (intersection/union) for binary vectors
# Special case: distance between two empty vectors = 0
compute_jaccard_distance <- function(matrix) {
  matrix <- (matrix > 0L) * 1L  # Ensure binary
  n <- nrow(matrix)
  distance_matrix <- matrix(0, n, n)
  
  for (i in seq_len(n - 1)) {
    vec_i <- matrix[i, ]
    for (j in (i + 1):n) {
      vec_j <- matrix[j, ]
      
      both_present <- sum(vec_i & vec_j)      # Intersection
      only_i <- sum(vec_i & (!vec_j))         # In i but not j
      only_j <- sum((!vec_i) & vec_j)         # In j but not i
      
      union_size <- both_present + only_i + only_j
      
      # Handle empty vectors gracefully
      if (union_size == 0) {
        distance <- 0
      } else {
        distance <- 1 - both_present / union_size
      }
      
      distance_matrix[i, j] <- distance_matrix[j, i] <- distance
    }
  }
  
  rownames(distance_matrix) <- rownames(matrix)
  colnames(distance_matrix) <- rownames(matrix)
  stats::as.dist(distance_matrix)
}

# Convert distance object to matrix with labels
as_labeled_matrix <- function(dist_obj) {
  mat <- as.matrix(dist_obj)
  labels <- attr(dist_obj, "Labels")
  if (!is.null(labels)) {
    rownames(mat) <- colnames(mat) <- labels
  }
  mat
}

# Find k nearest neighbors of an item
find_k_nearest <- function(dist_obj, target_item, k = 5) {
  dist_matrix <- as_labeled_matrix(dist_obj)
  distances_from_target <- dist_matrix[target_item, ]
  distances_from_target[target_item] <- Inf  # Exclude self
  
  sorted_neighbors <- names(sort(distances_from_target, decreasing = FALSE))
  sorted_neighbors <- sorted_neighbors[sorted_neighbors != target_item]
  sorted_neighbors[seq_len(min(k, length(sorted_neighbors)))]
}

# Principal Coordinate Analysis (classical multidimensional scaling)
# Projects distance matrix into k-dimensional Euclidean space
perform_pcoa <- function(dist_obj, dimensions = 2) {
  coords <- cmdscale(dist_obj, k = dimensions, add = TRUE, eig = FALSE)
  if (is.list(coords)) coords$points else coords
}

# Procrustes correlation: measures shape similarity between configurations
# After optimal rotation/scaling, how similar are two point clouds?
# Returns correlation-like measure in [0,1], where 1 = identical shapes
compute_procrustes_correlation <- function(dist_obs, dist_sim, dimensions = 2) {
  mat_obs <- as_labeled_matrix(dist_obs)
  mat_sim <- as_labeled_matrix(dist_sim)
  
  # Need valid distances for enough items
  valid_items <- rowSums(!is.finite(mat_obs)) == 0 & 
                 rowSums(!is.finite(mat_sim)) == 0
  
  if (sum(valid_items) < (dimensions + 1)) {
    return(NA_real_)
  }
  
  # Project to low dimensions
  coords_obs <- perform_pcoa(stats::as.dist(mat_obs[valid_items, valid_items]), 
                             dimensions)
  coords_sim <- perform_pcoa(stats::as.dist(mat_sim[valid_items, valid_items]), 
                             dimensions)
  
  if (!is.matrix(coords_obs) || !is.matrix(coords_sim) || 
      anyNA(coords_obs) || anyNA(coords_sim)) {
    return(NA_real_)
  }
  
  # Procrustes alignment with symmetric scaling
  result <- tryCatch({
    proc_fit <- vegan::procrustes(coords_obs, coords_sim, 
                                  scale = TRUE, symmetric = TRUE)
    # Convert sum of squares to correlation-like measure
    correlation <- sqrt(pmin(pmax(1 - proc_fit$ss, 0), 1))
    as.numeric(correlation)
  }, error = function(e) {
    # Fallback: use protest correlation if available
    protest_cor <- try(vegan::protest(coords_obs, coords_sim, 
                                      permutations = 0)$t0, 
                      silent = TRUE)
    if (inherits(protest_cor, "try-error") || !is.finite(protest_cor)) {
      NA_real_
    } else {
      as.numeric(protest_cor)
    }
  })
  
  result
}

# ========== Define anchor items for comparison ==========
# We compare reciprocals to well-established pronouns and determinatives

reciprocals <- intersect(c("each_other", "one_another"), rownames(feature_matrix))
all_pronouns <- rownames(feature_matrix)[categories == "pronoun"]
all_determinatives <- rownames(feature_matrix)[categories == "determinative"]

# Core pronouns (prototypical examples)
anchor_pronouns <- intersect(
  c("he", "she", "it_plain", "I", "me", "you_pron_sing", "you_pron_plur",
    "we_pron", "they_plur", "them_plur", "him", "her_acc", 
    "herself", "himself", "themselves"),
  all_pronouns
)

# If we don't have enough canonical pronouns, use others
if (length(anchor_pronouns) < 8) {
  anchor_pronouns <- head(setdiff(all_pronouns, reciprocals), 10)
}

# Core determinatives
anchor_determinatives <- intersect(
  c("the", "a", "this", "that", "these", "those", "some", "no", "all",
    "more", "most", "many", "few", "less", "least"),
  all_determinatives
)

if (length(anchor_determinatives) < 8) {
  anchor_determinatives <- head(all_determinatives, 10)
}

# ========== Compute observed distances ==========
observed_distances <- compute_jaccard_distance(feature_matrix)

# ========== Posterior predictive checks ==========
# Extract simulated datasets from posterior
cat("Extracting posterior predictive samples...\n")

posterior_draws <- fit$draws("y_rep", format = "matrix")
n_checks <- min(200, nrow(posterior_draws))  # Use up to 200 simulated datasets

# Storage for check statistics
procrustes_values <- numeric(n_checks)
knn_overlap_anchors <- numeric(n_checks)
knn_overlap_reciprocals <- numeric(n_checks)

cat("Computing geometric preservation metrics...\n")

for (sim in seq_len(n_checks)) {
  # Reconstruct feature matrix from posterior draw
  simulated_matrix <- matrix(posterior_draws[sim, ], 
                            nrow = n_items, 
                            ncol = n_features,
                            byrow = FALSE,
                            dimnames = list(rownames(feature_matrix), 
                                          colnames(feature_matrix)))
  
  simulated_distances <- compute_jaccard_distance(simulated_matrix)
  
  # Check 1: Procrustes correlation (overall geometric preservation)
  procrustes_values[sim] <- compute_procrustes_correlation(observed_distances, 
                                                          simulated_distances, 
                                                          dimensions = 2)
  
  # Check 2: k-nearest neighbor overlap
  # For interpretable items, do their neighbors remain similar?
  k <- 5
  all_anchors <- c(anchor_pronouns, anchor_determinatives, reciprocals)
  
  # Get neighbors in observed and simulated data
  neighbors_observed <- setNames(
    lapply(all_anchors, function(item) {
      find_k_nearest(observed_distances, item, k)
    }),
    all_anchors
  )
  
  neighbors_simulated <- setNames(
    lapply(all_anchors, function(item) {
      find_k_nearest(simulated_distances, item, k)
    }),
    all_anchors
  )
  
  # Jaccard overlap between neighbor sets
  compute_jaccard_overlap <- function(set1, set2) {
    length(intersect(set1, set2)) / length(union(set1, set2))
  }
  
  # Overlap for clear anchors (should be high if model fits well)
  anchor_items <- c(anchor_pronouns, anchor_determinatives)
  anchor_overlaps <- mapply(compute_jaccard_overlap,
                           neighbors_observed[anchor_items],
                           neighbors_simulated[anchor_items])
  knn_overlap_anchors[sim] <- mean(anchor_overlaps, na.rm = TRUE)
  
  # Overlap for reciprocals (may be lower if truly intermediate)
  if (length(reciprocals) > 0) {
    reciprocal_overlaps <- mapply(compute_jaccard_overlap,
                                 neighbors_observed[reciprocals],
                                 neighbors_simulated[reciprocals])
    knn_overlap_reciprocals[sim] <- mean(reciprocal_overlaps, na.rm = TRUE)
  } else {
    knn_overlap_reciprocals[sim] <- NA_real_
  }
}

# ========== Save results ==========
cat("Saving posterior predictive check results...\n")

# Raw values for each simulation
write.csv(
  tibble(simulation = 1:n_checks, 
         procrustes_correlation = procrustes_values),
  "out/ppc_procrustes.csv", 
  row.names = FALSE
)

write.csv(
  tibble(simulation = 1:n_checks,
         knn_overlap_anchors = knn_overlap_anchors,
         knn_overlap_reciprocals = knn_overlap_reciprocals),
  "out/ppc_knn_overlap.csv", 
  row.names = FALSE
)

# Summary statistics (for paper appendix)
summary_stats <- tibble(
  metric = c("procrustes_correlation", 
            "knn_overlap_anchors", 
            "knn_overlap_reciprocals", 
            "knn_overlap_difference"),
  
  q05 = c(quantile(procrustes_values, .05, na.rm = TRUE),
         quantile(knn_overlap_anchors, .05, na.rm = TRUE),
         quantile(knn_overlap_reciprocals, .05, na.rm = TRUE),
         quantile(knn_overlap_anchors - knn_overlap_reciprocals, .05, na.rm = TRUE)),
  
  median = c(median(procrustes_values, na.rm = TRUE),
            median(knn_overlap_anchors, na.rm = TRUE),
            median(knn_overlap_reciprocals, na.rm = TRUE),
            median(knn_overlap_anchors - knn_overlap_reciprocals, na.rm = TRUE)),
  
  q95 = c(quantile(procrustes_values, .95, na.rm = TRUE),
         quantile(knn_overlap_anchors, .95, na.rm = TRUE),
         quantile(knn_overlap_reciprocals, .95, na.rm = TRUE),
         quantile(knn_overlap_anchors - knn_overlap_reciprocals, .95, na.rm = TRUE))
)

write.csv(summary_stats, "out/ppc_summary.csv", row.names = FALSE)

# Key finding: Do anchors have more stable neighborhoods than reciprocals?
prob_anchors_more_stable <- mean(knn_overlap_anchors > knn_overlap_reciprocals, 
                                 na.rm = TRUE)

writeLines(
  sprintf("Posterior probability that anchor items have more stable neighborhoods: %.3f",
          prob_anchors_more_stable),
  "out/ppc_summary.txt"
)

# ========== Diagnostic plots ==========
cat("Creating diagnostic plots...\n")

# Plot 1: Procrustes correlation distribution
png("out/ppc_procrustes_hist.png", width = 900, height = 600, res = 140)
finite_procrustes <- procrustes_values[is.finite(procrustes_values)]

if (length(finite_procrustes) >= 5) {
  hist(finite_procrustes, 
       breaks = 30,
       main = "Geometric preservation: Procrustes correlation",
       xlab = "Correlation (1 = perfect preservation)",
       col = "lightblue")
  abline(v = median(finite_procrustes), lty = 2, lwd = 2)
  legend("topleft", 
         legend = sprintf("Median = %.3f", median(finite_procrustes)),
         bty = "n")
} else {
  plot.new()
  title(main = "Geometric preservation: Procrustes correlation")
  mtext("Insufficient valid values; check model convergence", side = 3, line = 0.5)
}
dev.off()

# Plot 2: k-NN overlap for anchor items
png("out/ppc_knn_overlap_hist.png", width = 900, height = 600, res = 140)
finite_anchor_overlap <- knn_overlap_anchors[is.finite(knn_overlap_anchors)]

hist(finite_anchor_overlap,
     breaks = 30,
     main = "Neighborhood stability: Anchor items",
     xlab = "Jaccard overlap of k-NN sets",
     col = "lightgreen")
abline(v = median(finite_anchor_overlap), lty = 2, lwd = 2)
legend("topleft",
       legend = sprintf("Median = %.3f", median(finite_anchor_overlap)),
       bty = "n")
dev.off()

# Plot 3: Difference in stability (anchors vs reciprocals)
png("out/ppc_knn_diff_hist.png", width = 900, height = 600, res = 140)
stability_difference <- (knn_overlap_anchors - knn_overlap_reciprocals)
finite_difference <- stability_difference[is.finite(stability_difference)]

hist(finite_difference,
     breaks = 30,
     main = "Relative stability: Anchors minus reciprocals",
     xlab = "Difference in k-NN overlap (positive = anchors more stable)",
     col = "coral")
abline(v = median(finite_difference), lty = 2, lwd = 2)
abline(v = 0, lty = 3, lwd = 1)
legend("topleft",
       legend = c(sprintf("Median = %.3f", median(finite_difference)),
                 sprintf("P(diff > 0) = %.3f", prob_anchors_more_stable)),
       bty = "n")
dev.off()

cat("\nPosterior predictive checks complete. Results saved to out/\n")
