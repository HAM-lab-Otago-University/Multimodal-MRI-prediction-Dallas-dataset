# 0. setup

library(tidyverse)
library(lme4)
library(lmerTest)
library(sjPlot)
library(r2mlm)
library(glmm.hp)
library(purrr)

# 1. raw data
dataset_LMM_exper <- readr::read_csv("LMM_dataset.csv")


# ICC
library(stringr)

# prepare data for ICC of observed g
dat_icc_g <- dataset_LMM_exper %>%
  select(participant_id, wave, g_obs) %>%
  drop_na(g_obs) %>%
  mutate(
    participant_id = str_remove(participant_id, "sub-") %>% as_factor()
  ) %>%
  group_by(participant_id) %>%
  filter(n() >= 2) %>%   # keep only people with at least 2 waves
  ungroup()

# null random intercept model
mod_icc_g <- lmer(
  g_obs ~ 1 + (1 | participant_id),
  data = dat_icc_g,
  REML = TRUE
)

vc <- as.data.frame(VarCorr(mod_icc_g))
tau00  <- vc$vcov[vc$grp == "participant_id"]  # between person variance
sigma2 <- vc$vcov[vc$grp == "Residual"]        # within person variance

ICC_g_obs <- tau00 / (tau00 + sigma2)
# ICC_g_obs = 0.8815911
# The intraclass correlation coefficient for the cognitive factor scores was 0.88, 
# indicating that approximately 88 percent of the variance in observed g was 
# between-individuals and 12 percent was within-individuals over time.

# performance check
library(performance)

icc_perf <- performance::icc(mod_icc_g)
icc_perf


# 2. helper to prepare a dataset
prepare_LMM <- function(data, pred_var) {
  data %>%
    dplyr::select(participant_id, AgeMRI, wave, g_obs, {{ pred_var }}, fold, Sex) %>%
    tidyr::drop_na({{ pred_var }}) %>%
    dplyr::mutate(
      participant_id = stringr::str_remove(participant_id, "sub-") %>%
        forcats::as_factor(),
      fold           = forcats::as_factor(fold),
      Sex            = forcats::as_factor(Sex),
      # changed min to mean
      AgeMRI0        = AgeMRI - mean(AgeMRI, na.rm = TRUE)
    ) %>%
    dplyr::group_by(participant_id) %>%
    dplyr::mutate(
      count_wave   = dplyr::n(),
      AgeMRI0_mean = mean(AgeMRI0, na.rm = TRUE),
      AgeMRI0_dev  = AgeMRI0 - AgeMRI0_mean,
      AgeMRI0_prod = AgeMRI0_dev * AgeMRI0_mean
    ) %>%
    dplyr::ungroup() %>%
    dplyr::filter(count_wave >= 2) %>%
    dplyr::mutate(
      g_obs_z  = as.double(scale(g_obs)),
      g_pred_z = as.double(scale({{ pred_var }}))
    ) %>%
    dplyr::group_by(participant_id) %>%
    dplyr::mutate(
      g_obs_z_mean  = mean(g_obs_z,  na.rm = TRUE),
      g_pred_z_mean = mean(g_pred_z, na.rm = TRUE)
    ) %>%
    dplyr::ungroup() %>%
    dplyr::mutate(
      g_obs_z_dev  = g_obs_z  - g_obs_z_mean,
      g_pred_z_dev = g_pred_z - g_pred_z_mean
    )
}

# 3. list of predictors
predictor_cols <- c(
  "MRI_CorticalThickness", "MRI_GMVolume", "MRI_SurfaceArea",
  "MRI_SubcorticalVolume", "MRI_GlobalVariables",
  "connectivity_resting_state", "connectivity_task_scenes",
  "connectivity_task_words", "fMRI_scenes-all_imag",
  "fMRI_scenes-remembering", "fMRI_words-difficulty", "fMRI_words-task",
  "ASL_HCP_all_cbf", "ASL_HCP_gm_cbf", "ASL_HCP_wm_cbf",
  "ASL_Tian_all_cbf", "ASL_Tian_gm_cbf", "ASL_Tian_wm_cbf",
  "ASL_Glasser_wm_cbf", "ASL_Glasser_gm_cbf", "ASL_Glasser_all_cbf",
  "DTI_FA", "DTI_length", "DTI_MD", "DTI_slCount", "DTI_MLength_156p",
  "DTI_MLength_256p", "DTI_MLength_456p", "DTI_MLength_Gordon",
  "DTI_InvNodeVol_156p", "DTI_InvNodeVol_256p", "DTI_InvNodeVol_456p",
  "DTI_InvNodeVol_Gordon", "DTI_SIFT_156p", "DTI_SIFT_256p",
  "DTI_SIFT_456p", "DTI_SIFT_Gordon", "g_pred_stack_MRI", "g_pred_stack_connec",
  "g_pred_stack_fMRI", "g_pred_stack_ASL", "g_pred_stack_DTI",
  "g_pred_stack_combined"
)

# 4. build and store prepared data frames
dfs <- imap(predictor_cols, function(col, idx) {
  df <- prepare_LMM(dataset_LMM_exper, !!sym(col))
  assign(col, df, envir = .GlobalEnv)
  df
}) %>% set_names(predictor_cols)


icc_results <- imap_dfr(dfs, function(dat, df_name) {
  
  # Skip data frames that do not have the needed columns
  if (!all(c("participant_id", "g_pred_z") %in% names(dat))) {
    return(tibble(
      dataset      = df_name,
      ICC_adjusted = NA_real_
    ))
  }
  
  # Null random intercept model
  mod_icc_g <- suppressWarnings(
    lmer(
      g_pred_z ~ 1 + (1 | participant_id),
      data = dat,
      REML = TRUE
    )
  )
  
  # Compute ICC
  icc_val <- tryCatch({
    icc_obj <- suppressWarnings(performance::icc(mod_icc_g))
    
    if (is.numeric(icc_obj)) {
      # covers cases like icc_obj == NA or numeric vector
      as.numeric(icc_obj[1])
    } else if (is.data.frame(icc_obj) && "ICC_adjusted" %in% names(icc_obj)) {
      as.numeric(icc_obj$ICC_adjusted[1])
    } else if (is.list(icc_obj) && !is.null(icc_obj$ICC_adjusted)) {
      as.numeric(icc_obj$ICC_adjusted[1])
    } else {
      NA_real_
    }
  },
  error = function(e) NA_real_
  )
  
  tibble(
    dataset      = df_name,
    ICC_adjusted = icc_val
  )
})

icc_results

dir.create("stats_age", showWarnings = TRUE)

write.csv(icc_results, "stats_age/icc_results.csv", row.names = FALSE)

# Age models comparison
model_age_specs <- list(
  age_model_1 = g_obs_z ~ AgeMRI0_dev + AgeMRI0_mean + (1 | participant_id),
  age_model_2 = g_obs_z ~ AgeMRI0_dev * AgeMRI0_mean + (1 | participant_id)
)


#  fit age models on g_pred_stack_combined
age_models <- purrr::map(
  model_age_specs,
  ~ lmer(.x, data = g_pred_stack_combined, REML = FALSE)
)


anova(age_models$age_model_1,age_models$age_model_2)

# 2. Calculate the mean and standard deviation of the moderator
mod_mean <- mean(g_pred_stack_combined$AgeMRI0_mean)
mod_sd <- sd(g_pred_stack_combined$AgeMRI0_mean)

library(interactions)

interact_plot(
  model = age_models[["age_model_2"]],
  pred  = AgeMRI0_dev,
  modx  = AgeMRI0_mean,
  # Define the specific values for the moderator (+/- 2 SD)
  modx.values = c(mod_mean - 2 * mod_sd, mod_mean, mod_mean + 2 * mod_sd),
  # Optional: Update labels to reflect 2 SD
  modx.labels = c("-2 SD", "Mean", "+2 SD"),
  #modx.values = "terciles",
  #modx.values = modx_vals,
  interval = TRUE
)

interact_plot(
  model = age_models[["age_model_2"]],
  pred  = AgeMRI0_dev,
  modx  = AgeMRI0_mean,
  # Define the specific values for the moderator (+/- 2 SD)
  modx.values = c(min(g_pred_stack_combined$AgeMRI0_mean) , mod_mean, max(g_pred_stack_combined$AgeMRI0_mean)),
  # Optional: Update labels to reflect 2 SD
  modx.labels = c("min", "Mean", "max"),
  #modx.values = "terciles",
  #modx.values = modx_vals,
  interval = TRUE
)


library(dplyr)
library(ggplot2)
library(lme4)


# figure version 3

m <- age_models[["age_model_2"]]

df <- g_pred_stack_combined %>%
  mutate(
    pred_ind = predict(m, newdata = ., re.form = NULL)
  )

# 6 quantiles of the
#    continuous moderator distribution (1th, 25rd, 50st, 75th, 99th percentiles).
mod_vals <- as.numeric(quantile(df$AgeMRI0_mean, probs = c(.01,.25,.50,.75,.99), na.rm = TRUE))
1
grid <- tidyr::expand_grid(
  AgeMRI0_dev  = seq(min(df$AgeMRI0_dev, na.rm = TRUE),
                     max(df$AgeMRI0_dev, na.rm = TRUE),
                     length.out = 200),
  AgeMRI0_mean = mod_vals
) %>%
  mutate(
    pred_proto = predict(m, newdata = ., re.form = NA),
    mod_id     = factor(AgeMRI0_mean, levels = mod_vals)
  )

p <- ggplot(df, aes(x = AgeMRI0_dev)) +
  geom_line(aes(y = pred_ind, group = participant_id, colour = AgeMRI0_mean), alpha = 0.2) +
  geom_line(data = grid,
            aes(y = pred_proto, group = mod_id, colour = AgeMRI0_mean),
            linewidth = 1.4) +
  scale_colour_gradient(name = "AgeMRI0_mean") +
  labs(x = "AgeMRI0_dev", y = "Predicted outcome")

ggsave(
  filename = "age_inter_model.svg",
  plot = p,
  device = svglite::svglite,
  width = 8,
  height = 2,
  units = "in"
)

dir.create("tables_combined_age_interact", showWarnings = TRUE)

library(xml2)
library(rvest)
library(writexl)
library(purrr)

tab <- sjPlot::tab_model(
  age_models$age_model_1,
  age_models$age_model_2,
  digits      = 4,
  p.style     = "numeric",
  show.ci     = FALSE,
  show.se     = TRUE,
  show.df     = TRUE,
  show.re.var = TRUE,
  show.aic    = TRUE,
  show.dev    = TRUE,
  dv.labels   = c("Age model main effects",
                  "Age model interaction effects"),
  file        = NULL,
  use.viewer  = FALSE
)

html_file <- file.path("tables_combined_age_interact", "age_models_2models.html")
writeLines(tab$page.complete, html_file, useBytes = TRUE)

table_node <- read_html(html_file) |>
  html_element("table") |>
  html_table(fill = TRUE)

# --- save CSV
csv_file <- file.path("tables_combined_age_interact", "age_models_2models.csv")
write.csv(table_node, csv_file, row.names = FALSE)

# --- save XLSX
xlsx_file <- file.path("tables_combined_age_interact", "age_models_2models.xlsx")
write_xlsx(table_node, xlsx_file)



# 5. model specifications

model_specs <- list(
  age_model = g_obs_z ~ AgeMRI0_dev + AgeMRI0_mean + AgeMRI0_prod + (1 | participant_id),
  r_int     = g_obs_z ~ g_pred_z_dev + g_pred_z_mean + (1 | participant_id),
  r_int_age = g_obs_z ~ g_pred_z_dev + g_pred_z_mean + AgeMRI0_dev + AgeMRI0_mean + AgeMRI0_prod + (1 | participant_id)
)





# 6. fit all models
all_models <- imap(dfs, function(dat, pred_name) {
  map(model_specs, ~ lmer(.x, data = dat, REML = FALSE))
})


# save estimates and standard errors from the neuroimaging only model
summary_neuro <- lapply(names(all_models), function(pred) {
  coef_df <- as.data.frame(summary(all_models[[pred]][["r_int"]])$coefficients)
  data.frame(
    predictor      = pred,
    estimate_dev   = coef_df["g_pred_z_dev", "Estimate"],
    error_dev      = coef_df["g_pred_z_dev", "Std. Error"],
    estimate_mean  = coef_df["g_pred_z_mean", "Estimate"],
    error_mean     = coef_df["g_pred_z_mean", "Std. Error"],
    stringsAsFactors = FALSE
  )
})
neuro_est <- bind_rows(summary_neuro)
print(neuro_est)
# 

# 7. combined HTML tables
#dir.create("tables_combined_age_interact", showWarnings = TRUE)

library(xml2)
library(rvest)
library(writexl)   # new

imap(all_models, function(model_list, pred_name) {

  if (any(vapply(model_list, is.null, logical(1)))) return(invisible())

  tab <- sjPlot::tab_model(
    model_list$age_model,
    model_list$r_int,
    model_list$r_int_age,
    digits      = 4,
    p.style     = "numeric",
    show.ci     = FALSE,
    show.se     = TRUE,
    show.df     = TRUE,
    show.re.var = TRUE,
    show.aic    = TRUE,
    show.dev    = TRUE,
    dv.labels   = c("Age only model",
                    "Neuroimaging only model",
                    "Age + Neuroimaging model"),
    file        = NULL,
    use.viewer  = FALSE
  )

  html_file <- file.path("tables_combined_age_interact",
                         paste0(pred_name, "_3models.html"))
  writeLines(tab$page.complete, html_file, useBytes = TRUE)

  # --- parse HTML into a data frame
  table_node <- read_html(html_file) |>
    html_element("table") |>
    html_table(fill = TRUE)

  # --- save CSV
  csv_file <- file.path("tables_combined_age_interact",
                        paste0(pred_name, "_3models.csv"))
  write.csv(table_node, csv_file, row.names = FALSE)

  # --- save XLSX
  xlsx_file <- file.path("tables_combined_age_interact",
                         paste0(pred_name, "_3models.xlsx"))
  write_xlsx(table_node, xlsx_file)
})


# ---------- 8.  variance & commonality stats --------------------------------
dir.create("stats_age_interact", showWarnings = FALSE)

safe_r2 <- purrr::safely(r2mlm::r2mlm)

safe_hp <- purrr::safely(function(mod) {
  df <- model.frame(mod)                       # recover the data
  refit <- lme4::lmer(formula(mod),            # refit IDENTICALLY
                      data  = df,
                      REML  = FALSE,
                      control = lme4::lmerControl(calc.derivs = FALSE))
  glmm.hp::glmm.hp(refit,
                   type        = "adjR2",
                   commonality = TRUE)
})

# ------------------------------------------------------------------
#  compute extra statistics
# ------------------------------------------------------------------
extra_stats <- imap(all_models, function(model_list, pred_name) {
  list(
    r2_r_int    = safe_r2(model_list$r_int)$result,
    commonality = safe_hp(model_list$r_int_age)$result   
  )
})

extra_stats$`g_pred_stack_MRI`$commonality



str(extra_stats, max.level = 1)
length(extra_stats)



library(tidyverse)
#------------------------------------------------------------------
# Pull summary table for decomposition analysis -------------------
#------------------------------------------------------------------
r2_long <- imap_dfr(extra_stats, function(res, pred_name) {
  mat <- res$r2_r_int$R2s
  if (is.null(mat)) return(NULL)
  
  # Convert from noquote-matrix to a clean numeric matrix
  mat <- matrix(as.numeric(mat), nrow = nrow(mat),
                dimnames = dimnames(mat))
  
  # Coerce to data frame with safe column names
  df <- as.data.frame(mat)
  names(df) <- c("total", "within", "between")[seq_len(ncol(df))]
  
  df %>%
    rownames_to_column("component") %>%
    pivot_longer(
      cols = c("total", "within", "between"),
      names_to = "level",
      values_to = "value"
    ) %>%
    mutate(predictor = pred_name, .before = 1)
})
readr::write_csv(r2_long, "stats_age_interact/R2_decomposition_long.csv")


r2_total_wide <- r2_long %>%
  filter(level == "total") %>%
  select(-level) %>%
  pivot_wider(names_from = component,
              values_from = value)

readr::write_csv(r2_total_wide, "stats_age_interact/R2_decomposition_total.csv")


# Pull summary table for within and between decomposition
summary_decomp <- imap_dfr(extra_stats, function(res, predictor) {
  mat <- res$r2_r_int$Decompositions
  # skip if missing
  if (is.null(mat)) return(NULL)
  
  # coerce to a numeric matrix (preserving row- and colnames)
  num_mat <- matrix(
    as.numeric(mat),
    nrow = nrow(mat),
    ncol = ncol(mat),
    dimnames = dimnames(mat)
  )
  
  # only proceed if we have both within and between
  if (!all(c("within", "between") %in% colnames(num_mat))) {
    return(NULL)
  }
  
  # build a tibble, extract the two cols, tag predictor
  as_tibble(num_mat, rownames = "component") %>%
    select(component, within, between) %>%
    mutate(predictor = predictor) %>%
    select(predictor, everything())
})

print(summary_decomp)
readr::write_csv(summary_decomp, "stats_age_interact/R2_r_int_decompositions.csv")

# within-only wide
within_wide <- summary_decomp %>%
  select(predictor, component, within) %>%
  pivot_wider(
    names_from  = component,
    values_from = within
  )
readr::write_csv(within_wide, "stats_age_interact/within_decomp_wide.csv")


# between-only wide
between_wide <- summary_decomp %>%
  select(predictor, component, between) %>%
  pivot_wider(
    names_from  = component,
    values_from = between
  )
readr::write_csv(between_wide, "stats_age_interact/between_decomp_wide.csv")


#------------------------------------------------------------------
# Pull summary table for commonality analysis ---------------------
#------------------------------------------------------------------

commonality_long <- imap_dfr(extra_stats, function(x, pred) {
  ca <- x$commonality$commonality.analysis
  
  df <- as.data.frame(ca, check.names = FALSE) %>%
    rownames_to_column("term") %>%
    as_tibble() %>%
    mutate(
      predictor = pred,
      term = trimws(term)
    )
  
  # pick the percent column (whatever it is called) as "Percent"
  pct_col <- setdiff(names(df), c("predictor", "term", "Fractions"))[1]
  df %>%
    transmute(
      predictor,
      term,
      Fractions = as.numeric(Fractions),
      Percent   = as.numeric(.data[[pct_col]])
    )
})

fractions_wide <- commonality_long %>%
  select(predictor, term, Fractions) %>%
  pivot_wider(names_from = term, values_from = Fractions)

percent_wide <- commonality_long %>%
  select(predictor, term, Percent) %>%
  pivot_wider(names_from = term, values_from = Percent)
dir.create("stats_age_interact", showWarnings = FALSE, recursive = TRUE)

write_csv(fractions_wide, "stats_age_interact/commonality_fractions.csv")
write_csv(percent_wide,   "stats_age_interact/commonality_percent.csv")



#------------------------------------------------------------------
# Fix negative percentage -----------------------------------------
# In commonality analysis, negative values can occur due to sampling noise or multicollinearity 
#------------------------------------------------------------------


# Get Total fractions per predictor and fail loudly if missing
totals <- commonality_long %>%
  group_by(predictor) %>%
  summarise(total_frac = Fractions[term == "Total"][1], .groups = "drop")

missing_total <- totals %>%
  filter(is.na(total_frac)) %>%
  pull(predictor)

if (length(missing_total) > 0) {
  stop(
    "Missing 'Total' row for these predictors: ",
    paste(missing_total, collapse = ", ")
  )
}

# Clamp negatives then rescale within each predictor
commonality_long_fixed <- commonality_long %>%
  left_join(totals, by = "predictor") %>%
  group_by(predictor) %>%
  mutate(
    Fractions_fix = ifelse(term == "Total", total_frac, pmax(Fractions, 0)),
    Percent_fix   = ifelse(term == "Total", 100,       pmax(Percent,   0)),
    
    frac_sum = sum(Fractions_fix[term != "Total"], na.rm = TRUE),
    Fractions_fix = ifelse(
      term == "Total",
      total_frac,
      ifelse(frac_sum == 0, 0, Fractions_fix * total_frac / frac_sum)
    ),
    
    pct_sum = sum(Percent_fix[term != "Total"], na.rm = TRUE),
    Percent_fix = ifelse(
      term == "Total",
      100,
      ifelse(pct_sum == 0, 0, Percent_fix * 100 / pct_sum)
    )
  ) %>%
  ungroup() %>%
  select(predictor, term, Fractions_fix, Percent_fix)

commonality_long_fixed <- commonality_long_fixed %>%
  mutate(
    Fractions_fix = round(Fractions_fix * 100, 2),
    Percent_fix   = round(Percent_fix, 2)
  )

# Wide tables and save
fractions_wide_fixed <- commonality_long_fixed %>%
  select(predictor, term, Fractions_fix) %>%
  pivot_wider(names_from = term, values_from = Fractions_fix)

percent_wide_fixed <- commonality_long_fixed %>%
  select(predictor, term, Percent_fix) %>%
  pivot_wider(names_from = term, values_from = Percent_fix)

write_csv(fractions_wide_fixed, "stats_age_interact/commonality_fractions_fixed.csv")
write_csv(percent_wide_fixed,   "stats_age_interact/commonality_percent_fixed.csv")


#============================================================================
#------- Visualise results --------------------------------------------------
#============================================================================

#---------------------------------------------------------------------------- 
# Plot Decomposition
#----------------------------------------------------------------------------

# 1. Prepare total-level components and reshape -----------------------------
r2_total <- r2_long %>%
  filter(level == "total", component %in% c("f1", "f2", "v", "m", "fvm", "f")) %>%
  pivot_wider(names_from = component, values_from = value) %>%
  mutate(resid = 1 - fvm)

# 2. Sort predictor levels by f (combined f1+f2) (highest on top) -----------
predictor_order <- r2_total %>%
  arrange(f) %>%
  pull(predictor)

# 3. Reshape for stacked bar plotting ---------------------------------------
r2_plot_data <- r2_total %>%
  select(predictor, f2, f1, m, v, resid) %>%  # stacking order: bottom to top
  pivot_longer(cols = -predictor, names_to = "component", values_to = "value") %>%
  mutate(
    component = factor(component, levels = c("resid", "v", "m", "f1", "f2")),
    predictor = factor(predictor, levels = predictor_order)
  )


library(scales)
# 3.5 Additional bit: Forest plot ---------------------------------------
# add CI bounds and sort
df_long_sorted <- bind_rows(
  neuro_est %>% 
    transmute(
      predictor,
      metric = "dev",
      est    = estimate_dev,
      low    = estimate_dev  - 1.96 * error_dev,
      high   = estimate_dev  + 1.96 * error_dev
    ),
  neuro_est %>% 
    transmute(
      predictor,
      metric = "mean",
      est    = estimate_mean,
      low    = estimate_mean - 1.96 * error_mean,
      high   = estimate_mean + 1.96 * error_mean
    )
) %>%
  mutate(
    predictor = factor(predictor, levels = predictor_order),
    metric    = factor(metric, levels = c("dev", "mean"))
  )

# 3. plot
forest <- ggplot(df_long_sorted, aes(
  y    = predictor,
  x    = est,
  xmin = low,
  xmax = high,
  colour = metric
)) +
  geom_pointrange(position = position_dodge(width = 0.6)) +
  # ---- add the value labels -----------------------------------------------
  geom_text(
    aes(label = scales::number(est, accuracy = 0.01)),         # 2 d.p.
    position   = position_dodge(width = 0.6),
    hjust      = -0.3,
    vjust      = 0.5,
    size       = 5,
    show.legend = FALSE
  ) +

  geom_vline(xintercept = 0, linetype = "dashed") +
  scale_colour_manual(
    name   = "Betas:",
    values = c(dev  = "#E15759",
               mean = "#76B7B2"),
    labels = c(dev  = "Within-person",
               mean = "Between-person")
  ) +
  labs(
    title = "Beta-estimates", 
    x = "Estimates (z-scored)",
    y = NULL
  ) +
  theme_minimal() +
  theme(
    panel.grid.major.y = element_blank(),
    axis.text.y         = element_text(size = 8),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    plot.title      = element_text(hjust = 0.5)
  )

ggsave("stats/model_estimates.png", plot = forest, width = 15, height = 10, dpi = 300, bg = "white")


# 4. Calculate label positions ----------------------------------------------
label_positions <- r2_plot_data %>%
  group_by(predictor) %>%
  mutate(cum_value = cumsum(value),
         label_pos = cum_value - value) %>%  # align to left side
  ungroup() %>%
  filter(component %in% c("f1", "f2"))

# 5. Plot --------------------------------------------------------------------
decomp_plot <- ggplot(r2_plot_data, aes(x = predictor, y = value, fill = component)) +
  geom_col(position = "stack") +
  geom_text(
    data = label_positions,
    aes(y = label_pos, label = scales::percent(value, accuracy = 0.1)),
    position = position_nudge(y = 0.01),  # slight horizontal padding
    size = 5,
    color = "black",
    hjust = 0  # left alignment
  ) +
  coord_flip() +
  scale_fill_manual(
    values = c(
      f2    = "#80B1D3",
      f1    = "#FB8072",
      m     = "#8DD3C7",
      resid = "#D9D9D9"
    ),
    labels = c(
      f2    = "Fixed (between-person)",
      f1    = "Fixed (within-person)",
      m     = "Random intercept",
      resid = "Residuals"
    )
  ) +
  labs(
    title = "Total variance",
    x = "Predictors",
    y = " ",
    fill = "Components: "
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.y   = element_text(size = 18),
    axis.title.y  = element_text(size = 20),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    plot.title      = element_text(hjust = 0.5)
  )

ggsave("stats/variance_decomposition.png", plot = decomp_plot, width = 15, height = 10, dpi = 300, bg = "white")

# 1. within-person and between plots -----------------------------------------------

custom_cols <- c(
  "fixed, within"  = "#FB8072",
  "mean variation" = "#8DD3C7",
  "sigma2"         = "#D9D9D9",
  "fixed, between" = "#80B1D3"
)

custom_labels <- c(
  "fixed, within"  = "Fixed effect (within-person)",
  "mean variation" = "Random intercept",
  "sigma2"         = "Residuals",
  "fixed, between" = "Fixed effect (between-person)"
)

within_long <- within_wide %>%
  mutate(predictor = factor(predictor, levels = predictor_order)) %>%
  pivot_longer(
    cols      = -predictor,
    names_to  = "component",
    values_to = "value"
  ) %>%
  filter(!is.na(value)) %>%
  filter(component != "slope variation") %>%           # drop slopes
  mutate(
    component = factor(
      component,
      levels = c("sigma2", "fixed, within")            # order in stack
    )
  )

# label positions for the fixed within bar only
label_positions_within <- within_long %>%
  filter(component == "fixed, within") %>%
  mutate(
    label_x = 0,
    hjust   = 1,
    nudge   = 0
  )

within_plot <- ggplot(within_long, aes(x = predictor, y = value, fill = component)) +
  geom_col() +
  geom_text(
    data = label_positions_within,
    aes(y = label_x, label = scales::percent(value, accuracy = 0.1), hjust = hjust),
    nudge_y = label_positions_within$nudge,
    size = 5,
    colour = "black"
  ) +
  coord_flip() +
  scale_fill_manual(values = custom_cols, labels = custom_labels, name = "Component") +
  scale_y_continuous(expand = expansion(add = c(0.05, 0.05))) +
  labs(title = "Within-person", x = "Predictor", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom", plot.title = element_text(hjust = 0.5))

print(within_plot)


# 2. between-person plot -----------------------------------------------
between_long <- between_wide %>%
  mutate(predictor = factor(predictor, levels = predictor_order)) %>%
  pivot_longer(
    cols      = -predictor,
    names_to  = "component",
    values_to = "value"
  ) %>%
  filter(!is.na(value))

between_long <- between_long %>%
  mutate(
    component = factor(
      component,
      levels = c("mean variation", "fixed, between")
    )
  )

# compute label position
label_positions_between <- between_long %>%
  group_by(predictor) %>%
  mutate(cum_value = cumsum(value)) %>%
  ungroup() %>%
  filter(component %in% c("fixed, between", "mean variation")) %>%
  mutate(
    # fixed starts at 0, mean starts at cum_value
    label_pos = if_else(component == "fixed, between", 0, cum_value),
    # left align fixed, right align mean
    hjust     = if_else(component == "fixed, between", 0, 1)
  )

# plot with geom_text
between_plot <- ggplot(between_long, aes(x = predictor, y = value, fill = component)) +
  geom_col() +
  geom_text(
    data = label_positions_between,
    aes(
      y     = label_pos,
      label = scales::percent(value, accuracy = 0.1),
      hjust = hjust
    ),
    size  = 5,
    color = "black"
  ) +
  coord_flip() +
  scale_fill_manual(
    values = custom_cols,
    labels = custom_labels,
    name   = "Component"
  ) +
  labs(
    title = "Between-person",
    x     = "Predictor",
    y     = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom",
    plot.title      = element_text(hjust = 0.5)
    )

print(between_plot)


library(patchwork)

total_plot <- decomp_plot 

# 2. within‐person 
within_clean <- within_plot +
  guides(fill = "none") +
  theme(
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.title.y = element_blank()
  )

# 3. between‐person 
between_clean <- between_plot +
  guides(fill = "none") +
  theme(
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.title.y = element_blank()
  )

forest_clean <- forest +
  theme(
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.title.y = element_blank(),
    plot.margin  = unit(c(5, 15, 5, 5), "pt")  # left margin to match others
  )

# add space between plots
decomp_plot <- decomp_plot +
  coord_flip(clip = "off") +
  theme(plot.margin = unit(c(5, 30, 5, 5), "pt"))

within_clean <- within_clean +
  coord_flip(clip = "off") +
  theme(plot.margin = unit(c(5, 15, 5, 5), "pt"))

between_clean <- between_clean +
  coord_flip(clip = "off") +
  theme(plot.margin = unit(c(5, 2, 5, 5), "pt"))

# 4. stitch them side by side, collecting only the first legend
# combined <- total_plot + within_clean + between_clean + forest_clean +
#   plot_layout(
#     ncol   = 4,
#     widths = c(1, 0.5, 0.5, 0.9),   # <- 0.5 + 0.5 gives equal thin columns
#     guides = "collect"
#   ) &
#   theme(legend.position = "bottom", 
#         legend.title      = element_text(size = 18),   # title text
#         legend.text       = element_text(size = 15),    # label text
#         plot.title = element_text(size = 28)
#         )



combined <- (total_plot + within_clean + between_clean + forest_clean) +
  plot_layout(
    ncol   = 4,
    widths = c(1, 0.5, 0.5, 0.9),
    guides = "collect"
  ) +
  plot_annotation(
    theme = theme(
      legend.position = "bottom",
      legend.title    = element_text(size = 18),
      legend.text     = element_text(size = 15),
      plot.title      = element_text(size = 28)
    )
  )

print(combined)

ggsave("stats/decomposition_combined.png", plot = combined, width = 20, height = 13, dpi = 300, bg = "white")









