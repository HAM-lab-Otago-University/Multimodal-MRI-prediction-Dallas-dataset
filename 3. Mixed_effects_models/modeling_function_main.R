# 0. setup
setwd("/projects/sciences/psychology/narunpat-lab/Ksenia/Dallas/LMM")

library(tidyverse)
library(lme4)
library(lmerTest)
library(sjPlot)
library(r2mlm)
library(glmm.hp)
library(purrr)

# 1. raw data
dataset_LMM_exper <- readr::read_csv("LMM_dataset.csv")

# 2. helper to prepare one data set
prepare_LMM <- function(data, pred_var) {
  data %>%
    select(participant_id, AgeMRI, wave, g_obs, {{ pred_var }}, fold, Sex) %>%
    drop_na({{ pred_var }}) %>%
    mutate(
      participant_id = str_remove(participant_id, "sub-") %>% as_factor(),
      fold           = as_factor(fold),
      Sex            = as_factor(Sex),
      AgeMRI0        = AgeMRI - min(AgeMRI, na.rm = TRUE)
    ) %>%
    group_by(participant_id) %>%
    mutate(count_wave = n()) %>%
    ungroup() %>%
    filter(count_wave >= 2) %>%
    mutate(
      g_obs_z  = as.double(scale(g_obs)),
      g_pred_z = as.double(scale({{ pred_var }}))
    ) %>%
    group_by(participant_id) %>%
    mutate(
      g_obs_z_mean  = mean(g_obs_z,  na.rm = TRUE),
      g_pred_z_mean = mean(g_pred_z, na.rm = TRUE)
    ) %>%
    ungroup() %>%
    mutate(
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

# 5. model specifications, random intercepts only
model_specs <- list(
  age_model = g_obs_z ~ 1 + AgeMRI0 + (1 | participant_id),
  r_int     = g_obs_z ~ g_pred_z_dev + g_pred_z_mean + (1 | participant_id),
  r_int_age = g_obs_z ~ g_pred_z_dev + g_pred_z_mean + AgeMRI0 + (1 | participant_id)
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

# 7. combined HTML tables
dir.create("tables_combined", showWarnings = TRUE)

library(xml2)
library(rvest)
library(writexl)   # new

imap(all_models, function(model_list, pred_name) {
  
  if (any(vapply(model_list, is.null, logical(1)))) return(invisible())
  
  tab <- sjPlot::tab_model(
    model_list$age_model,
    model_list$r_int,
    model_list$r_int_age,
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
  
  html_file <- file.path("tables_combined",
                         paste0(pred_name, "_3models.html"))
  writeLines(tab$page.complete, html_file, useBytes = TRUE)
  
  # --- parse HTML into a data frame
  table_node <- read_html(html_file) |>
    html_element("table") |>
    html_table(fill = TRUE)
  
  # --- save CSV
  csv_file <- file.path("tables_combined",
                        paste0(pred_name, "_3models.csv"))
  write.csv(table_node, csv_file, row.names = FALSE)
  
  # --- save XLSX
  xlsx_file <- file.path("tables_combined",
                         paste0(pred_name, "_3models.xlsx"))
  write_xlsx(table_node, xlsx_file)
})


# ---------- 8.  variance & commonality stats --------------------------------
dir.create("stats", showWarnings = FALSE)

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
readr::write_csv(r2_long, "stats/R2_decomposition_long.csv")


r2_total_wide <- r2_long %>%
  filter(level == "total") %>%
  select(-level) %>%
  pivot_wider(names_from = component,
              values_from = value)

readr::write_csv(r2_total_wide, "stats/R2_decomposition_total.csv")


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
readr::write_csv(summary_decomp, "stats/R2_r_int_decompositions.csv")

# within-only wide
within_wide <- summary_decomp %>%
  select(predictor, component, within) %>%
  pivot_wider(
    names_from  = component,
    values_from = within
  )
readr::write_csv(within_wide, "stats/within_decomp_wide.csv")


# between-only wide
between_wide <- summary_decomp %>%
  select(predictor, component, between) %>%
  pivot_wider(
    names_from  = component,
    values_from = between
  )
readr::write_csv(between_wide, "stats/between_decomp_wide.csv")


#------------------------------------------------------------------
# Pull summary table for commonality analysis ---------------------
#------------------------------------------------------------------

#Pull Fractions
get_fraction <- function(cf, pattern) {
  v <- cf %>%
    mutate(term = str_trim(term)) %>%          # trim excess spaces
    filter(str_detect(term, regex(pattern, ignore_case = TRUE))) %>%
    pull(Fractions)
  if (length(v) == 0) NA else v
}

summary_tbl <- imap_dfr(extra_stats, function(res, pred_name) {
  
  # R² numbers (or NA if commonality failed)
  R2m <- res$commonality$r.squaredGLMM[1, "R2m"] %||% NA
  R2c <- res$commonality$r.squaredGLMM[1, "R2c"] %||% NA
  
  # commonality table -> tibble
  cf <- res$commonality$commonality.analysis
  cf <- if (is.null(cf)) tibble(term = character(), Fractions = numeric())
  else rownames_to_column(as.data.frame(cf), var = "term") %>% as_tibble()
  
  tibble(
    predictor              = pred_name,
    marginal_R2            = R2m,
    conditional_R2         = R2c,
    uniq_dev               = get_fraction(cf, "Unique to g_pred_z_dev"),
    uniq_mean              = get_fraction(cf, "Unique to g_pred_z_mean"),
    uniq_age               = get_fraction(cf, "Unique to AgeMRI0"),
    # two-way commons
    common_dev_mean        = get_fraction(cf, "Common to g_pred_z_dev, and g_pred_z_mean"),
    common_dev_age         = get_fraction(cf, "Common to g_pred_z_dev, and AgeMRI0"),
    common_mean_age        = get_fraction(cf, "Common to g_pred_z_mean, and AgeMRI0"),
    # three-way
    common_dev_mean_age    = get_fraction(cf,
                                          "Common to g_pred_z_dev, g_pred_z_mean, and AgeMRI0"),
    total_commonality      = get_fraction(cf, "^Total$")
  )
})

print(summary_tbl, n = 10)
readr::write_csv(summary_tbl, "stats/variance_commonality_summary_fraction.csv")




#Pull Percentage
get_percent <- function(cf, pattern) {
  if (is.null(cf)) return(NA_real_)
  
  # turn matrix into tidy tibble
  cf <- rownames_to_column(as.data.frame(cf), var = "term") %>%
    as_tibble() %>% 
    mutate(term = str_trim(term))
  
  # locate the percent column automatically
  pct_col <- setdiff(names(cf), c("term", "Fractions"))[1]
  
  v <- cf %>%
    filter(str_detect(term, regex(pattern, ignore_case = TRUE))) %>%
    pull(all_of(pct_col))
  
  if (length(v) == 0) NA_real_ else v
}

summary_tbl <- imap_dfr(extra_stats, function(res, pred_name) {
  
  cf <- res$commonality$commonality.analysis
  
  tibble(
    predictor          = pred_name,
    marginal_R2        = res$commonality$r.squaredGLMM[1, "R2m"] * 100,
    conditional_R2     = res$commonality$r.squaredGLMM[1, "R2c"] * 100,
    uniq_dev           = get_percent(cf, "Unique to g_pred_z_dev"),
    uniq_mean          = get_percent(cf, "Unique to g_pred_z_mean"),
    uniq_age           = get_percent(cf, "Unique to AgeMRI0"),
    common_dev_mean    = get_percent(cf, "Common to g_pred_z_dev, and g_pred_z_mean"),
    common_dev_age     = get_percent(cf, "Common to g_pred_z_dev, and AgeMRI0"),
    common_mean_age    = get_percent(cf, "Common to g_pred_z_mean, and AgeMRI0"),
    common_dev_mean_age= get_percent(cf,
                                     "Common to g_pred_z_dev, g_pred_z_mean, and AgeMRI0"),
    total_commonality  = get_percent(cf, "^Total$")
  )
})

print(summary_tbl, n = 10)
readr::write_csv(summary_tbl, "stats/variance_commonality_summary_percent.csv")


#------------------------------------------------------------------
# Fix negative percentage -----------------------------------------
# In commonality analysis, negative values can occur due to sampling noise or multicollinearity 
#------------------------------------------------------------------

# define which columns are part of the total breakdown
frac_cols <- c("uniq_dev", "uniq_mean", "uniq_age",
               "common_dev_mean", "common_dev_age",
               "common_mean_age", "common_dev_mean_age")


# function: zero out negatives, rescale to sum to original total
fix_negatives <- function(x, total = 100) {
  x[x < 0] <- 0               # 1) replace all negative values with 0
  s <- sum(x, na.rm = TRUE)   # 2) sum remaining (positive) values
  if (s == 0) return(x)       # 3) avoid divide-by-zero if all values were zero
  x * total / s               # 4) rescale the new values to sum to 100%
}

summary_tbl_fixed <- summary_tbl %>%
  rowwise() %>%                                            # work row-by-row
  mutate(
    fixed_vec = list(                                      # a named vector
      setNames(
        fix_negatives(c_across(all_of(frac_cols))),
        frac_cols
      )
    )
  ) %>%
  mutate(
    across(
      .cols = all_of(frac_cols),
      .fns  = ~ fixed_vec[[cur_column()]]                  # look up by name
    )
  ) %>%
  select(-fixed_vec) %>%                                   # drop helper
  ungroup()

readr::write_csv(summary_tbl_fixed, "stats/variance_commonality_summary_percent_fixed.csv")


# --- Rescale fractions to marginal R² -----------------------------------

summary_tbl_marginal <- summary_tbl_fixed %>%
  rowwise() %>%
  mutate(
    total_frac = sum(c_across(all_of(frac_cols)), na.rm = TRUE),
    scale      = ifelse(is.na(marginal_R2) | total_frac == 0,
                        NA_real_,
                        marginal_R2 / total_frac)
  ) %>%
  mutate(
    across(
      .cols = all_of(frac_cols),
      .fns  = ~ .x * scale
    )
  ) %>%
  select(-total_frac, -scale) %>%    # clean-up helpers
  ungroup()

# save the table
readr::write_csv(
  summary_tbl_marginal,
  "stats/variance_commonality_summary_percent_marginal.csv"
)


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
combined <- total_plot + within_clean + between_clean + forest_clean +
  plot_layout(
    ncol   = 4,
    widths = c(1, 0.5, 0.5, 0.9),   # <- 0.5 + 0.5 gives equal thin columns
    guides = "collect"
  ) &
  theme(legend.position = "bottom", 
        legend.title      = element_text(size = 18),   # title text
        legend.text       = element_text(size = 15),    # label text
        plot.title = element_text(size = 28)
        )

print(combined)

ggsave("stats/decomposition_combined.png", plot = combined, width = 20, height = 13, dpi = 300, bg = "white")


















# extra figure
# library(tidytext)  # for reorder_within()
# 
# # 1. Filter only the desired components and rename them ---------------------
# r2_facet_data <- r2_long %>%
#   filter(level == "total", component %in% c("v", "m", "f1", "f2")) %>%
#   mutate(component = recode(component,
#                             f1 = "Fixed (within-person)",
#                             f2 = "Fixed (between-person)",
#                             m  = "Random intercept",
#                             v  = "Random slope"))
# 
# # 2. Use reorder_within() to sort separately within each facet -------------
# r2_facet_data <- r2_facet_data %>%
#   mutate(predictor = reorder_within(predictor, value, component))
# 
# # 3. Plot faceted bar chart ------------------------------------------------
# facet_plot <- ggplot(r2_facet_data, aes(x = predictor, y = value)) +
#   geom_col(fill = "#69b3a2") +
#   facet_wrap(~component, scales = "free_y") +
#   scale_x_reordered() +
#   coord_flip() +
#   labs(
#     title = "Component-wise R² across predictors",
#     x = "Predictor (sorted within facet)",
#     y = "R²"
#   ) +
#   theme_minimal(base_size = 12)
# 
# ggsave("stats/variance_decomposition_extra.png", plot = facet_plot, width = 15, height = 10, dpi = 300, bg = "white")


#---------------------------------------------------------------------------- 
# Plot Commonality
#----------------------------------------------------------------------------

  
  # # Region fill colours (same as before)
  # region_cols <- c(
  #   "unique dev"         = "#F4A6A6",
  #   "unique mean"        = "#A6C8F4",
  #   "unique age"         = "#FFF4A6",
  #   "dev ∩ mean"         = "#D1A6F4",
  #   "dev ∩ age"          = "#F8C594",
  #   "mean ∩ age"         = "#B4E6B3",
  #   "dev ∩ mean ∩ age"   = "#836953"
  # )
  

