# Exploratory Structural Equation Modelling
#Libraries

library(data.table)
library(psych) 
library(GPArotation)
library(corpcor)
library(EFAtools)
library(lavaan)
library(lavaanPlot)
library(esemComp)
library(ggplot2)

#Set working directory
setwd('/your_path/')

# Upload train and test sets generated and scaled in Python
# Define the base file path
base_path <- '/your_path/KFolds/'
# Initialise lists to store train and test data
train_data <- list()
test_data <- list()
# Loop through folds
for (i in 0:4) {
  train_data[[i + 1]] <- read.csv(paste0(base_path, "fold_", i, "/train_scaled_fold_", i, ".csv"), header = TRUE)
  test_data[[i + 1]] <- read.csv(paste0(base_path, "fold_", i, "/test_scaled_fold_", i, ".csv"), header = TRUE)
}
# Access train and test datasets using train_data[[fold_index]] and test_data[[fold_index]]
test_data[[5]]

# Factorability
##Bartlett test and KMO
#Bartlett test of sphericity, which tests whether a correlation matrix significantly deviates 
#from the identity matrix
bartlett_results_train <- list()
bartlett_results_test <- list()
KMO_results_train <- list()
KMO_results_test <- list()

for (i in 1:5) {
  # Bartlett's test for train data
  bartlett_results_train[[i]] <- cortest.bartlett(cor(train_data[[i]]), n = nrow(train_data[[i]]))
  KMO_results_train[[i]] <- KMO(train_data[[i]])
  
  # Bartlett's test for test data
  bartlett_results_test[[i]] <- cortest.bartlett(cor(test_data[[i]]), n = nrow(test_data[[i]]))
  KMO_results_test[[i]] <- KMO(test_data[[i]])
}


for (i in 1:5) {
  print(bartlett_results_train[[i]])
}


for (i in 1:5) {
  print(KMO_results_train[[i]])
}


for (i in 1:5) {
  fa.parallel(train_data[[i]])
}

# List to store EFA results and loadings
efa_results <- list()
loadings <- list()

# Perform EFA for each fold
for (i in 1:5) {
  efa_results[[i]] <- esem_efa(train_data[[i]], nfactors = 3, max.iter = 1000)
  loadings[[i]] <- efa_results[[i]]$loadings
}

loadings[[1]]

efa_results[[1]]

#Optimal number of factors is 3
###############################################
new_names <- c(DigCompTotal1 = 'Digit Comparison (speed)',
               DigSymTotal2 = 'Digit Symbol (Speed)',
               SptlWMTotErrs4_r = 'Spatial Working Memory: Number of errors reversed (WorkMem)',
               LetNumSeqTot5 = 'WAIS Letter-Number Sequencing (WorkMem)',
               HopImmRcll15 = 'Hopkins Verbal Learning: Immediate Recall (EpisodMem)',
               HopRcgCrrct15 = 'Hopkins Verbal Learning: Delayed Recognition (EpisodMem)',
               HopDelayRcll15 = 'Hopkins Verbal Learning: Delayed Recall (EpisodMem)',
               #WjImm17 = 'Woodcock-Johnson Memory for Names: immediate recognition (EpisodMem)',
               RavenNumCor20 = 'Ravens Matrices: Number of correct (Reasoning)',
               RavenNumAnswer20 = 'Ravens Matrices: Number of problems answered (Reasoning/Speed)',
               EtsLsTOTAL21 = 'Letter Sets (Reasoning)',
               CantabSOCMinMov22 = 'Cantab Stockings of Cambridge (Reasoning)')

##Create loading tables

esem_loadings_list <- list()  

for (i in seq_along(loadings)) {
  esem_loadings <- data.table(matrix(round(loadings[[i]], 3), nrow = 11, ncol = 3))
  names(esem_loadings) <- c("F1", "F2", "F3")
  esem_loadings$item <- paste0(new_names)
  esem_loadings <- melt(esem_loadings, "item", variable.name = "latent")
  esem_loadings_list[[i]] <- esem_loadings
}

esem_loadings_1 <- esem_loadings_list[[1]]
esem_loadings_2 <- esem_loadings_list[[2]]
esem_loadings_3 <- esem_loadings_list[[3]]
esem_loadings_4 <- esem_loadings_list[[4]]
esem_loadings_5 <- esem_loadings_list[[5]]

##Visualize factor loadings

indices <- 1:5
for (i in indices) {
  # Create a plot name
  plot_name <- paste0("loading_plot_", i)
  # Create a data name
  data_name <- paste0("esem_loadings_", i)
  # Assign the plot to the plot name using assign()
  assign(plot_name, ggplot(get(data_name), aes(x = item, y = value, fill = latent)) + 
           geom_bar(stat = "identity") + coord_flip() + facet_wrap(~ latent, ncol = 1) + 
           theme(legend.position = 'none', panel.grid.major = element_blank(), panel.grid.minor = element_blank(), panel.background = element_rect(fill = "white"),
                 axis.title.y = element_text(vjust = 15),
                 axis.title.x = element_text(vjust = -0.75, color = "black", size = 20),
                 
                 plot.title = element_text(color = "black", size = 25),
                 plot.subtitle = element_text(color = "black", size = 40),
                 
                 axis.text.x = element_text(size = 12),
                 axis.text.y = element_text(size = 8)) + scale_x_discrete(position = "top") +
           # Remove y axis name, change x axis title, and add main title
           ylab("Factor loading") + theme(axis.title.x = element_text(size = 10)) + xlab("") + ggtitle(paste0("Fold ", i)) + theme(plot.title = element_text(hjust = 0.5, size = 15)))
}

loading_plot_1
loading_plot_2
loading_plot_3
loading_plot_4
loading_plot_5

#F1 working memory and reasoning?
#F2 processing speed
#F3 episodic memory


##Find referents and build the model
# Initialise lists to store referents, model syntax, and g_model strings
referents_list <- list()
model_syntax_list <- list()
g_model_list <- list()

# Loop through the list of EFA objects
for (i in seq_along(efa_results)) {
  # Find referents
  # dentifies referent variables (items strongly associated with specific factors)
  referents <- find_referents(efa_results[[i]], factor_names = paste0("F", 1:3))
  referents_list[[i]] <- referents
  
  # Compose model syntax
  # describes the relationships between factors and variables in a structural equation model (SEM)
  model_syntax <- syntax_composer(efa_results[[i]], referents, only_fix_crossloadings = FALSE)
  model_syntax_list[[i]] <- model_syntax
  
  # Construct g_model
  g_model <- paste(
    model_syntax,
    "g =~ NA*F1 + F2 + F3 \n g ~~ 1*g \n",
    sep = "\n"
  )
  g_model_list[[i]] <- g_model
}

#check
referents_list[[5]]
model_syntax_list[[5]]
g_model_list[[5]]


##Fit the model
#fitting a confirmatory factor analysis (CFA) model using the lavaan package
model_fits <- list()

# Loop to fit models and summarise
for (i in seq_along(g_model_list)) {
  print(i)
  # Fit the model
  model_fit <- cfa(g_model_list[[i]], estimator = "ML", std.lv = F, data = train_data[[i]])
  model_fits[[i]] <- model_fit
  
  # Print the summary with fit measures and standardised results
  cat(sprintf("Summary for model %d:\n", i))
  print(summary(model_fit, fit.measures = TRUE, standardized = TRUE))
}

model_fits[[1]]
inspect(model_fits[[1]], "theta")  # Residual covariance matrix


semPlot::semPaths(model_fits[[5]],"std")


#lavaan Plot
lavaan_plots <- list()

# Labels for observed variables
plot_labels <- list(DigCompTotal1 = 'Digit Comparison (speed)',
                    DigSymTotal2 = 'Digit Symbol (Speed)',
                    SptlWMTotErrs4 = 'Spatial Working Memory: Number of errors (WorkMem)',
                    LetNumSeqTot5 = 'WAIS Letter-Number Sequencing (WorkMem)',
                    HopImmRcll15 = 'Hopkins Verbal Learning: Immediate Recall (EpisodMem)',
                    HopDelayRcll15 = 'Hopkins Verbal Learning: Delayed Recall (EpisodMem)',
                    HopRcgCrrct15 = 'Hopkins Verbal Learning: Delayed Recognition (EpisodMem)',
                    WjImm17 = 'Woodcock-Johnson Memory for Names: immediate recognition (EpisodMem)',
                    #WjDelay17 = 'Woodcock-Johnson Memory for Names: delayed recognition (EpisodMem)',
                    RavenNumCor20 = 'Ravens Matrices: Number of correct (Reasoning)',
                    RavenNumAnswer20 = 'Ravens Matrices: Number of problems answered (Reasoning)',
                    EtsLsTOTAL21 = 'Letter Sets (Reasoning)',
                    CantabSOCMinMov22 = 'Cantab Stockings of Cambridge (Reasoning)')

# Loop through the fitted models and generate plots
for (i in seq_along(model_fits)) {
  lavaan_plots[[i]] <- lavaanPlot(
    model = model_fits[[i]],
    coefs = TRUE,
    labels = plot_labels
  )
}

lavaan_plots[[5]]


##Get G-factor

# Lists to store outputs
#Stores latent variable predictions for the training datasets:
latents_train_list <- list() 
latents_test_list <- list() 
#Stores the general factor ("g") extracted from the latent variables
g_train_list <- list()
g_test_list <- list()
#Stores other latent factors (F1 to F4) 
f_train_list <- list()
f_test_list <- list()

output_path <- "/your_path/G-factor/EFA/"

# Loop through the fitted models and datasets
for (i in seq_along(model_fits)) {
  model <- model_fits[[i]]
  train <- train_data[[i]]
  test <- test_data[[i]]
  
  # Predict latent variables
  latents_train <- lavaan::lavPredict(model, newdata = train, type = "lv")
  latents_test <- lavaan::lavPredict(model, newdata = test, type = "lv")
  
  # Store latents
  latents_train_list[[i]] <- latents_train
  latents_test_list[[i]] <- latents_test
  
  # Extract and store g-factor
  g_train <- cbind(latents_train[, 4])
  colnames(g_train) <- "g"
  g_train_list[[i]] <- g_train
  
  g_test <- cbind(latents_test[, 4])
  colnames(g_test) <- "g"
  g_test_list[[i]] <- g_test
  
  # Extract and store factors (F1 to F4)
  f_train <- cbind(latents_train[, 1:3])
  f_train_list[[i]] <- f_train
  
  f_test <- cbind(latents_test[, 1:3])
  f_test_list[[i]] <- f_test
  
  # Save to CSV
  write.csv(g_train, file = file.path(output_path, paste0("fold_", i), "g_train.csv"), row.names = FALSE)
  write.csv(g_test, file = file.path(output_path, paste0("fold_", i), "g_test.csv"), row.names = FALSE)
  write.csv(f_train, file = file.path(output_path, paste0("fold_", i), "f_train.csv"), row.names = FALSE)
  write.csv(f_test, file = file.path(output_path, paste0("fold_", i), "f_test.csv"), row.names = FALSE)
}

#check
g_train_list[[1]]
g_test_list[[1]]
f_train_list[[1]]
f_test_list[[1]]
