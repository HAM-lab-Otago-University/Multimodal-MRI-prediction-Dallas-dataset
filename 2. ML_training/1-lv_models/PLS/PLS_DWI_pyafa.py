#!/usr/bin/env python
# coding: utf-8

# In[16]:


import pandas as pd
import numpy as np
import os
import glob


# # Match G-score, DTI data and IDs

# In[17]:


train_ids = []
test_ids = []
train_cog = []
test_cog = []

#import IDs for 5 folds
for fold in range(5):
    # Import IDs
    test = pd.read_csv(f'/your_path/fold_{fold}/test_id_fold_{fold}.csv')
    train = pd.read_csv(f'/your_path/fold_{fold}/train_id_fold_{fold}.csv')
    # Import G-score tests data
    cog_test = pd.read_csv(f'/your_path/fold_{fold+1}/g_test.csv')
    cog_train = pd.read_csv(f'/your_path/fold_{fold+1}/g_train.csv')
    # Connect cognitive data with IDs for each fold 
    cog_test_id_data = pd.concat([test, cog_test], axis=1)
    cog_train_id_data = pd.concat([train, cog_train], axis=1)
    train_ids.append(train)
    test_ids.append(test)
    train_cog.append(cog_train_id_data)
    test_cog.append(cog_test_id_data)


length = pd.read_csv('/your_path/length.csv')
FA = pd.read_csv('/your_path/FA.csv')
MD = pd.read_csv('/your_path/MD.csv')
slCount = pd.read_csv('/your_path/slCount.csv')


dti_dfs = {
    "DTI_length": length,
    "DTI_FA": FA,
    "DTI_MD": MD,
    "DTI_slCount": slCount
}


for df in dti_dfs.values():
    df.dropna(inplace = True)


# load QC data
path = "/your_path/"
# Create a pattern to match folders starting with "sub-" and containing "wave"
pattern = os.path.join(path, "sub-*wave*")

# Get all matching folder paths and extract just the folder names
subjects = [os.path.basename(folder) for folder in glob.glob(pattern) if os.path.isdir(folder)]

dfs = []
for subject in subjects:
    try:
        df = pd.read_csv(f'/your_path/{subject}/dwi/{subject}_acq-DTI_space-ACPC_desc-image_qc.tsv', sep = '\t')
        dfs.append(df)
    except:
        print(f'no qc file for {subject}')

qc = pd.concat(dfs, axis=0)
qc.reset_index(drop=True, inplace=True)
qc.rename(columns={'subject_id': 'Subject'}, inplace=True)


conf_data = qc[['Subject', 'mean_fd', 't1post_num_bad_slices', 't1post_coherence_index', 't1_dice_distance']].copy()


# Dictionary to store results for each modality
modality_data = {}

for modality, df in dti_dfs.items():
    # Initialise data structures for this modality
    modality_data[modality] = {
        "dti_train_id": [],
        "dti_test_id": [],
        "dti_train_data": [],
        "dti_test_data": [],
        "cog_train_data": [],
        "cog_test_data": [],
        "conf_train_data": [],
        "conf_test_data": []
    }
    
    for fold in range(5):
        train = train_ids[fold]
        test = test_ids[fold]
        
        # Assign DTI values to each fold subset
        train_dti = train.merge(df, on='Subject', how='left')
        test_dti = test.merge(df, on='Subject', how='left')
        
        # Drop missing values
        train_dti_na = train_dti.dropna(ignore_index=True)
        test_dti_na = test_dti.dropna(ignore_index=True)
        
        # Select first column with IDs
        train_id = pd.DataFrame(train_dti_na.iloc[:, 0])
        test_id = pd.DataFrame(test_dti_na.iloc[:, 0])
        
        # Store DTI data and IDs for export
        modality_data[modality]["dti_train_id"].append(train_id)
        modality_data[modality]["dti_test_id"].append(test_id)
        modality_data[modality]["dti_train_data"].append(train_dti_na.iloc[:, 1:])
        modality_data[modality]["dti_test_data"].append(test_dti_na.iloc[:, 1:])
        
        # From cog score data select only those that match with DTI IDs
        cog_train = train_id.merge(train_cog[fold], on='Subject', how='left').iloc[:, 1:]
        cog_test = test_id.merge(test_cog[fold], on='Subject', how='left').iloc[:, 1:]

        conf_train = train_id.merge(conf_data, on='Subject', how='left').iloc[:, 1:]
        conf_test = test_id.merge(conf_data, on='Subject', how='left').iloc[:, 1:]
        
        modality_data[modality]["cog_train_data"].append(cog_train)
        modality_data[modality]["cog_test_data"].append(cog_test)
        modality_data[modality]["conf_train_data"].append(conf_train)
        modality_data[modality]["conf_test_data"].append(conf_test)
    
    # Export
    base_path = f'/your_path/{modality}'
    for fold in range(5):
        # Define the folder path for the current fold
        fold_path = f'{base_path}/fold_{fold}'
        # Create the folder if it doesn't exist
        os.makedirs(fold_path, exist_ok=True)
        
        # Save the data to CSV files
        modality_data[modality]["dti_train_id"][fold].to_csv(f'{fold_path}/train_id_fold_{fold}.csv', index=False)
        modality_data[modality]["dti_test_id"][fold].to_csv(f'{fold_path}/test_id_fold_{fold}.csv', index=False)
        modality_data[modality]["dti_train_data"][fold].to_csv(f'{fold_path}/{modality}_train_fold_{fold}.csv', index=False)
        modality_data[modality]["dti_test_data"][fold].to_csv(f'{fold_path}/{modality}_test_fold_{fold}.csv', index=False)
        modality_data[modality]["cog_train_data"][fold].to_csv(f'{fold_path}/G_train_fold_{fold}.csv', index=False)
        modality_data[modality]["cog_test_data"][fold].to_csv(f'{fold_path}/G_test_fold_{fold}.csv', index=False)
        modality_data[modality]["conf_train_data"][fold].to_csv(f'{fold_path}/conf_train_fold_{fold}.csv', index=False)
        modality_data[modality]["conf_test_data"][fold].to_csv(f'{fold_path}/conf_test_fold_{fold}.csv', index=False)


# Define ConfoundRegressor: Linear Model
def confound_regressor(target_train, target_test, features_train, features_test, confounds_train, confounds_test):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    # Scale targets
    scaler_targets = StandardScaler()
    target_train = scaler_targets.fit_transform(target_train)
    target_test = scaler_targets.transform(target_test)
    
    # Scale features
    scaler_features = StandardScaler()
    features_train = scaler_features.fit_transform(features_train)
    features_test = scaler_features.transform(features_test)
       
    # Scale confounds (train and test sets)
    scaler_confounds = StandardScaler()
    confounds_train = scaler_confounds.fit_transform(confounds_train)
    confounds_test = scaler_confounds.transform(confounds_test)
        
    model = LinearRegression()
    
    # Regress age out from targets
    '''model.fit(confounds_train, target_train)
    target_train_pred = model.predict(confounds_train)
    target_train_res = target_train - target_train_pred
 
    target_test_pred = model.predict(confounds_test)
    target_test_res = target_test - target_test_pred'''

    # Regress age out from features
    model.fit(confounds_train, features_train)
    features_train_pred = model.predict(confounds_train)
    features_train_res = features_train - features_train_pred
 
    features_test_pred = model.predict(confounds_test)
    features_test_res = features_test - features_test_pred
 
    return target_train, target_test, features_train_res, features_test_res


# Test the function
target_train, target_test, features_train_res, features_test_res = confound_regressor(modality_data['DTI_length']["cog_train_data"][4], modality_data['DTI_length']["cog_test_data"][4],
                                                                                                   modality_data['DTI_length']["dti_train_data"][4], modality_data['DTI_length']["dti_test_data"][4], 
                                                                                                   modality_data['DTI_length']["conf_train_data"][4], modality_data['DTI_length']["conf_test_data"][4])




from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from scipy import stats
from scipy.stats import pearsonr

from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


seed = 42

# We'll store the results for each modality in a dictionary
results_all_modalities_test = {}
results_all_modalities_train = {}

# Loop through each modality in the dictionary
for modality, data_dict in modality_data.items():
    # A place to store correlation data frames from each fold for this modality
    model_result_test = {}
    model_result_train = {}
    
    # Base path for saving results for this modality
    base_path = f'/your_path/{modality}'
    
    # Create the main folder for this modality if needed
    os.makedirs(base_path, exist_ok=True)
    
    # Loop through the 5 folds
    for fold in range(5):
        print(f"--- {modality} | Fold {fold} ---")
        
        # 1. Regress confounds out and extract the training/test data for DTI and cognition
        g_train, g_test, dti_train_res, dti_test_res = confound_regressor(data_dict["cog_train_data"][fold], 
                                                              data_dict["cog_test_data"][fold],
                                                              data_dict["dti_train_data"][fold], 
                                                              data_dict["dti_test_data"][fold],
                                                              data_dict["conf_train_data"][fold],
                                                              data_dict["conf_test_data"][fold])
        X_train = pd.DataFrame(dti_train_res, columns = data_dict["dti_train_data"][fold].columns)
        X_test = pd.DataFrame(dti_test_res, columns = data_dict["dti_test_data"][fold].columns)
        y_train = pd.DataFrame(g_train, columns = data_dict["cog_train_data"][fold].columns)
        y_test = pd.DataFrame(g_test, columns = data_dict["cog_test_data"][fold].columns)

        X_train.to_csv(f'{base_path}/fold_{fold}/{modality}_train_scaled_fold_{fold}.csv', index=False)
        X_test.to_csv(f'{base_path}/fold_{fold}/{modality}_test_scaled_fold_{fold}.csv', index=False)
        y_train.to_csv(f'{base_path}/fold_{fold}/g_train_scaled_fold_{fold}.csv', index=False)
        y_test.to_csv(f'{base_path}/fold_{fold}/g_test_scaled_fold_{fold}.csv', index=False)

        # 2. Initiate and run PLS with cross-validation
        parameters = {'n_components': range(1, X_train.shape[1] + 1)}
        pls = PLSRegression()
        model = GridSearchCV(
            estimator=pls,
            param_grid=parameters,
            scoring='neg_mean_absolute_error',
            cv=KFold(n_splits=5, shuffle=True, random_state=seed),
            verbose=4,
            n_jobs=17
        )
        
        print("Fitting PLS...")
        model.fit(X_train, y_train)
        print(f'Best params in fold {fold} =', model.best_params_)
        print(f'Best score (neg_mean_absolute_error) in fold {fold} =', model.best_score_)
        
        # Save the best model
        model_path = f'{base_path}/fold_{fold}/pls_model_fold_{fold}.pkl'
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        
        # 3. Save X-loadings
        x_loadings = pd.DataFrame(
            model.best_estimator_.x_loadings_,
            columns=[f"C{i}" for i in range(model.best_estimator_.x_loadings_.shape[1])],
            index=X_train.columns
        )
        x_loadings.to_csv(f'{base_path}/fold_{fold}/x_loadings_fold_{fold}.csv')

        # 4. Predict on the test set
        print(f'Predicting cognitive scores on test set in fold {fold}...')
        y_pred_test = model.predict(X_test)
        
        print(f'Saving predictions for fold {fold}...')
        pd.DataFrame(y_pred_test, columns=y_test.columns).to_csv(
            f'{base_path}/fold_{fold}/{modality}_pred_test_cog_fold_{fold}.csv', 
            index=False
        )
        
        # 5. Predict on the train set
        print(f'Predicting cognitive scores on train set in fold {fold}...')
        y_pred_train = model.predict(X_train)
        
        print(f'Saving predictions for fold {fold}...')
        pd.DataFrame(y_pred_train, columns=y_train.columns).to_csv(
            f'{base_path}/fold_{fold}/{modality}_pred_train_cog_fold_{fold}.csv', 
            index=False
        )        

        # 6. Calculate test performance metrics
        pr_test = pearsonr(np.squeeze(y_test), np.squeeze(y_pred_test))
        fold_result_test = {
            'Fold': fold,
            'Modality': modality,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'MAE': mean_absolute_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'R2': r2_score(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'Pearson r': pr_test[0],
            'P-value': pr_test[1]
        }

        results_df_test = pd.DataFrame([fold_result_test])
        results_df_test.to_csv(
            f'{base_path}/fold_{fold}/{modality}_fold_{fold}_PLS_result_test.csv', index=False)

        # 7. Calculate train performance metrics
        pr_train = pearsonr(np.squeeze(y_train), np.squeeze(y_pred_train))
        fold_result_train = {
            'Fold': fold,
            'Modality': modality,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'MAE': mean_absolute_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'R2': r2_score(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'Pearson r': pr_train[0],
            'P-value': pr_train[1]
        }

        results_df_train = pd.DataFrame([fold_result_train])
        results_df_train.to_csv(
            f'{base_path}/fold_{fold}/{modality}_fold_{fold}_PLS_result_train.csv', index=False)

        # Store results in dictionaries for aggregation later
        model_result_test[fold] = fold_result_test
        model_result_train[fold] = fold_result_train

    # After processing all folds, aggregate the results
    df_res_test = pd.DataFrame.from_dict(model_result_test, orient='index')
    df_res_train = pd.DataFrame.from_dict(model_result_train, orient='index')

    df_res_test.to_csv(f'{base_path}/{modality}_PLS_result_test.csv', index=False)
    df_res_train.to_csv(f'{base_path}/{modality}_PLS_result_train.csv', index=False)

    results_all_modalities_test[modality] = df_res_test
    results_all_modalities_train[modality] = df_res_train


aggregated_results = []
for modality, fold_dfs in results_all_modalities_test.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_test = pd.concat(aggregated_results, axis=1).T
fin_test.to_csv(f'/your_path/PLS_DTI_pyafa_RegrConf_test.csv')

aggregated_results = []
for modality, fold_dfs in results_all_modalities_train.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_train = pd.concat(aggregated_results, axis=1).T
fin_train.to_csv(f'/your_path/PLS_DTI_pyafa_RegrConf_train.csv')
