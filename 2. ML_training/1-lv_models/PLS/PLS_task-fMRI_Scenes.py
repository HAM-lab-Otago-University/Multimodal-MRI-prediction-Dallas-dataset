#!/usr/bin/env python
# coding: utf-8

# ## Load fMRI contrast

# In[7]:


import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


# In[8]:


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


# In[9]:


def gather_contrast_files(base_path, contrast_name):
    """
    Gathers all files matching the specified pattern within subdirectories.

    Parameters:
    - base_path (str): The root directory to search within.
    - contrast_name (str): The name of the contrast to define the file pattern to match.

    Returns:
    - cifti_arrays (list): List of cifti files matching the pattern.
    """
    pattern = os.path.join(
        base_path,
        "sub-*wave*",
        f"*_task-Scenes_combined-runs_contrast-{contrast_name}_z_parcelations.tsv"
    )
    
    contrast_imgs = sorted(glob.glob(pattern))
    
    return contrast_imgs

base_path = '/your_path/'


contrast_names  = ['remembering', 'all_imag']


# Dictionary to store results for each contrast
results_all_modalities_test = {}
results_all_modalities_train = {}

for contrast in contrast_names:
    print(f"Processing contrast: {contrast}")
    # A place to store data frames from each fold for this modality
    model_result_test = {}
    model_result_train = {}

    # Gather contrast files
    contrast_files = gather_contrast_files(base_path, contrast)

    # Load contrast data
    dfs = []
    sub = []

    for file_path in contrast_files:
        participant_id = os.path.basename(os.path.dirname(file_path))
        df = pd.read_csv(file_path, sep="\t")
        df.drop(1, inplace=True)
        dfs.append(df)
        sub.append(participant_id)

    # Concatenate data into a single DataFrame
    contrast_df = pd.concat(dfs, ignore_index=True)
    contrast_df['Subject'] = sub
    contrast_df.set_index('Subject', inplace=True)

    # Prepare train/test IDs and cognitive data
    train_ids, test_ids, train_cog, test_cog = [], [], [], []

    for fold in range(5):
        test = pd.read_csv(f'/your_path/fold_{fold}/test_id_fold_{fold}.csv')
        train = pd.read_csv(f'/your_path/fold_{fold}/train_id_fold_{fold}.csv')
        cog_test = pd.read_csv(f'/your_path/fold_{fold+1}/g_test.csv')
        cog_train = pd.read_csv(f'/your_path/fold_{fold+1}/g_train.csv')

        train_ids.append(train)
        test_ids.append(test)
        train_cog.append(pd.concat([train, cog_train], axis=1))
        test_cog.append(pd.concat([test, cog_test], axis=1))

    # Prepare for PLS
    fmri_train_id, fmri_train_data, fmri_test_id, fmri_test_data = [], [], [], []
    cog_train_data, cog_test_data = [], []

    for fold in range(5):
        train, test = train_ids[fold], test_ids[fold]
        train_fmri = train.merge(contrast_df, on='Subject', how='left').dropna(ignore_index=True)
        test_fmri = test.merge(contrast_df, on='Subject', how='left').dropna(ignore_index=True)

        fmri_train_id.append(pd.DataFrame(train_fmri.iloc[:, 0]))
        fmri_test_id.append(pd.DataFrame(test_fmri.iloc[:, 0]))
        fmri_train_data.append(train_fmri.iloc[:, 1:])
        fmri_test_data.append(test_fmri.iloc[:, 1:])

        cog_train_data.append(fmri_train_id[fold].merge(train_cog[fold], on='Subject', how='left').iloc[:, 1:])
        cog_test_data.append(fmri_test_id[fold].merge(test_cog[fold], on='Subject', how='left').iloc[:, 1:])

    # Export data
    contrast_output_path = f'/your_path/PLS_fmri-scenes-{contrast}_G_kfolds'
    os.makedirs(contrast_output_path, exist_ok=True)

    for fold in range(5):
        fold_path = f'{contrast_output_path}/fold_{fold}'
        os.makedirs(fold_path, exist_ok=True)

        fmri_train_id[fold].to_csv(f'{fold_path}/train_id_fold_{fold}.csv', index=False)
        fmri_test_id[fold].to_csv(f'{fold_path}/test_id_fold_{fold}.csv', index=False)
        fmri_train_data[fold].to_csv(f'{fold_path}/fmri_train_fold_{fold}.csv', index=False)
        fmri_test_data[fold].to_csv(f'{fold_path}/fmri_test_fold_{fold}.csv', index=False)
        cog_train_data[fold].to_csv(f'{fold_path}/G_train_fold_{fold}.csv', index=False)
        cog_test_data[fold].to_csv(f'{fold_path}/G_test_fold_{fold}.csv', index=False)

    # Run PLS
    seed = 42

    for fold in range(5):
        fold_path = f'{contrast_output_path}/fold_{fold}'
        
        fmri_train, fmri_test = fmri_train_data[fold], fmri_test_data[fold]
        y_train, y_test = cog_train_data[fold], cog_test_data[fold]

        # 1. Scaler
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(fmri_train), columns=fmri_train.columns)
        X_test = pd.DataFrame(scaler.transform(fmri_test), columns=fmri_test.columns)

        with open(f'{fold_path}/scaler_features_fold_{fold}.pkl', "wb") as f:
            pickle.dump(scaler, f)

        X_train.to_csv(f'{fold_path}/fmri_train_scaled_fold_{fold}.csv', index=False)
        X_test.to_csv(f'{fold_path}/fmri_test_scaled_fold_{fold}.csv', index=False)

        # 2. Initiate and run PLS with cross-validation
        parameters = {'n_components': range(1, np.array(X_train).shape[1] + 1)}
        pls = PLSRegression()
        model = GridSearchCV(pls, parameters, scoring='neg_mean_absolute_error', cv=KFold(5, shuffle=True, random_state=seed), verbose=4, n_jobs=17)

        print(f"Fitting PLS for {contrast} - Fold {fold}")
        model.fit(np.array(X_train), np.array(y_train))

        # Save the best model
        with open(f'{fold_path}/pls_model_fold_{fold}.pkl', "wb") as f:
            pickle.dump(model, f)

        # 3. Save X-loadings
        x_loadings = pd.DataFrame(
            model.best_estimator_.x_loadings_,
            columns=[f"C{i}" for i in range(model.best_estimator_.x_loadings_.shape[1])],
            index=X_train.columns
        )
        x_loadings.to_csv(f'{fold_path}/x_loadings_fold_{fold}.csv')

        # 4. Predict on the test set
        print(f'Predicting cognitive scores on test set in fold {fold}...')
        y_pred_test = model.predict(X_test)
        
        print(f'Saving predictions for fold {fold}...')
        pd.DataFrame(y_pred_test, columns=y_test.columns).to_csv(
            f'{fold_path}/{contrast}_pred_test_cog_fold_{fold}.csv', 
            index=False
        )

        # 5. Predict on the train set
        print(f'Predicting cognitive scores on train set in fold {fold}...')
        y_pred_train = model.predict(X_train)
        
        print(f'Saving predictions for fold {fold}...')
        pd.DataFrame(y_pred_train, columns=y_train.columns).to_csv(
            f'{fold_path}/{contrast}_pred_train_cog_fold_{fold}.csv', 
            index=False
        )

        # 6. Calculate test performance metrics
        pr_test = pearsonr(np.squeeze(y_test), np.squeeze(y_pred_test))
        fold_result_test = {
            'Fold': fold,
            'Modality': contrast,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'MAE': mean_absolute_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'R2': r2_score(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'Pearson r': pr_test[0],
            'P-value': pr_test[1]
        }

        results_df_test = pd.DataFrame([fold_result_test])
        results_df_test.to_csv(
            f'{fold_path}/{contrast}_fold_{fold}_PLS_result_test.csv', index=False)

        # 7. Calculate train performance metrics
        pr_train = pearsonr(np.squeeze(y_train), np.squeeze(y_pred_train))
        fold_result_train = {
            'Fold': fold,
            'Modality': contrast,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'MAE': mean_absolute_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'R2': r2_score(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'Pearson r': pr_train[0],
            'P-value': pr_train[1]
        }

        results_df_train = pd.DataFrame([fold_result_train])
        results_df_train.to_csv(
            f'{fold_path}/{contrast}_fold_{fold}_PLS_result_train.csv', index=False)

        # Store results in dictionaries for aggregation later
        model_result_test[fold] = fold_result_test
        model_result_train[fold] = fold_result_train

    # After processing all folds, aggregate the results
    df_res_test = pd.DataFrame.from_dict(model_result_test, orient='index')
    df_res_train = pd.DataFrame.from_dict(model_result_train, orient='index')

    df_res_test.to_csv(f'{contrast_output_path}/{contrast}_PLS_result_test.csv', index=False)
    df_res_train.to_csv(f'{contrast_output_path}/{contrast}_PLS_result_train.csv', index=False)

    results_all_modalities_test[contrast] = df_res_test
    results_all_modalities_train[contrast] = df_res_train



aggregated_results = []
for modality, fold_dfs in results_all_modalities_test.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_test = pd.concat(aggregated_results, axis=1).T
fin_test.to_csv(f'/your_path/PLS_FMRI_Scenes_test.csv')



aggregated_results = []
for modality, fold_dfs in results_all_modalities_train.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_train = pd.concat(aggregated_results, axis=1).T
fin_train.to_csv(f'/your_path/PLS_fMRI_Scenes_train.csv')

