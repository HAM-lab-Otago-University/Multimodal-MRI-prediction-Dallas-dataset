#!/usr/bin/env python
# coding: utf-8

# ## Load fMRI contrast

# In[1]:


import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


# In[2]:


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
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet


# In[3]:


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

    # A place to store correlation data frames from each fold for this contrast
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

    # Prepare for ElasticNet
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
    contrast_output_path = f'/your_path/fmri-scenes-{contrast}_G_kfolds'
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

    # Run ElasticNet
    seed = 42

    for fold in range(5):
        fold_path = f'{contrast_output_path}/fold_{fold}'
        
        fmri_train, fmri_test = fmri_train_data[fold], fmri_test_data[fold]
        y_train, y_test = cog_train_data[fold], cog_test_data[fold]

        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(fmri_train), columns=fmri_train.columns)
        X_test = pd.DataFrame(scaler.transform(fmri_test), columns=fmri_test.columns)

        with open(f'{fold_path}/scaler_features_fold_{fold}.pkl', "wb") as f:
            pickle.dump(scaler, f)

        X_train.to_csv(f'{fold_path}/fmri_train_scaled_fold_{fold}.csv', index=False)
        X_test.to_csv(f'{fold_path}/fmri_test_scaled_fold_{fold}.csv', index=False)

        # 2. Initiate and run ElasticNet with a pipeline
        print('Starting ElasticNet')
        parameters = {
            'elasticnet__alpha': np.logspace(-1, 2, 70),
            'elasticnet__l1_ratio': np.linspace(0, 1, 25)
        }
        pipeline = Pipeline([('elasticnet', ElasticNet(random_state=seed))])
        model = GridSearchCV(pipeline, parameters, cv=5, n_jobs=17, verbose=4)

        print(f'Fitting ElasticNet to {contrast} fold {fold}', flush=True)
        model.fit(X_train, y_train.values.ravel())
        
        print(f'Model parameters for fold {fold}:', model.cv_results_['params'])
        print(f'Mean test score for fold {fold}:', model.cv_results_['mean_test_score'])
        print(f'Rank test score for fold {fold}:', model.cv_results_['rank_test_score'])
        print(model)
        
        # Save the best model
        model_path = f'{fold_path}/EN_model_fold_{fold}.pkl'
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        
        # 3. Extract and save coefficients (weights assigned to each predictor)
        best_estim = model.best_estimator_.named_steps['elasticnet']
        coefficients = best_estim.coef_
        coef_df = pd.DataFrame({'Feature': X_train.columns, 'Coefficient': coefficients})
        # Sort by absolute coefficient value
        coef_df = coef_df.reindex(coef_df['Coefficient'].abs().sort_values(ascending=False).index)
        coef_df.to_csv(f'{fold_path}/{contrast}_EN_coefficients_fold_{fold}.csv', index=False)
        print(coef_df)
            
        print(f'Best params in fold {fold} = ', model.best_params_)
        print(f'Best score (neg_mean_absolute_error) in fold {fold} = ', model.best_score_)

        # 4. Predict and save test predictions
        print(f'Predicting cognitive scores on test set for {contrast} fold {fold}...',  flush=True)
        y_pred_test = model.predict(np.array(X_test))
        pd.DataFrame(y_pred_test, columns=[f'g_pred_test_{contrast}']).to_csv(f'{fold_path}/{contrast}_g_pred_test_fold_{fold}.csv', index=False)
        
        # 5. Predict and save train predictions
        print(f'Predicting cognitive scores on train set for {contrast} fold {fold}...',  flush=True)
        y_pred_train = model.predict(np.array(X_train))
        pd.DataFrame(y_pred_train, columns=[f'g_pred_train_{contrast}']).to_csv(f'{fold_path}/{contrast}_g_pred_train_fold_{fold}.csv', index=False)

        # 6. Calculate test performance metrics
        fold_result_test = {
            'Fold': fold,
            'Modality': contrast,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'MAE': mean_absolute_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'R2': r2_score(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'Pearson r': pearsonr(np.squeeze(y_test), np.squeeze(y_pred_test))[0]
        }

        results_df_test = pd.DataFrame([fold_result_test])
        results_df_test.to_csv(f'{contrast_output_path}/fold_{fold}/{contrast}_fold_{fold}_EN_result_test.csv', mode='a', index=False, header=not os.path.exists(f'{contrast_output_path}/fold_{fold}/{contrast}_fold_{fold}_EN_result_test.csv'))
        
        # 7. Calculate train performance metrics
        fold_result_train = {
            'Fold': fold,
            'Modality': contrast,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'MAE': mean_absolute_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'R2': r2_score(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'Pearson r': pearsonr(np.squeeze(y_train), np.squeeze(y_pred_train))[0]
        }

        results_df_train = pd.DataFrame([fold_result_train])
        results_df_train.to_csv(f'{contrast_output_path}/fold_{fold}/{contrast}_fold_{fold}_EN_result_train.csv', mode='a', index=False, header=not os.path.exists(f'{contrast_output_path}/fold_{fold}/{contrast}_fold_{fold}_EN_result_train.csv'))
        
        # Store the current fold's result in the dictionary 
        model_result_test[fold] = fold_result_test
        model_result_train[fold] = fold_result_train
    
    # After all 5 folds, store the entire list of correlation DataFrames in a dictionary
    df_res_test = pd.DataFrame.from_dict(model_result_test, orient='index')
    df_res_train = pd.DataFrame.from_dict(model_result_train, orient='index')

    df_res_test.to_csv(f'{contrast_output_path}/{contrast}_EN_result_test.csv', index=False)
    df_res_train.to_csv(f'{contrast_output_path}/{contrast}_EN_result_train.csv', index=False)
    
    results_all_modalities_test[contrast] = df_res_test
    results_all_modalities_train[contrast] = df_res_train


# In[ ]:


aggregated_results = []
for modality, fold_dfs in results_all_modalities_test.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_test = pd.concat(aggregated_results, axis=1).T
fin_test.to_csv('/your_path/EN_fMRI_scenes-task_test.csv')


# In[ ]:


aggregated_results = []
for modality, fold_dfs in results_all_modalities_train.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_train = pd.concat(aggregated_results, axis=1).T
fin_train.to_csv('/your_path/EN_fMRI_scenes-task_train.csv')

