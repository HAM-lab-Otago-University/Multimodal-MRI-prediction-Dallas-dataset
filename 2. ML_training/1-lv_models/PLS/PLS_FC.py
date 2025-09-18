#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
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
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor


# In[3]:


def gather_contrast_files(base_path, file_pattern):
    """
    Gathers all files matching the specified pattern within subdirectories.

    Parameters:
    - base_path (str): The root directory to search within.
    - file_pattern (str): The file pattern to match.

    Returns:
    - List of file paths matching the pattern.
    """
    # Use Path to handle directory paths
    base_dir = Path(base_path)
    
    # Ensure the base path exists
    if not base_dir.exists():
        raise FileNotFoundError(f"The base path '{base_path}' does not exist.")
    
    # Search for matching files in subdirectories
    files = list(base_dir.rglob(file_pattern))
    pathes = [str(f) for f in files]
    return pathes


# In[4]:


def flatten_corr_matrix(matrix_df):
    """
    Flatten a symmetric correlation matrix by taking either the lower or upper triangle 
    (excluding the diagonal) into a 1D vector, and record the corresponding brain area pairs.
    
    Parameters
    ----------
    matrix_df : pd.DataFrame
        A symmetric correlation matrix with brain area labels as both the index and columns.
        
    Returns
    -------
    flat_matrix : pd.DataFrame
        The flattened vector containing the connectivity values.
        Index is the pair of brain areas corresponding to each value .
    """
    tri_indices = np.tril_indices_from(matrix_df, k=-1)  # k=-1 excludes the diagonal

    # Extract the flat vector from the matrix
    flat_vector = matrix_df.values[tri_indices]
    
    # Extracting brain areas:
    brain_areas = matrix_df.columns.tolist()
    
    # Create a list of tuples, each containing the pair of brain areas for the corresponding value.
    region_pairs = [(brain_areas[i], brain_areas[j]) for i, j in zip(tri_indices[0], tri_indices[1])]
    
    # Create df with connectivity values, set the pairs of brain areas as an index
    flat_matrix = pd.DataFrame(flat_vector, index=region_pairs).T
    
    #return flat_matrix
    return flat_matrix


# # Count files

# In[5]:


task_dict = {'resting_state': 'rest', 'task_scenes': 'Scenes', 'task_VV': 'VentralVisual', 'task_words': 'Words'}


# In[6]:


length_dict={}
runs=['1', '2', '3', "both_runs", 'all_runs']
for con_type, task in task_dict.items():
    for run in runs:
        # Base directory
        base_path = f'/your_path/connectivity_{con_type}/'
        # File pattern to match
        file_pattern = f"sub-*wave*/sub-*wave*_task-{task}_run-{run}_space-fsLR_atlas-Glasser_desc-censored_measure-pearsoncorrelation_conmat.tsv"
        # Gather files
        uncensored_list = gather_contrast_files(base_path, file_pattern)
        if task not in length_dict:
            length_dict[task] = {}
        length_dict[task][run] = len(uncensored_list)
count = pd.DataFrame.from_dict(length_dict, orient='index')
count

info_dict = {'resting_state': {'rest':'1'}}


# Dictionary to store results for each type of connectivity
pls_results_dict = {}

for con_type, inner_dict in info_dict.items():
    for task, run in inner_dict.items():
        # Base directory
        base_path = f'/your_path/connectivity_{con_type}/'
        # File pattern to match
        file_pattern = f"sub-*wave*/sub-*wave*_task-{task}_run-{run}_space-fsLR_atlas-Glasser_desc-censored_measure-pearsoncorrelation_conmat.tsv"
        # Gather files
        files = gather_contrast_files(base_path, file_pattern)

        # Load connectivity data
        dfs = []
        sub = []

        for file_path in files:
            participant_id = os.path.basename(os.path.dirname(file_path))
            matrix = pd.read_csv(file_path, index_col=0)
            flat = flatten_corr_matrix(matrix)
            dfs.append(flat)
            sub.append(participant_id)

        # Concatenate data into a single DataFrame
        connect_df = pd.concat(dfs, ignore_index=True)
        connect_df['Subject'] = sub
        connect_df.set_index('Subject', inplace=True)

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
            train_fmri = train.merge(connect_df, on='Subject', how='left').dropna(ignore_index=True)
            test_fmri = test.merge(connect_df, on='Subject', how='left').dropna(ignore_index=True)
    
            fmri_train_id.append(pd.DataFrame(train_fmri.iloc[:, 0]))
            fmri_test_id.append(pd.DataFrame(test_fmri.iloc[:, 0]))
            fmri_train_data.append(train_fmri.iloc[:, 1:])
            fmri_test_data.append(test_fmri.iloc[:, 1:])
    
            cog_train_data.append(fmri_train_id[fold].merge(train_cog[fold], on='Subject', how='left').iloc[:, 1:])
            cog_test_data.append(fmri_test_id[fold].merge(test_cog[fold], on='Subject', how='left').iloc[:, 1:])
    
        # Export data
        connect_output_path = f'/your_path/PLS_connectivity-{con_type}_G_kfolds'
        os.makedirs(connect_output_path, exist_ok=True)
    
        for fold in range(5):
            fold_path = f'{connect_output_path}/fold_{fold}'
            os.makedirs(fold_path, exist_ok=True)
    
            fmri_train_id[fold].to_csv(f'{fold_path}/train_id_fold_{fold}.csv', index=False)
            fmri_test_id[fold].to_csv(f'{fold_path}/test_id_fold_{fold}.csv', index=False)
            fmri_train_data[fold].to_csv(f'{fold_path}/fmri_train_fold_{fold}.csv', index=False)
            fmri_test_data[fold].to_csv(f'{fold_path}/fmri_test_fold_{fold}.csv', index=False)
            cog_train_data[fold].to_csv(f'{fold_path}/G_train_fold_{fold}.csv', index=False)
            cog_test_data[fold].to_csv(f'{fold_path}/G_test_fold_{fold}.csv', index=False)

        # Run PLS
        seed = 42
        pls_result = []
    
        for fold in range(5):
            fold_path = f'{connect_output_path}/fold_{fold}'
            
            fmri_train, fmri_test = fmri_train_data[fold], fmri_test_data[fold]
            y_train, y_test = cog_train_data[fold], cog_test_data[fold]
    
            scaler = StandardScaler()
            X_train = pd.DataFrame(scaler.fit_transform(fmri_train), columns=fmri_train.columns)
            X_test = pd.DataFrame(scaler.transform(fmri_test), columns=fmri_test.columns)
    
            with open(f'{fold_path}/scaler_features_fold_{fold}.pkl', "wb") as f:
                pickle.dump(scaler, f)
    
            X_train.to_csv(f'{fold_path}/fmri_train_scaled_fold_{fold}.csv', index=False)
            X_test.to_csv(f'{fold_path}/fmri_test_scaled_fold_{fold}.csv', index=False)
    
            parameters = {'n_components': range(1, np.array(X_train).shape[1] + 1)}
            pls = PLSRegression()
            model = GridSearchCV(pls, parameters, scoring='neg_mean_absolute_error', cv=KFold(10, shuffle=True, random_state=seed), verbose=4, n_jobs=17)
    
            print(f"Fitting PLS for {task} - Fold {fold}")
            model.fit(np.array(X_train), np.array(y_train))
    
            with open(f'{fold_path}/pls_model_fold_{fold}.pkl', "wb") as f:
                pickle.dump(model, f)
    
            y_pred_test = model.predict(np.array(X_test))
            pd.DataFrame(y_pred_test, columns=y_test.columns).to_csv(f'{fold_path}/fmri_pred_g_fold_{fold}.csv', index=False)
    
            # Compute performance metrics
            target_names = y_test.columns.to_list()
            correlations = {name: [fold, *pearsonr(y_test.to_numpy()[:, i], y_pred_test[:, i]), r2_score(y_test.to_numpy()[:, i], y_pred_test[:, i]), mean_absolute_error(y_test.to_numpy()[:, i], y_pred_test[:, i]), model.best_params_]
                            for i, name in enumerate(target_names)}
    
            correlations_df = pd.DataFrame(correlations, index=["Fold", "Correlation", "P-value", "R-squared", "MSE", "n components"]).T
            pls_result.append(correlations_df)
    
        # Store results
        pls_results_dict[task] = pls_result
        print(f"Finished processing RS: {task}")


# In[ ]:


con_dict={}
for con_type, inner_dict in info_dict.items():
    for task, run in inner_dict.items():
        connect_output_path = f'/your_path/PLS_connectivity-{con_type}_G_kfolds'
        
        # Combine all fold results into one DataFrame
        pls_result_df = pd.concat(pls_results_dict[task], ignore_index=True)
        pd.set_option('display.float_format', '{:.3f}'.format)
        pls_result_df.to_csv(f'{connect_output_path}/pls_result_{task}_df.csv', index=False)
    
        # Compute and print mean of selected metrics
        # (Correlation, R-squared, MSE) across folds for quick reference
        metric_means = pls_result_df[['Correlation', 'R-squared', 'MSE']].mean()
        con_dict[task] = metric_means
        pd.DataFrame({'metric':metric_means.index, 'values':metric_means.values}).to_csv(f'{connect_output_path}/pls_result_{task}_agg_df.csv', index=False)

