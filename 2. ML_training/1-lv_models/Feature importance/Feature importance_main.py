#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import os
import glob
import re


modality_options = {
    'MRI': ['CorticalThickness', 'GMVolume', 'SurfaceArea', 'SubcorticalVolume', 'GlobalVariables'],
    'connectivity': ['resting_state', 'task_scenes', 'task_words'],
    'fMRI': ['scenes-all_imag', 'scenes-remembering', 'words-difficulty', 'words-task'],
    'ASL': ['HCP_all_cbf', 'HCP_gm_cbf', 'HCP_wm_cbf', 'Tian_all_cbf', 'Tian_gm_cbf', 'Tian_wm_cbf',  'Glasser_wm_cbf', 'Glasser_gm_cbf', 'Glasser_all_cbf'],
    'DTI': ['FA', 'length', 'MD', 'slCount',
            'radius2_meanlengthconnectome_4S156Parcels',
            'radius2_meanlengthconnectome_4S256Parcels',
            'radius2_meanlengthconnectome_4S456Parcels',
            'radius2_meanlengthconnectome_Gordon333Ext',
            'sift_invnodevol_radius2_countconnectome_4S156Parcels',
            'sift_invnodevol_radius2_countconnectome_4S256Parcels',
            'sift_invnodevol_radius2_countconnectome_4S456Parcels',
            'sift_invnodevol_radius2_countconnectome_Gordon333Ext',
            'sift_radius2_countconnectome_4S156Parcels',
            'sift_radius2_countconnectome_4S256Parcels',
            'sift_radius2_countconnectome_4S456Parcels',
            'sift_radius2_countconnectome_Gordon333Ext']
}

ML_models = ['RandomForest', 'ElasticNet', 'XGboost', 'PLS', 'KernelRidgeRegression']
data_types = ['MRI', 'connectivity', 'fMRI', 'ASL', 'DTI']

def best_model(data_type, submodal):
    models = ['PLS', 'RandomForest', 'XGboost', 'ElasticNet', 'KernelRidgeRegression']
    dfs = {}
    # regex pattern to match filenames ending with 'result_train.csv'
    pattern = re.compile(r'result_test\.csv$')
    for model in models:
        # First, use glob to list all CSV files in the target directory.
        file_pattern = f'/your_path/{model}/{data_type}/*{submodal}*/*.csv'
            
        all_files = glob.glob(file_pattern)
        # Filter files using the regex pattern.
        target_files = [file for file in all_files if pattern.search(file)]
        
        for file in target_files:
            metrics = pd.read_csv(file, usecols=['Fold', 'MAE', 'R2', 'Pearson r'])
            dfs[model] = metrics
            
    df_combined = pd.concat(dfs, names=['Model']).reset_index(level=0)
    df_combined.reset_index(inplace = True, drop =True)

    df_agg = pd.pivot_table(df_combined, values=['MAE', 'R2', 'Pearson r'], index='Model', aggfunc='mean')
    print(submodal, len(df_agg))
    # Find the model with the highest R²
    best_model = df_agg['Pearson r'].idxmax()
    best_cor = round(df_agg.loc[best_model, 'Pearson r'], 2)
    
    return best_model, best_cor

model_perf = {}

# Collect best model info per submodality
for data_type in modality_options:
    model_perf[data_type] = {}
    for submodal in modality_options[data_type]:
        try:
            df = best_model(data_type, submodal)
            model_perf[data_type][submodal] = df
        except Exception as e:
            print(f"An exception occurred for {data_type}, {submodal}: {e}")
            continue

path = '/your_path/'


# ## MRI features


MRI_feature = {}
data_type = 'MRI'

# Load and concatenate test data for each MRI submodality
for submodal in model_perf[data_type]:
    best_model_name = model_perf[data_type][submodal][0] 
    dfs = []
    for fold in range(5):
        base_path = f'{path}{best_model_name}/{data_type}/{submodal}/fold_{fold}'
        try:
            ids = pd.read_csv(f'{base_path}/test_id_fold_{fold}.csv')
            g_pred = pd.read_csv(f'{base_path}/{submodal}_g_pred_test_fold_{fold}.csv')
            g_pred.columns = ['g']
            features = pd.read_csv(f'{base_path}/mri_test_scaled_fold_{fold}.csv')
            combined_df = pd.concat([ids, g_pred, features], axis=1)
            dfs.append(combined_df)
        except Exception as e:
            print(f"Failed to load fold {fold} for {submodal}: {e}")
            continue
    if dfs:
        MRI_feature[submodal] = pd.concat(dfs, ignore_index=True)

MRI_feature['SubcorticalVolume']['Left-WM-hypointensities'].describe()

# Compute correlation of features with 'g'
MRI_g_correlations = {}
for submodal, df in MRI_feature.items():
    try:
        df_numeric = df.drop(columns=['Subject']) 
        corr_matrix = df_numeric.corr()
        g_correlations = corr_matrix['g'].drop('g')
        MRI_g_correlations[submodal] = g_correlations
    except Exception as e:
        print(f"Correlation failed for {submodal}: {e}")

for key, value in MRI_g_correlations.items():
    df = pd.DataFrame(MRI_g_correlations[key])
    df.to_csv(f'/your_path/{key}_FI.csv')


MRI_g_correlations = {}
for submodal, df in MRI_feature.items():
    try:
        # Drop non-numeric column 'Subject'
        df_numeric = df.drop(columns=['Subject'])
        corr_matrix = df_numeric.corr()
        # Get correlations between 'g' and all other features
        g_correlations = corr_matrix['g'].drop('g')
        
        # Sample size and standard error for Fisher's z-transform
        n = df_numeric.shape[0]
        se = 1 / np.sqrt(n - 3)
        
        # Prepare a results DataFrame
        results = pd.DataFrame(index=g_correlations.index, columns=['g', 'CI_lower', 'CI_upper'])
        
        for feature in g_correlations.index:
            r = g_correlations.loc[feature]
            # Fisher transformation (np.arctanh is equivalent to 0.5 * ln((1+r)/(1-r)))
            z = np.arctanh(r)
            # Compute the z confidence interval
            z_lower = z - 1.96 * se
            z_upper = z + 1.96 * se
            # Back-transform to the correlation scale using tanh
            r_lower = np.tanh(z_lower)
            r_upper = np.tanh(z_upper)
            results.loc[feature] = [r, r_lower, r_upper]
            
        MRI_g_correlations[submodal] = results
    except Exception as e:
        print(f"Correlation failed for {submodal}: {e}")


# ## fMRI

fMRI_feature = {}
data_type = 'fMRI'

# Load and concatenate test data for each MRI submodality
for submodal in model_perf[data_type]:
    best_model_name = model_perf[data_type][submodal][0] 
    dfs = []
    for fold in range(5):
        base_path = f'{path}{best_model_name}/{data_type}/{data_type}-{submodal}_G_kfolds/fold_{fold}'
        try:
            ids = pd.read_csv(f'{base_path}/test_id_fold_{fold}.csv')
            #g_pred = pd.read_csv(f'{base_path}/{submodal}_g_pred_test_fold_{fold}.csv')
            g_pred_path = glob.glob(f'{base_path}/*_g_pred_test_fold_{fold}.csv')[0]
            g_pred = pd.read_csv(g_pred_path)
            g_pred.columns = ['g']

            features = pd.read_csv(f'{base_path}/fmri_test_scaled_fold_{fold}.csv')
            combined_df = pd.concat([ids, g_pred, features], axis=1)
            dfs.append(combined_df)
        except Exception as e:
            print(f"Failed to load fold {fold} for {submodal}: {e}")
            continue
    if dfs:
        fMRI_feature[submodal] = pd.concat(dfs, ignore_index=True)

# Compute correlation of features with 'g'
fMRI_g_correlations = {}
for submodal, df in fMRI_feature.items():
    try:
        df_numeric = df.drop(columns=['Subject']) 
        corr_matrix = df_numeric.corr()
        g_correlations = corr_matrix['g'].drop('g')
        fMRI_g_correlations[submodal] = g_correlations
    except Exception as e:
        print(f"Correlation failed for {submodal}: {e}")

for key, value in fMRI_g_correlations.items():
    df = pd.DataFrame(fMRI_g_correlations[key])
    df.to_csv(f'/your_path/contrast_{key}_FI.csv')


# ## Connectivity

connect_feature = {}
data_type = 'connectivity'

# Load and concatenate test data for each MRI submodality
for submodal in model_perf[data_type]:
    best_model_name = model_perf[data_type][submodal][0] 
    dfs = []
    for fold in range(5):
        base_path = f'{path}{best_model_name}/{data_type}/{data_type}-{submodal}/fold_{fold}'
        try:
            ids = pd.read_csv(f'{base_path}/test_id_fold_{fold}.csv')
            g_pred = pd.read_csv(f'{base_path}/G_test_fold_{fold}.csv')
            features = pd.read_csv(f'{base_path}/fmri_test_scaled_fold_{fold}.csv')
            combined_df = pd.concat([ids, g_pred, features], axis=1)
            dfs.append(combined_df)
        except Exception as e:
            print(f"Failed to load fold {fold} for {submodal}: {e}")
            continue
    if dfs:
        connect_feature[submodal] = pd.concat(dfs, ignore_index=True)

# Compute correlation of features with 'g'
connect_g_correlations = {}
for submodal, df in connect_feature.items():
    try:
        df_numeric = df.drop(columns=['Subject']) 
        corr_matrix = df_numeric.corr()
        g_correlations = corr_matrix['g'].drop('g')
        connect_g_correlations[submodal] = g_correlations
    except Exception as e:
        print(f"Correlation failed for {submodal}: {e}")


# ## ASL


ASL_feature = {}
data_type = 'ASL'

# Load and concatenate test data for each MRI submodality
for submodal in model_perf[data_type]:
    best_model_name = model_perf[data_type][submodal][0] 
    dfs = []
    for fold in range(5):
        base_path = f'{path}{best_model_name}/{data_type}/{submodal}/fold_{fold}'
        try:
            ids = pd.read_csv(f'{base_path}/test_id_fold_{fold}.csv')
            g_pred = pd.read_csv(f'{base_path}/{submodal}_g_pred_test_fold_{fold}.csv')
            g_pred.columns = ['g']
            features = pd.read_csv(f'{base_path}/{submodal}_test_scaled_fold_{fold}.csv')
            combined_df = pd.concat([ids, g_pred, features], axis=1)
            dfs.append(combined_df)
        except Exception as e:
            print(f"Failed to load fold {fold} for {submodal}: {e}")
            continue
    if dfs:
        ASL_feature[submodal] = pd.concat(dfs, ignore_index=True)

# Compute correlation of features with 'g'
ASL_g_correlations = {}
for submodal, df in ASL_feature.items():
    try:
        df_numeric = df.drop(columns=['Subject']) 
        corr_matrix = df_numeric.corr()
        g_correlations = corr_matrix['g'].drop('g')
        ASL_g_correlations[submodal] = g_correlations
    except Exception as e:
        print(f"Correlation failed for {submodal}: {e}")

