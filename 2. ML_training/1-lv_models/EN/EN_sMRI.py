#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import os


# # Match G-score, MRI data and IDs

# In[2]:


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


CorticalThickness = pd.read_csv('/your_path/CorticalThickness.csv')
GMVolume = pd.read_csv('/your_path/CorticalVolume.csv')
SurfaceArea = pd.read_csv('/your_path/CorticalSurfaceArea.csv')
SubcorticalVolume = pd.read_csv('/your_path/SubcorticalVolume.csv')
GlobalVariables = pd.read_csv('/your_path/Global.csv')

mri_dfs = {
    "CorticalThickness": CorticalThickness,
    "GMVolume": GMVolume,
    "SurfaceArea": SurfaceArea,
    "SubcorticalVolume": SubcorticalVolume,
    "GlobalVariables": GlobalVariables
}


for df in mri_dfs.values():
    df.rename(columns={"SubjectID": "Subject"}, inplace = True)
    df.dropna(inplace = True)


# Dictionary to store results for each modality
modality_data = {}

for modality, df in mri_dfs.items():
    # Initialise data structures for this modality
    modality_data[modality] = {
        "mri_train_id": [],
        "mri_test_id": [],
        "mri_train_data": [],
        "mri_test_data": [],
        "cog_train_data": [],
        "cog_test_data": []
    }
    
    for fold in range(5):
        train = train_ids[fold]
        test = test_ids[fold]
        
        # Assign MRI values to each fold subset
        train_mri = train.merge(df, on='Subject', how='left')
        test_mri = test.merge(df, on='Subject', how='left')
        
        # Drop missing values
        train_mri_na = train_mri.dropna(ignore_index=True)
        test_mri_na = test_mri.dropna(ignore_index=True)
        
        # Select first column with IDs
        train_id = pd.DataFrame(train_mri_na.iloc[:, 0])
        test_id = pd.DataFrame(test_mri_na.iloc[:, 0])
        
        # Store MRI data and IDs for export
        modality_data[modality]["mri_train_id"].append(train_id)
        modality_data[modality]["mri_test_id"].append(test_id)
        modality_data[modality]["mri_train_data"].append(train_mri_na.iloc[:, 1:])
        modality_data[modality]["mri_test_data"].append(test_mri_na.iloc[:, 1:])
        
        # From cog score data select only those that match with MRI IDs
        cog_train = train_id.merge(train_cog[fold], on='Subject', how='left').iloc[:, 1:]
        cog_test = test_id.merge(test_cog[fold], on='Subject', how='left').iloc[:, 1:]
        
        modality_data[modality]["cog_train_data"].append(cog_train)
        modality_data[modality]["cog_test_data"].append(cog_test)
    
    # Export
    base_path = f'/your_path/{modality}_G_kfolds'
    for fold in range(5):
        # Define the folder path for the current fold
        fold_path = f'{base_path}/fold_{fold}'
        # Create the folder if it doesn't exist
        os.makedirs(fold_path, exist_ok=True)
        
        # Save the data to CSV files
        modality_data[modality]["mri_train_id"][fold].to_csv(f'{fold_path}/train_id_fold_{fold}.csv', index=False)
        modality_data[modality]["mri_test_id"][fold].to_csv(f'{fold_path}/test_id_fold_{fold}.csv', index=False)
        modality_data[modality]["mri_train_data"][fold].to_csv(f'{fold_path}/mri_train_fold_{fold}.csv', index=False)
        modality_data[modality]["mri_test_data"][fold].to_csv(f'{fold_path}/mri_test_fold_{fold}.csv', index=False)
        modality_data[modality]["cog_train_data"][fold].to_csv(f'{fold_path}/G_train_fold_{fold}.csv', index=False)
        modality_data[modality]["cog_test_data"][fold].to_csv(f'{fold_path}/G_test_fold_{fold}.csv', index=False)


# # Run ElasticNet: MRI predict G score

# In[7]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from scipy import stats
from scipy.stats import pearsonr

from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet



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
    base_path = f'/your_path/{modality}_G_kfolds'
    
    # Create the main folder for this modality if needed
    os.makedirs(base_path, exist_ok=True)
    
    # Loop through the 5 folds
    for fold in range(5):
        print(f"--- {modality} | Fold {fold} ---")
        
        # Extract the training/test data for MRI and cognition
        mri_train = data_dict["mri_train_data"][fold]
        mri_test = data_dict["mri_test_data"][fold]
        y_train = data_dict["cog_train_data"][fold]
        y_test = data_dict["cog_test_data"][fold]
        
        # (Optional) If you want IDs, you can also do:
        # mri_train_id = data_dict["mri_train_id"][fold]
        # mri_test_id = data_dict["mri_test_id"][fold]
        
        # 1. Scale features
        scaler_features = StandardScaler()
        X_train = pd.DataFrame(
            scaler_features.fit_transform(mri_train), 
            columns=mri_train.columns
        )
        X_test = pd.DataFrame(
            scaler_features.transform(mri_test), 
            columns=mri_test.columns
        )
        
        # Save the scaler
        scaler_path = f'{base_path}/fold_{fold}/scaler_features_fold_{fold}.pkl'
        os.makedirs(f'{base_path}/fold_{fold}', exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler_features, f)   
        
        # Export scaled MRI features
        X_train.to_csv(f'{base_path}/fold_{fold}/mri_train_scaled_fold_{fold}.csv', index=False)
        X_test.to_csv(f'{base_path}/fold_{fold}/mri_test_scaled_fold_{fold}.csv', index=False)

        # 2. Initiate and run ElasticNet with a pipeline
        print('Starting ElasticNet')
        parameters = {
            'elasticnet__alpha': np.logspace(-1, 2, 70),
            'elasticnet__l1_ratio': np.linspace(0, 1, 25)
        }
        pipeline = Pipeline([('elasticnet', ElasticNet(random_state=seed))])
        model = GridSearchCV(pipeline, parameters, cv=5, n_jobs=17, verbose=4)

        print(f'Fitting ElasticNet to {modality} fold {fold}', flush=True)
        model.fit(X_train, y_train.values.ravel())
        
        print(f'Model parameters for fold {fold}:', model.cv_results_['params'])
        print(f'Mean test score for fold {fold}:', model.cv_results_['mean_test_score'])
        print(f'Rank test score for fold {fold}:', model.cv_results_['rank_test_score'])
        print(model)
        
        # Save the best model
        model_path = f'{base_path}/fold_{fold}/EN_model_fold_{fold}.pkl'
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        
        # 3. Extract and save coefficients (weights assigned to each predictor)
        best_estim = model.best_estimator_.named_steps['elasticnet']
        coefficients = best_estim.coef_
        coef_df = pd.DataFrame({'Feature': X_train.columns, 'Coefficient': coefficients})
        # Sort by absolute coefficient value
        coef_df = coef_df.reindex(coef_df['Coefficient'].abs().sort_values(ascending=False).index)
        coef_df.to_csv(f'{base_path}/fold_{fold}/{modality}_EN_coefficients_fold_{fold}.csv', index=False)
        print(coef_df)
            
        print(f'Best params in fold {fold} = ', model.best_params_)
        print(f'Best score (neg_mean_absolute_error) in fold {fold} = ', model.best_score_)

        # 4. Predict and save test predictions
        print(f'Predicting cognitive scores on test set for {modality} fold {fold}...',  flush=True)
        y_pred_test = model.predict(np.array(X_test))
        pd.DataFrame(y_pred_test, columns=[f'g_pred_test_{modality}']).to_csv(f'{base_path}/fold_{fold}/{modality}_g_pred_test_fold_{fold}.csv', index=False)
        
        # 5. Predict and save train predictions
        print(f'Predicting cognitive scores on train set for {modality} fold {fold}...',  flush=True)
        y_pred_train = model.predict(np.array(X_train))
        pd.DataFrame(y_pred_train, columns=[f'g_pred_train_{modality}']).to_csv(f'{base_path}/fold_{fold}/{modality}_g_pred_train_fold_{fold}.csv', index=False)

        # 6. Calculate test performance metrics
        fold_result_test = {
            'Fold': fold,
            'Modality': modality,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'MAE': mean_absolute_error(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'R2': r2_score(np.squeeze(y_test), np.squeeze(y_pred_test)),
            'Pearson r': pearsonr(np.squeeze(y_test), np.squeeze(y_pred_test))[0]
        }

        results_df_test = pd.DataFrame([fold_result_test])
        results_df_test.to_csv(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_EN_result_test.csv', mode='a', index=False, header=not os.path.exists(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_EN_result_test.csv'))
        
        # 7. Calculate train performance metrics
        fold_result_train = {
            'Fold': fold,
            'Modality': modality,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'MAE': mean_absolute_error(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'R2': r2_score(np.squeeze(y_train), np.squeeze(y_pred_train)),
            'Pearson r': pearsonr(np.squeeze(y_train), np.squeeze(y_pred_train))[0]
        }

        results_df_train = pd.DataFrame([fold_result_train])
        results_df_train.to_csv(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_EN_result_train.csv', mode='a', index=False, header=not os.path.exists(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_EN_result_train.csv'))
        
        # Store the current fold's result in the dictionary 
        model_result_test[fold] = fold_result_test
        model_result_train[fold] = fold_result_train
    
    # After all 5 folds, store the entire list of correlation DataFrames in a dictionary
    df_res_test = pd.DataFrame.from_dict(model_result_test, orient='index')
    df_res_train = pd.DataFrame.from_dict(model_result_train, orient='index')

    df_res_test.to_csv(f'{base_path}/{modality}_EN_result_test.csv', index=False)
    df_res_train.to_csv(f'{base_path}/{modality}_EN_result_train.csv', index=False)
    
    results_all_modalities_test[modality] = df_res_test
    results_all_modalities_train[modality] = df_res_train


aggregated_results = []
for modality, fold_dfs in results_all_modalities_test.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_test = pd.concat(aggregated_results, axis=1).T
fin_test.to_csv('/your_path/EN_MRI_RegrConf_test.csv')



aggregated_results = []
for modality, fold_dfs in results_all_modalities_train.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_train = pd.concat(aggregated_results, axis=1).T
fin_train.to_csv('/your_path/EN_MRI_RegrConf_train.csv')

