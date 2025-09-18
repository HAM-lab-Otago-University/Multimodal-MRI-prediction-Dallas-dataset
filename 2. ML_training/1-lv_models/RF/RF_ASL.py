#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import os
import glob


# # Match G-score, ASL data and IDs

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


# In[3]:


atlases=["Gordon", "Tian", "HCP", "Glasser", "4S1056Parcels", "4S956Parcels", "4S856Parcels", 
         "4S756Parcels", "4S656Parcels", "4S556Parcels", "4S456Parcels", "4S356Parcels", 
         "4S256Parcels", "4S156Parcels"]


measure=["wm", "gm", "all"]


modalities = [f"{atlas}_{m}_cbf" for atlas in atlases for m in measure]
print(modalities)


asl_dfs = {}
for modality in modalities:
    df = pd.read_csv(f'/your_path/{modality}.csv')
    asl_dfs[modality] = df



for key, df in asl_dfs.items():
    print(key, df.shape)


atlases_to_keep = ['Glasser_wm_cbf', 'Glasser_gm_cbf', 'Glasser_all_cbf']
asl_dfs_keep = {key: asl_dfs[key] for key in atlases_to_keep if key in asl_dfs}


asl_dfs_keep.keys()


# load QC data
conf_data = pd.read_csv(f'/your_path/confounds.csv', sep = ',')
conf_data

# Dictionary to store results for each modality
modality_data = {}

for modality, df in asl_dfs_keep.items():
    # Initialise data structures for this modality
    modality_data[modality] = {
        "asl_train_id": [],
        "asl_test_id": [],
        "asl_train_data": [],
        "asl_test_data": [],
        "cog_train_data": [],
        "cog_test_data": [],
        "conf_train_data": [],
        "conf_test_data": []
    }
    
    for fold in range(5):
        train = train_ids[fold]
        test = test_ids[fold]
        
        # Assign ASL values to each fold subset
        train_asl = train.merge(df, on='Subject', how='inner')
        test_asl = test.merge(df, on='Subject', how='inner')

        train_asl_na = train_asl.copy()
        test_asl_na = test_asl.copy()
        
        # Select first column with IDs
        train_id = pd.DataFrame(train_asl_na.iloc[:, 0])
        test_id = pd.DataFrame(test_asl_na.iloc[:, 0])
        
        # Store ASL data and IDs for export
        modality_data[modality]["asl_train_id"].append(train_id)
        modality_data[modality]["asl_test_id"].append(test_id)
        modality_data[modality]["asl_train_data"].append(train_asl_na.iloc[:, 1:])
        modality_data[modality]["asl_test_data"].append(test_asl_na.iloc[:, 1:])
        
        # From cog score data select only those that match with ASL IDs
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
        modality_data[modality]["asl_train_id"][fold].to_csv(f'{fold_path}/train_id_fold_{fold}.csv', index=False)
        modality_data[modality]["asl_test_id"][fold].to_csv(f'{fold_path}/test_id_fold_{fold}.csv', index=False)
        modality_data[modality]["asl_train_data"][fold].to_csv(f'{fold_path}/{modality}_train_fold_{fold}.csv', index=False)
        modality_data[modality]["asl_test_data"][fold].to_csv(f'{fold_path}/{modality}_test_fold_{fold}.csv', index=False)
        modality_data[modality]["cog_train_data"][fold].to_csv(f'{fold_path}/G_train_fold_{fold}.csv', index=False)
        modality_data[modality]["cog_test_data"][fold].to_csv(f'{fold_path}/G_test_fold_{fold}.csv', index=False)
        modality_data[modality]["conf_train_data"][fold].to_csv(f'{fold_path}/conf_train_fold_{fold}.csv', index=False)
        modality_data[modality]["conf_test_data"][fold].to_csv(f'{fold_path}/conf_test_fold_{fold}.csv', index=False)



from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor


# In[2]:


# Use RandomForestRegressor as the estimator.
rf_estimator = RandomForestRegressor(n_estimators=100, random_state=42)

imputer = IterativeImputer(
    estimator=rf_estimator, 
    max_iter=10, 
    random_state=42
)



# Define ConfoundRegressor: Linear Model
def confound_regressor(target_train, target_test, features_train, features_test, confounds_train, confounds_test):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    # Fit the imputer on the training set only
    features_train_imputed = imputer.fit_transform(features_train)
    # Transform the test set with the same imputer
    features_test_imputed = imputer.transform(features_test)
    
    # Scale targets
    scaler_targets = StandardScaler()
    target_train = scaler_targets.fit_transform(target_train)
    target_test = scaler_targets.transform(target_test)
    
    # Scale features
    scaler_features = StandardScaler()
    features_train = scaler_features.fit_transform(features_train_imputed)
    features_test = scaler_features.transform(features_test_imputed)
       
    # Scale confounds (train and test sets)
    scaler_confounds = StandardScaler()
    confounds_train = scaler_confounds.fit_transform(confounds_train)
    confounds_test = scaler_confounds.transform(confounds_test)
        
    model = LinearRegression()

    # Regress age out from features
    model.fit(confounds_train, features_train)
    features_train_pred = model.predict(confounds_train)
    features_train_res = features_train - features_train_pred
 
    features_test_pred = model.predict(confounds_test)
    features_test_res = features_test - features_test_pred
 
    return target_train, target_test, features_train_res, features_test_res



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
        
        # 1. Regress confounds out and extract the training/test data for ASL and cognition
        g_train, g_test, asl_train_res, asl_test_res = confound_regressor(data_dict["cog_train_data"][fold], 
                                                              data_dict["cog_test_data"][fold],
                                                              data_dict["asl_train_data"][fold], 
                                                              data_dict["asl_test_data"][fold],
                                                              data_dict["conf_train_data"][fold],
                                                              data_dict["conf_test_data"][fold])
        X_train = pd.DataFrame(asl_train_res, columns = data_dict["asl_train_data"][fold].columns)
        X_test = pd.DataFrame(asl_test_res, columns = data_dict["asl_test_data"][fold].columns)
        y_train = pd.DataFrame(g_train, columns = data_dict["cog_train_data"][fold].columns)
        y_test = pd.DataFrame(g_test, columns = data_dict["cog_test_data"][fold].columns)

        X_train.to_csv(f'{base_path}/fold_{fold}/{modality}_train_scaled_fold_{fold}.csv', index=False)
        X_test.to_csv(f'{base_path}/fold_{fold}/{modality}_test_scaled_fold_{fold}.csv', index=False)
        y_train.to_csv(f'{base_path}/fold_{fold}/g_train_scaled_fold_{fold}.csv', index=False)
        y_test.to_csv(f'{base_path}/fold_{fold}/g_test_scaled_fold_{fold}.csv', index=False)

        # 2. Initiate and run Random Forest
        print('Starting RF')
        parameters = {'n_estimators': [5000],
                      'max_depth': [1, 2, 3, 4, 5, 6],
                      'max_features': ['sqrt', 'log2']}
        
        rf = RandomForestRegressor(random_state=seed)
        model = GridSearchCV(rf, parameters, cv=5, n_jobs=17, verbose=4)

        print(f'Fitting RF to {modality} fold {fold}', flush=True)
        model.fit(X_train, y_train.values.ravel())
        
        print(f'Model parameters for fold {fold}:', model.cv_results_['params'])
        print(f'Mean test score for fold {fold}:', model.cv_results_['mean_test_score'])
        print(f'Rank test score for fold {fold}:', model.cv_results_['rank_test_score'])
        print(model)
        
        # Save the best model
        model_path = f'{base_path}/fold_{fold}/RF_model_fold_{fold}.pkl'
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        
        # 3. Feature importance
        best_estim = model.best_estimator_
        importances = best_estim.feature_importances_
        feature_imp_df = pd.DataFrame({'Feature': X_train.columns, 'Gini Importance': importances}).sort_values('Gini Importance', ascending=False)
        feature_imp_df.to_csv(f'{base_path}/fold_{fold}/{modality}_RF_feature_importance_Gini_fold_{fold}.csv', index=False)
        print(feature_imp_df)
            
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
        results_df_test.to_csv(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_RF_result_test.csv', mode='a', index=False, header=not os.path.exists(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_RF_result_test.csv'))
        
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
        results_df_train.to_csv(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_RF_result_train.csv', mode='a', index=False, header=not os.path.exists(f'{base_path}/fold_{fold}/{modality}_fold_{fold}_RF_result_train.csv'))
        
        # Store the current fold's result in the dictionary 
        model_result_test[fold] = fold_result_test
        model_result_train[fold] = fold_result_train
    
    # After all 5 folds, store the entire list of correlation DataFrames in a dictionary
    df_res_test = pd.DataFrame.from_dict(model_result_test, orient='index')
    df_res_train = pd.DataFrame.from_dict(model_result_train, orient='index')

    df_res_test.to_csv(f'{base_path}/{modality}_RF_result_test.csv', index=False)
    df_res_train.to_csv(f'{base_path}/{modality}_RF_result_train.csv', index=False)
    
    results_all_modalities_test[modality] = df_res_test
    results_all_modalities_train[modality] = df_res_train


aggregated_results = []
for modality, fold_dfs in results_all_modalities_test.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_test = pd.concat(aggregated_results, axis=1).T
fin_test.to_csv('/your_path/RF_ASL_RegrConf_test.csv')


aggregated_results = []
for modality, fold_dfs in results_all_modalities_train.items():
    metric_means = fold_dfs[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_df = pd.DataFrame({'metric':metric_means.index, f'{modality}':metric_means.values})
    means_df.set_index('metric', inplace = True)
    aggregated_results.append(means_df)
fin_train = pd.concat(aggregated_results, axis=1).T
fin_train.to_csv('your_path/RF_ASL_RegrConf_train.csv')
