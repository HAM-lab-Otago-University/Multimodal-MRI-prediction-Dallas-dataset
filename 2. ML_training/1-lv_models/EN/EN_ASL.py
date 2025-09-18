#!/usr/bin/env python
# coding: utf-8

# In[4]:


import os
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
from sklearn.linear_model import ElasticNet


# In[5]:


seed = 42

modalities = ['Glasser_wm_cbf', 'Glasser_gm_cbf', 'Glasser_all_cbf']
results_all_modalities_test = {}
results_all_modalities_train = {}


for modality in modalities:
    import_path = f'/your_path/{modality}'
    output_path = f'/your_path/{modality}'
    
    model_result_test = {}
    model_result_train = {}

    for fold in range(5):
        # Define the folder path for the current fold
        fold_path = f'{output_path}/fold_{fold}'
        # Create the folder if it doesn't exist
        os.makedirs(fold_path, exist_ok=True)
        
        print(f"--- {modality} | Fold {fold} ---")

        # Load preprocessed data
        X_train = pd.read_csv(f'{import_path}/fold_{fold}/{modality}_train_scaled_fold_{fold}.csv')
        X_test = pd.read_csv(f'{import_path}/fold_{fold}/{modality}_test_scaled_fold_{fold}.csv')
        y_train = pd.read_csv(f'{import_path}/fold_{fold}/g_train_scaled_fold_{fold}.csv')
        y_test = pd.read_csv(f'{import_path}/fold_{fold}/g_test_scaled_fold_{fold}.csv')


        X_train.to_csv(f'{output_path}/fold_{fold}/{modality}_train_scaled_fold_{fold}.csv')
        X_test.to_csv(f'{output_path}/fold_{fold}/{modality}_test_scaled_fold_{fold}.csv')
        y_train.to_csv(f'{output_path}/fold_{fold}/g_train_scaled_fold_{fold}.csv')
        y_test.to_csv(f'{output_path}/fold_{fold}/g_test_scaled_fold_{fold}.csv')
            
        # Initiate and run ElasticNet with a pipeline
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
        model_path = f'{output_path}/fold_{fold}/EN_model_fold_{fold}.pkl'
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        
        # Extract and save coefficients (weights assigned to each predictor)
        best_estim = model.best_estimator_.named_steps['elasticnet']
        coefficients = best_estim.coef_
        coef_df = pd.DataFrame({'Feature': X_train.columns, 'Coefficient': coefficients})
        # Sort by absolute coefficient value
        coef_df = coef_df.reindex(coef_df['Coefficient'].abs().sort_values(ascending=False).index)
        coef_df.to_csv(f'{output_path}/fold_{fold}/{modality}_EN_coefficients_fold_{fold}.csv', index=False)
        print(coef_df)
            
        print(f'Best params in fold {fold} = ', model.best_params_)
        print(f'Best score (neg_mean_absolute_error) in fold {fold} = ', model.best_score_)

        # Predictions
        y_pred_test = model.predict(X_test)
        y_pred_train = model.predict(X_train)

        pd.DataFrame(y_pred_test, columns=[f'g_pred_test_{modality}']).to_csv(
            f'{output_path}/fold_{fold}/{modality}_g_pred_test_fold_{fold}.csv', index=False
        )
        pd.DataFrame(y_pred_train, columns=[f'g_pred_train_{modality}']).to_csv(
            f'{output_path}/fold_{fold}/{modality}_g_pred_train_fold_{fold}.csv', index=False
        )

        # Metrics
        fold_result_test = {
            'Fold': fold,
            'Modality': modality,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(y_test, y_pred_test),
            'MAE': mean_absolute_error(y_test, y_pred_test),
            'R2': r2_score(y_test, y_pred_test),
            'Pearson r': pearsonr(np.squeeze(y_test), np.squeeze(y_pred_test))[0]
        }

        fold_result_train = {
            'Fold': fold,
            'Modality': modality,
            'Best_params': model.best_params_,
            'MSE': mean_squared_error(y_train, y_pred_train),
            'MAE': mean_absolute_error(y_train, y_pred_train),
            'R2': r2_score(y_train, y_pred_train),
            'Pearson r': pearsonr(np.squeeze(y_train), np.squeeze(y_pred_train))[0]
        }

        pd.DataFrame([fold_result_test]).to_csv(f'{output_path}/fold_{fold}/{modality}_fold_{fold}_EN_result_test.csv', index=False)

        pd.DataFrame([fold_result_train]).to_csv(f'{output_path}/fold_{fold}/{modality}_fold_{fold}_EN_result_train.csv', index=False)

        model_result_test[fold] = fold_result_test
        model_result_train[fold] = fold_result_train

    # Aggregate results
    df_res_test = pd.DataFrame.from_dict(model_result_test, orient='index')
    df_res_train = pd.DataFrame.from_dict(model_result_train, orient='index')

    df_res_test.to_csv(f'{output_path}/{modality}_EN_result_test.csv', index=False)
    df_res_train.to_csv(f'{output_path}/{modality}_EN_result_train.csv', index=False)
    
    results_all_modalities_test[modality] = df_res_test
    results_all_modalities_train[modality] = df_res_train



aggregated_test = []
aggregated_train = []
for modality in modalities:
    df_test = pd.read_csv(f'/your_path/{modality}/{modality}_EN_result_test.csv')
    means_te = df_test[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_te = pd.DataFrame({'metric':means_te.index, f'{modality}':means_te.values})
    means_te.set_index('metric', inplace = True)
    df_train = pd.read_csv(f'/your_path/{modality}/{modality}_EN_result_train.csv')
    means_tr = df_train[['MSE', 'MAE', 'R2', 'Pearson r']].mean()
    means_tr = pd.DataFrame({'metric':means_tr.index, f'{modality}':means_tr.values})
    means_tr.set_index('metric', inplace = True)
    aggregated_test.append(means_te)
    aggregated_train.append(means_tr)
    
pd.concat(aggregated_test, axis=1).T.to_csv('/your_path/EN_ASL_RegrConf_test.csv', 
                                            mode = 'a', 
                                            header=not os.path.exists('/your_path/EN_ASL_RegrConf_test.csv')
                                           )

pd.concat(aggregated_train, axis=1).T.to_csv('/your_path/EN_ASL_RegrConf_train.csv',
                                            mode = 'a',
                                            header=not os.path.exists('/your_paths/EN_ASL_RegrConf_train.csv')
                                            )


# In[ ]:




