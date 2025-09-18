#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

targets = pd.read_csv('/your_path/cog_scores_nonan.csv')
targets.columns

targets['ID'] = targets['Subject'].str.extract(r'(sub-\d+)')

len(targets['ID'].unique())

# Derive the 'ID' column by removing 'wave<n>' from 'Subject'
targets["ID"] = targets["Subject"].str.extract(r"(.*?)(?:wave\d+)")[0]

groups = targets["ID"]  # Group column

targets.drop(columns=['ID'], inplace = True)

base_path = '/your_path/'
kf = GroupKFold(n_splits = 5)
fold_dict = {}
# Split the data set into train and test, using random folds, and save datasets and IDs for each split
# Use a for loop to save each train and test set for each fold
for fold, (train_index, test_index) in enumerate(kf.split(np.array(targets), groups=groups)):
    #print("TRAIN:", train_index, "TEST:", test_index)
    
    # Define the folder path for the current fold
    fold_path = f'{base_path}/fold_{fold}'
    # Create the folder if it doesn't exist
    os.makedirs(fold_path, exist_ok=True)
    
    # Split the data into train and test sets
    y_train, y_test = np.array(targets)[train_index], np.array(targets)[test_index]
    # Convert to a data frame
    y_train_df, y_test_df = pd.DataFrame(y_train, columns = targets.columns).drop(columns=['Subject']), pd.DataFrame(y_test, columns = targets.columns).drop(columns=['Subject'])
    # Save
    y_train_df.to_csv(f'{base_path}/fold_{fold}/train_fold_{fold}.csv', index=False)
    y_test_df.to_csv(f'{base_path}/fold_{fold}/test_fold_{fold}.csv', index=False)

    # Extract the 'Subject' column for each train and test set and save as csv
    y_train_id = y_train[:, 0]
    y_test_id = y_test[:, 0]

    # Add to the dictionary
    fold_dict[fold] = {
        'y_train_id': y_train_id,
        'y_test_id': y_test_id
    }
    
    # Convert to a data frame
    y_train_id_df, y_test_id_df = pd.DataFrame(y_train_id, columns = ['Subject']), pd.DataFrame(y_test_id, columns = ['Subject'])
    # Save
    y_train_id_df.to_csv(f'{base_path}/fold_{fold}/train_id_fold_{fold}.csv', index=False)
    y_test_id_df.to_csv(f'{base_path}/fold_{fold}/test_id_fold_{fold}.csv', index=False)

    # Scale
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train[:, 1:])
    y_test_scaled = scaler.transform(y_test[:, 1:])
    #Convert to a data frame
    y_train_scaled_df, y_test_scaled_df = pd.DataFrame(y_train_scaled, columns = targets.columns[1:]), pd.DataFrame(y_test_scaled, columns = targets.columns[1:])
    # Save
    y_train_scaled_df.to_csv(f'{base_path}/fold_{fold}/train_scaled_fold_{fold}.csv', index=False)
    y_test_scaled_df.to_csv(f'{base_path}/fold_{fold}/test_scaled_fold_{fold}.csv', index=False)

