#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import os
import glob


base_path = "/your_path/"
# Create a pattern to match folders starting with "sub-" and containing "wave"
pattern = os.path.join(base_path, "sub-*wave*")

# Get all matching folder paths and extract just the folder names
subjects = [os.path.basename(folder) for folder in glob.glob(pattern) if os.path.isdir(folder)]
len(subjects)


# In[3]:


dfs = []
for subject in subjects:
    try:
        df = pd.read_csv(f'/your_path/{subject}/perf/{subject}_acq-ASL_run-1_desc-qualitycontrol_cbf.tsv', sep = '\t')
        dfs.append(df)
    except:
        print(f'no qc file for {subject}')

len(dfs)


qc_basil = pd.concat(dfs, axis=0)
qc_basil.reset_index(drop=True, inplace=True)
qc_basil['sub'] = qc_basil['sub'].apply(lambda x: 'sub-' + x)
qc_basil.rename(columns={'sub': 'Subject'}, inplace=True)
qc_basil.set_index(['Subject'], inplace = True)



confounds = qc_basil[['qei_cbf_basil', 'mean_fd', 'coreg_dice']].copy()

confounds.to_csv('/your_path/confounds.csv')

qc_basil['qei_cbf_basil'].describe()



qc_basil['qei_cbf_basil_gm'].describe()


low_qc = list(qc_basil[qc_basil['qei_cbf_basil']<0.75].index)

atlases=["Gordon", "Tian", "HCP", "Glasser", "4S1056Parcels", "4S956Parcels", "4S856Parcels", 
         "4S756Parcels", "4S656Parcels", "4S556Parcels", "4S456Parcels", "4S356Parcels", 
         "4S256Parcels", "4S156Parcels"]



wm_dict={}
for atlas in atlases:
    wm_list=[]
    for subject in subjects:
        try:
            df = pd.read_csv(f'{base_path}/{subject}/perf/{subject}_acq-ASL_run-1_atlas-{atlas}_desc-basilWM_cbf.tsv', sep='\t')
            df['Subject'] = subject
            df.set_index(['Subject'], inplace = True)
            wm_list.append(df)
        except:
            print(f'no WM file for {subject}')
    wm_file = pd.concat(wm_list, axis=0)
    wm_qc = wm_file.drop(low_qc, errors='ignore').copy()
    wm_dict[atlas] = wm_qc
    wm_qc.to_csv(f'/your_path/{atlas}_wm_cbf.csv')



gm_dict={}
for atlas in atlases:
    gm_list=[]
    for subject in subjects:
        try:
            df = pd.read_csv(f'{base_path}/{subject}/perf/{subject}_acq-ASL_run-1_atlas-{atlas}_desc-basilGM_cbf.tsv', sep='\t')
            df['Subject'] = subject
            df.set_index(['Subject'], inplace = True)
            gm_list.append(df)
        except:
            print(f'no GM file for {subject}')
    gm_file = pd.concat(gm_list, axis=0)
    gm_qc = gm_file.drop(low_qc, errors='ignore').copy()
    gm_dict[atlas] = gm_qc
    gm_qc.to_csv(f'/your_path/{atlas}_gm_cbf.csv')


cbf_dict={}
for atlas in atlases:
    cbf_list=[]
    for subject in subjects:
        try:
            df = pd.read_csv(f'{base_path}/{subject}/perf/{subject}_acq-ASL_run-1_atlas-{atlas}_desc-basil_cbf.tsv', sep='\t')
            df['Subject'] = subject
            df.set_index(['Subject'], inplace = True)
            cbf_list.append(df)
        except:
            print(f'no GM file for {subject}')
    cbf_file = pd.concat(cbf_list, axis=0)
    cbf_qc = cbf_file.drop(low_qc, errors='ignore').copy()
    cbf_dict[atlas] = cbf_qc
    cbf_qc.to_csv(f'/your_path/{atlas}_all_cbf.csv')


na_dict={}
for key, df in cbf_dict.items():
    na_count = pd.DataFrame(df.isna().sum(), columns=['NAs'])
    na_dict[key] = na_count


for key, df in na_dict.items():
    print(key, df[df['NAs']>10])

