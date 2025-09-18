#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import os
import glob


# # ML Features from pyafq_tractometry

path = "/your_path/"
#subject = "sub-1796wave3"

# Create a pattern to match folders starting with "sub-" and containing "wave"
pattern = os.path.join(path, "sub-*wave*")

# Get all matching folder paths and extract just the folder names
subjects = [os.path.basename(folder) for folder in glob.glob(pattern) if os.path.isdir(folder)]

len(subjects)

# n_streamlines
slCount_list=[]

for subject in subjects:
    try:
        df = pd.read_csv(f'{path}/{subject}/dwi/{subject}_acq-DTI_space-ACPC_dwimap/{subject}_acq-DTI_coordsys-RASMM_trkmethod-probCSD_recogmethod-AFQ_desc-slCount_dwi.csv', sep = ',')
        df.columns = ["n_streamlines", subject]
        df_trans = df.set_index(['n_streamlines']).T
        slCount_list.append(df_trans)
    except:
        print(f'no n_streamlines file for {subject}')

# FA and MD
fa_list=[]
md_list=[]

for subject in subjects:
    try:
        df = pd.read_csv(f'{path}/{subject}/dwi/{subject}_acq-DTI_space-ACPC_dwimap/{subject}_acq-DTI_coordsys-RASMM_trkmethod-probCSD_recogmethod-AFQ_desc-profiles_dwi.csv', sep = ',')
        df_fa =  pd.DataFrame(df.groupby(df['tractID'])['dti_fa'].mean())
        df_fa.columns = [subject]
        df_fa = df_fa.T.copy()
        fa_list.append(df_fa)
        
        df_md =  pd.DataFrame(df.groupby(df['tractID'])['dti_md'].mean())
        df_md.columns = [subject]
        df_md = df_md.T.copy()
        md_list.append(df_md)
    except:
        print(f'no profiles file for {subject}')

length_list=[]

for subject in subjects:
    try:
        df = pd.read_csv(f'{path}/{subject}/dwi/{subject}_acq-DTI_space-ACPC_dwimap/{subject}_acq-DTI_coordsys-RASMM_trkmethod-probCSD_recogmethod-AFQ_desc-medianBundleLengths_dwi.csv', sep = ',')
        df.columns = ["Length", subject]
        df_trans = df.set_index(['Length']).T
        length_list.append(df_trans)
    except:
        print(f'no length file for {subject}')

part_list = pd.read_csv('/your_path/subjects_recon.csv', header = None).T

slCount = pd.concat(slCount_list, axis=0)
slCount.index.set_names(['Subject'], inplace = True)
slCount.to_csv('/your_path/slCount.csv')


FA = pd.concat(fa_list, axis=0)
FA.index.set_names(['Subject'], inplace = True)
FA.to_csv('/your_path/FA.csv')

MD = pd.concat(md_list, axis=0)
MD.index.set_names(['Subject'], inplace = True)
MD.to_csv('/your_path/MD.csv')

length = pd.concat(length_list, axis=0)
length.index.set_names(['Subject'], inplace = True)
length.to_csv('/your_path/length.csv')


# # ML Features from mrtrix_singleshell_ss3t_ACT-hsvs

path2 = "/your_path/qsirecon-MRtrix3_fork-SS3T_act-HSVS/"

# Create a pattern to match folders starting with "sub-" and containing "wave"
pattern = os.path.join(path2, "sub-*wave*")

# Get all matching folder paths and extract just the folder names
subjects = [os.path.basename(folder) for folder in glob.glob(pattern) if os.path.isdir(folder)]

import zipfile
# Unzip .zip files
for subject in subjects[-306:-106]:
    folder_path = f"{path2}{subject}/dwi/"
    try:
        for filename in os.listdir(folder_path):
            if filename.endswith('.zip'):
                file_path = os.path.join(folder_path, filename)
                output_folder = os.path.join(folder_path, filename[:-4])  # Remove '.zip' extension
                
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(output_folder)  # Extract files into a folder with the same name
    except:
        print(f'error in {subject}')


atlases = ['Gordon333Ext', '4S456Parcels', '4S256Parcels', '4S156Parcels']


def flatten_con_matrix(matrix_df):
    """
    Flatten a connectivity matrix by taking either the lower or upper triangle 
    (including the diagonal) into a 1D vector, and record the corresponding brain area pairs.
    
    Parameters
    ----------
    matrix_df : pd.DataFrame
        
    Returns
    -------
    flat_matrix : pd.DataFrame
        The flattened vector containing the connectivity values.
        Index is the pair of brain areas corresponding to each value .
    """
    tri_indices = np.tril_indices_from(matrix_df, k=0)  # k=0 includes the diagonal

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


for atlas in atlases:
    count_cor_l=[]
    atlas_label = pd.read_csv(f'/your_path/atlas-{atlas}/atlas-{atlas}_dseg.tsv', sep = '\t', usecols=['label'])
    for subject in subjects:
        try:
            countconnectome_cor = pd.read_csv(f'{path2}/{subject}/dwi/{subject}_acq-DTI_space-ACPC_exemplarbundles/connectome2tck/{subject}_acq-DTI_space-ACPC_desc-preproc_{atlas}_sift_invnodevol_radius2_countconnectome.csv', sep = ',', header=None)
            countconnectome_cor.set_index(atlas_label.loc[:,'label'], inplace=True)
            countconnectome_cor.columns = list(atlas_label.loc[:,'label'])
            flat_count = flatten_con_matrix(countconnectome_cor)
            flat_count["Subject"] = subject
            count_cor_l.append(flat_count)
        except:
            print(f'no data for {subject}')
            continue
    dataset = pd.concat(count_cor_l, axis=0)
    dataset.set_index('Subject', inplace = True)
    dataset.to_csv(f'/your_path/sift_invnodevol_radius2_countconnectome_{atlas}.csv')

for atlas in atlases:
    count_cor_l=[]
    atlas_label = pd.read_csv(f'/your_path/atlas-{atlas}/atlas-{atlas}_dseg.tsv', sep = '\t', usecols=['label'])
    for subject in subjects:
        try:
            countconnectome_cor = pd.read_csv(f'{path2}/{subject}/dwi/{subject}_acq-DTI_space-ACPC_exemplarbundles/connectome2tck/{subject}_acq-DTI_space-ACPC_desc-preproc_{atlas}_sift_radius2_countconnectome.csv', sep = ',', header=None)
            countconnectome_cor.set_index(atlas_label.loc[:,'label'], inplace=True)
            countconnectome_cor.columns = list(atlas_label.loc[:,'label'])
            flat_count = flatten_con_matrix(countconnectome_cor)
            flat_count["Subject"] = subject
            count_cor_l.append(flat_count)
        except:
            print(f'no data for {subject}')
            continue
    dataset = pd.concat(count_cor_l, axis=0)
    dataset.set_index('Subject', inplace = True)
    dataset.to_csv(f'/your_path/sift_radius2_countconnectome_{atlas}.csv')

for atlas in atlases:
    count_cor_l=[]
    atlas_label = pd.read_csv(f'/your_path/atlas-{atlas}/atlas-{atlas}_dseg.tsv', sep = '\t', usecols=['label'])
    for subject in subjects:
        try:
            countconnectome_cor = pd.read_csv(f'{path2}/{subject}/dwi/{subject}_acq-DTI_space-ACPC_exemplarbundles/connectome2tck/{subject}_acq-DTI_space-ACPC_desc-preproc_{atlas}_radius2_meanlengthconnectome.csv', sep = ',', header=None)
            countconnectome_cor.set_index(atlas_label.loc[:,'label'], inplace=True)
            countconnectome_cor.columns = list(atlas_label.loc[:,'label'])
            flat_count = flatten_con_matrix(countconnectome_cor)
            flat_count["Subject"] = subject
            count_cor_l.append(flat_count)
        except:
            print(f'no data for {subject}')
            continue
    dataset = pd.concat(count_cor_l, axis=0)
    dataset.set_index('Subject', inplace = True)
    dataset.to_csv(f'/your_path/radius2_meanlengthconnectome_{atlas}.csv')

