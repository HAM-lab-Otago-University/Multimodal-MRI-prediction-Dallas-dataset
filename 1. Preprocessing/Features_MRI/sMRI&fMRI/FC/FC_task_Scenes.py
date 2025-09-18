#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import plotly
from plotly.subplots import make_subplots
import os
import matplotlib.pyplot as plt #to enable plotting within notebook
import matplotlib
from nilearn import image as nimg
from nilearn import plotting 
from bids.layout import BIDSLayout
import bids
from matplotlib.pyplot import figure
import mpld3
from pathlib import Path   
import nibabel as nb 
import plotly.express as px
from nilearn.datasets import fetch_icbm152_brain_gm_mask
from nilearn.plotting import plot_roi
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
import seaborn as sns
from scipy.stats import norm
from nilearn.glm.contrasts import compute_contrast
from nilearn.plotting import plot_contrast_matrix
from nilearn.reporting import make_glm_report
from nilearn.interfaces.bids import save_glm_to_bids
from ordered_set import OrderedSet
from nilearn.glm.first_level import first_level_from_bids
import pickle
import os.path
import pathlib
import gc
from nilearn import image
from templateflow import api as tflow
from nilearn.maskers import NiftiMasker
import traceback
import logging
from nilearn.glm.first_level import FirstLevelModel
import nilearn as nl
from nilearn.interfaces.fmriprep import load_confounds
import json
from nilearn import surface
#import cv2

import nibabel as nb
from pathlib import Path              
from pprint import pprint             
import numpy as np                    
from matplotlib import pyplot as plt  
from nilearn import plotting as nlp   
#import transforms3d                   
from scipy import ndimage as ndi      
#import nibabel.testing               
import hcp_utils as hcp
##import libs for glm and plots
import nilearn
import warnings
from nilearn.connectome import ConnectivityMeasure
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import interp1d
from scipy.interpolate import CubicSpline
from nilearn.maskers import NiftiLabelsMasker

import seaborn as sns
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as patches
import matplotlib.patches as mpatches


# In[2]:


data_dir = '/your_path/'
output_dir = '/your_path/'

task_label = "Scenes"
space_label = "MNI152NLin2009cAsym"
run_list = ["1", "2", "3"]


# Upload list of participants completed the resting state
subject_ID_df  = pd.read_csv('/your_path/subj_scenes_task')
subject_ID = list(subject_ID_df['participant_wave'])


def load_repetition_time(data_dir, sub_label, task_label):
    """
    Load repetition time (TR) from the fmriprep JSON file.
    
    Parameters
    -------
        data_dir: Directory where data is stored.
        sub_label: Subject identifier.
        task_label: Task name.
    
    Returns
    -------
        Repetition time (TR) - value (in seconds)
    """
    json_file = os.path.join(
        data_dir,
        f"derivatives/fmriprep_24.1.1/{sub_label}/func/{sub_label}_task-{task_label}_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.json"
    )
    with open(json_file, "r") as f:
        t_r = json.load(f)["RepetitionTime"]
        return t_r


def manage_confounds(original_confs):
    """
    Extract desired confound regressors 

    Parameters
    ----------
    original_confs : pd.DataFrame
        The original confounds DataFrame from fmriprep.

    Returns
    -------
    confs_final : pd.DataFrame
        Confounds after selecting target regressors.
    """
    
    # High-pass filtering to remove low-frequency drift
    movement_regs = [
        'rot_x', 'rot_x_derivative1', 'rot_y', 'rot_y_derivative1',
        'rot_z', 'rot_z_derivative1', 'trans_x', 'trans_x_derivative1',
        'trans_y', 'trans_y_derivative1', 'trans_z', 'trans_z_derivative1'
    ]
    fd = ['framewise_displacement', 'std_dvars']
    # Store columns that contain "cosine"
    cosine_regs = original_confs.filter(regex='^cosine').columns.tolist()
    # high-pass filtering using cosine terms and principal components
    c_comp_cor = original_confs.filter(regex='^c_comp_cor_').iloc[:, :5].columns.tolist()
    w_comp_cor = original_confs.filter(regex='^w_comp_cor_').iloc[:, :5].columns.tolist()
    
    desired_confounds = movement_regs + cosine_regs + c_comp_cor + w_comp_cor + fd

    available_confounds = [col for col in desired_confounds if col in original_confs.columns]
    cleaned_confounds = original_confs[available_confounds].fillna(0)
    cleaned_confounds['linear_trend'] = np.arange(len(cleaned_confounds))
    return cleaned_confounds

# function: Reshape, Parcellate 
def R_P (stat_map):
    """
    Reshape the input statistical map and parcellate it using the HCP MMP atlas.

    Parameters
    ----------
    stat_map : numpy.ndarray
        A 1D statistical map (e.g., z-scores) to be summarized into brain regions.

    Returns
    -------
    parced_map : numpy.ndarray
        The parcellated version of the input map (one value per brain region).
    unparced_map : numpy.ndarray
        The unparcellated version, reconstructed from the parcellated map.
    """
    # Step 1: Create a second column filled with 1's to make a 2D array.
    # This is needed because some parcellation functions expect a 2D input.
    col = np.ones(len(stat_map))
    # Step 2: Combine the stat_map and the column of 1's side by side.
    # This creates a 2D array where the first column is the data and the second column is just 1's.
    map_2d=np.stack((stat_map,col),axis=1)
    # Step 3: Transpose the array.
    map_parc_data = np.transpose(map_2d)

    # Step 4: Apply the parcellation function.
    # The "parcellate" function takes the 2D data and an atlas (HCP MMP) to summarize the data into regions defined by the atlas.
    parced_map = hcp.parcellate(map_parc_data, hcp.mmp)
    # Step 5: Un-parcellate the map.
    # This reconstructs the full-resolution map from the parcellated data.
    # Essentially, it spreads the summarized regional values back to the original brain space.
    unparced_map = hcp.unparcellate(parced_map[0], hcp.mmp)

    return parced_map, unparced_map

# function:  convert to cifti 
def convert_to_cifti (stat_map, axes, t_r):
    """
    Convert a statistical map into a CIFTI format that can be saved and visualized.

    Parameters
    ----------
    stat_map : numpy.ndarray
        A 1D or 2D statistical map (e.g., z-scores, effect sizes).
    axes : list
        The axes (header information) from a CIFTI image, which describe the brain structure.
    t_r
        Repetition time (TR) - value (in seconds)

    Returns
    -------
    map_img : nibabel.Cifti2Image
        A CIFTI image that can be saved and visualized.
    """
    ##prepare save as cifti
    map = stat_map
    #save contrasts as cifti full
    scalar_axis_map = nb.cifti2.SeriesAxis(start=0, step=t_r, size=map.shape[0])  # Takes a list of names, one per row
    map_header = nb.Cifti2Header.from_axes([scalar_axis_map, axes[1]])
    map_img = nb.Cifti2Image(map, header = map_header, ) 
                
    return map_img

def flag_outliers(confounds, fd_threshold = 0.5, std_dvars_threshold = 1.5,
    nb_pre: int = 1,   # Number of volumes before each outlier to censor
    nb_post: int = 2,  # Number of volumes after each outlier to censor
):
    """
    Identify and flag outlier volumes based on framewise displacement (FD) 
    and standardized DVARS thresholds. Censors neighboring volumes around 
    each outlier to account for motion spillover effects.

    Parameters
    ----------
    confounds : pd.DataFrame
        Must contain columns for FD and DVARS (by default 'framewise_displacement' and 'std_dvars').
    fd_threshold : float
        FD threshold above which volumes are flagged as outliers.
    std_dvars_threshold : float
        DVARS threshold above which volumes are flagged as outliers.
    nb_pre : int
        Number of volumes prior to each outlier to censor.
    nb_post : int
        Number of volumes after each outlier to censor.

    Returns
    -------
    outlier_index : list of int
        Indices of volumes directly exceeding FD or DVARS thresholds.
    censor_index : list of int
        Indices of volumes to remove, including outliers and their neighbors.
    surviving_volumes : np.ndarray
        Sorted array of volume indices that survive after censoring.
    valid_mask : np.ndarray, shape (n_volumes,)
        Boolean mask indicating volumes to keep (True) vs. censor (False).
    """

    n_volumes = confounds.shape[0]

    # 1) Identify volumes that exceed FD or DVARS thresholds
    fd = confounds["framewise_displacement"].values
    dvars = confounds["std_dvars"].values

    # outlier_index: volumes exceeding either threshold
    outlier_condition = (fd > fd_threshold) | (dvars > std_dvars_threshold)
    outlier_index = np.where(outlier_condition)[0].tolist()

    # 2) Build the censor set
    censor_set = set()
    for vol in outlier_index:
        # Add the outlier volume itself
        censor_set.add(vol)
        # Add neighbors preceding the outlier
        for i in range(1, nb_pre+1):
            if vol - i >= 0:
                censor_set.add(vol - i)
        # Add neighbors following the outlier
        for j in range(1, nb_post+1):
            if vol + j < n_volumes:
                censor_set.add(vol + j)

    # 3) Sort and finalize the censor_index
    censor_index = sorted(censor_set)

    # 4) Surviving volumes are all that are not censored
    all_volumes = set(range(n_volumes))
    surviving_set = all_volumes - censor_set
    surviving_volumes = np.array(sorted(surviving_set), dtype=int)

    # 5) Construct a boolean mask for valid (non-censored) volumes
    valid_mask = np.ones(n_volumes, dtype=bool)
    valid_mask[list(outlier_index)] = False

    return outlier_index, censor_index, surviving_volumes, valid_mask


def compute_conn(parced_sig, output_dir, sub_label, task_label, run_id, confound_desc):
    '''
    Compute and save functional connectivity matrices from parcellated brain signals.
    Parameters:
    ----------
    parced_sig (np.ndarray): 
        Parcellated time-series data for different brain regions
    output_dir (str): 
        Directory to save output files.
    sub_label (str): 
        Subject identifier.
    task_label (str): 
        Task identifier.
    run_id (str): 
        Run/session identifier.
    confound_desc (str): 
        Confound description.

    Returns:
    ----------
    None. 
        Saves correlation matrix as TSV and SVG files.
    
    '''

    # Extracts brain region labels from the HCP MMP atlas (Human Connectome Project Multi-Modal Parcellation), skipping the first value
    headers = list(hcp.mmp.labels.values())[1:]
    # Creates a correlation matrix using Nilearn's ConnectivityMeasure with Pearson correlation
    correlation_measure = ConnectivityMeasure(kind="correlation")
    correlation_matrix = correlation_measure.fit_transform([parced_sig])[0]

    pd.DataFrame(correlation_matrix, columns = headers).to_csv(f'{output_dir}/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_atlas-Glasser_desc-{confound_desc}_measure-pearsoncorrelation_conmat.tsv')
    # plot connectivity matrix
    conmat_fig = plotting.plot_matrix(
        correlation_matrix,
        figure=(40, 40),
        labels=headers, 
        vmax=1,
        vmin=-1,
        #title="Confounds",
        #reorder=True,
    )
    conmat_fig.figure.savefig(f'{output_dir}/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_atlas-Glasser_desc-{confound_desc}_measure-pearsoncorrelation_conmat.svg')
    gc.collect() # Invokes Python's garbage collector to free memory after processing
    return correlation_matrix


def despiking(signal, threshold: float = 3.0, method: str = "interpolate"):
    """
    Despikes a 2D time-series array by detecting outliers in each column/time-series 
    and either interpolating or replacing them.

    Parameters
    ----------
    signal : np.ndarray
        2D array of shape (time x vertices/voxels). Each column is a time series for a voxel/vertex.
    threshold : float, optional
        Threshold (in terms of robust z-scores) to classify an observation as an outlier. 
        Default is 3.0.
    method : {"interpolate", "replace_with_mean"}, optional
        Method used to handle outlier points:
        - "interpolate": linearly interpolates from neighboring time points.
        - "replace_with_mean": replaces outlier values with the mean of the non-outlier values.

    Returns
    -------
    despiked_signal : np.ndarray
        A copy of the input signal with outliers replaced/interpolated.
    """

    # 1) Make a copy of the original data to avoid modifying it in-place
    despiked_signal = signal.copy()

    # 2) Loop over each column (each voxel/vertex time series)
    for col_idx in range(despiked_signal.shape[1]):
        # 2a) Extract the time series for this column
        ts = despiked_signal[:, col_idx]

        # 2b) Compute the median of the time series
        median_ts = np.median(ts)

        # 2c) Compute the Median Absolute Deviation (MAD) around the median
        #     This is more robust to outliers than the standard deviation.
        mad_ts = np.median(np.abs(ts - median_ts)) or 1e-6
        #     The 'or 1e-6' ensures we don't divide by zero if mad_ts is exactly zero.

        # 2d) Convert each time point to a "robust z-score" by dividing
        #     the absolute difference from the median by the MAD
        robust_z = np.abs(ts - median_ts) / mad_ts

        # 2e) Identify which points are outliers based on the threshold
        outliers = robust_z > threshold

        # 2f) If there are no outliers in this time series, skip to the next one
        if not np.any(outliers):
            continue

        # 2g) Handle outliers based on the specified method
        if method == "interpolate":
            # i) Get the indices of the non-outlier points
            valid_idx = np.where(~outliers)[0]
            # ii) Use numpy.interp to linearly interpolate outlier points
            #     from valid neighbors
            ts[outliers] = np.interp(
                x=np.where(outliers)[0],   # positions of outliers
                xp=valid_idx,             # positions of valid data
                fp=ts[valid_idx]          # corresponding valid time series values
            )

        elif method == "replace_with_mean":
            # i) Gather the non-outlier (clean) values
            clean_values = ts[~outliers]
            # ii) Compute the mean of the clean values (or default to median_ts if none)
            mean_inliers = np.mean(clean_values) if clean_values.size > 0 else median_ts
            # iii) Replace outlier values with this mean
            ts[outliers] = mean_inliers

        # 2h) Place the modified time series back into the output array
        despiked_signal[:, col_idx] = ts

    # 3) Return the fully despiked signal
    return despiked_signal

def network(corr_mat):
    """
    Reorder the correlation matrix based on network groupings
    
    Parameters
    ----------
    corr_mat : np.ndarray
        The correlation matrix
    
    Returns
    -------
    sorted_adj_matrix : np.ndarray
        Correlation matrix reordered according to sorted network grouping.
    fig : matplotlib.figure.Figure
        A connectivity heatmap figure with network colour bars and grid lines
    """
    # Read the atlas match table
    atlas_match = pd.read_csv('/your_path/Glasser-Cole_match_table.txt')
    # Remove "_ROI" from the "name_Glasser" column values
    atlas_match["name_Glasser"] = atlas_match["name_Glasser"].str.replace("_ROI", "", regex=False)
    
    # Extract HCP-MMP atlas region names
    headers = list(hcp.mmp.labels.values())[1:]
    # Convert the extracted region names to strings
    unique_rois = [str(i) for i in headers]
    
    # Create a DataFrame containing unique region names and merge it with network information
    roi_network_df = pd.DataFrame({'name_Glasser': unique_rois}).merge(atlas_match, on='name_Glasser', how='left')
    
    # Sort regions by network names and then by region names to group them
    roi_network_df = roi_network_df.sort_values(by=['Cole_net_name', 'name_Glasser'])
    # Fill missing network names with 'Subcortex'
    roi_network_df['Cole_net_name'] = roi_network_df['Cole_net_name'].fillna('Subcortex')
    
    # Obtain the sorted region names
    sorted_rois = roi_network_df['name_Glasser'].values
    
    # Create a mapping from the original unique_rois order to indices
    roi_index_map = {roi: i for i, roi in enumerate(unique_rois)}
    # Map the sorted region names back to their original indices
    sorted_indices = roi_network_df['name_Glasser'].map(roi_index_map).values #Looks up each name_Glasser value in the roi_index_map dictionary, Returns the corresponding index
    # Reorder the original correlation matrix based on the new ordering
    sorted_adj_matrix = corr_mat[np.ix_(sorted_indices, sorted_indices)] #Reorders both rows and columns of cor_matrix based on sorted_indices

    # Define the network colours
    manual_network_colors = {
        'Visual1': '#8dd3c7',           # soft teal
        'Visual2': '#ffffb3',           # pale yellow
        'Somatomotor': '#bebada',       # light purple
        'Cingulo-Opercular': '#fb8072', # salmon
        'Dorsal_Attention': '#80b1d3',  # light blue
        'Language': '#fdb462',          # peach
        'Frontoparietal': '#b3de69',    # light green
        'Auditory': '#fccde5',          # pink
        'Posterior_Multimodal': '#66c2a5', # moderate teal
        'Default': '#bc80bd',           # muted violet
        'Orbito-Affective': '#ccebc5',  # mint green
        'Ventral_Multimodal': '#ffed6f', # pastel yellow
        'Subcortex': '#d9d9d9' # light gray for subcortical regions
    }
    
    node_colors = [
        manual_network_colors[roi_network_df.loc[roi_network_df['name_Glasser'] == roi, 'Cole_net_name'].values[0]]
        if roi in roi_network_df['name_Glasser'].values else manual_network_colors['Subcortex']
        for roi in sorted_rois
    ]

    # Create a figure and axes for heatmap and functional network labels
    fig, ax = plt.subplots(figsize=(13, 10))
    min_abs_value = np.max(sorted_adj_matrix)
    
    # Plot the heatmap using seaborn without tick labels
    sns.heatmap(
        sorted_adj_matrix,
        cmap="coolwarm",              
        vmin=-1,                  # Set minimum value for colormap
        vmax=1,                  # Set maximum value for colormap
        xticklabels=False,          # Remove x-axis tick labels
        yticklabels=False,          # Remove y-axis tick labels
        square=True,
        # cbar_kws={'fontsize': 15},  # Label for the color bar
        ax=ax
    )
    
    # Function to add color bars for functional network labels
    def add_network_colorbar(ax, sorted_rois, roi_network_df, manual_network_colors):
        # Extract the network labels for each sorted ROI
        roi_networks = roi_network_df.set_index('name_Glasser').loc[sorted_rois]['Cole_net_name'].values
        
        # Create color bars based on the network each ROI belongs to
        top_colors = [manual_network_colors[network] for network in roi_networks]  # Top color bar (x-axis)
        side_colors = [manual_network_colors[network] for network in roi_networks]  # Side color bar (y-axis)
    
        # Add color bar to the top
        for i, color in enumerate(top_colors):
            ax.add_patch(patches.Rectangle((i, -17), 1, 15, facecolor=color, transform=ax.transData,
                                           clip_on=False, linewidth=0))
    
        # Add color bar to the left
        for i, color in enumerate(side_colors):
            ax.add_patch(patches.Rectangle((-17, i), 15, 1, facecolor=color, transform=ax.transData,
                                           clip_on=False, linewidth=0))
    
    # Call the function to add the color bars
    add_network_colorbar(ax, sorted_rois, roi_network_df, manual_network_colors)
    
    # Add grid lines based on the network partitions
    # Get unique network indices for vertical and horizontal lines
    unique_networks = roi_network_df['Cole_net_name'].unique()
    network_indices = []
    
    for i, network in enumerate(roi_network_df['Cole_net_name']):
        if i == 0 or network != roi_network_df['Cole_net_name'].iloc[i - 1]:
            network_indices.append(i)
    
    # Draw vertical grid lines
    for idx in network_indices:
        ax.axvline(x=idx - 0.5, color='k', linewidth=1.5, linestyle='-')  # Vertical lines
    
    # Draw horizontal grid lines
    for idx in network_indices:
        ax.axhline(y=idx - 0.5, color='k', linewidth=1, linestyle='-')  # Horizontal lines
    # Access the color bar from the heatmap
    cbar = ax.collections[0].colorbar
    
    # Increase the font size of the color bar ticks
    cbar.ax.tick_params(labelsize=18)  # Adjust the number for desired font size
    
    # Set a label for the color bar and increase its font size
    #cbar.set_label('Connectivity Strength', fontsize=14, rotation=0, labelpad=30)  # Adjust the label text and size
    
    # Add title to the plot
    plt.title("Brain Connectivity Heatmap of Functional Networks", fontsize=18, pad=40)
    
    # Add a legend for network colors
    legend_patches = [mpatches.Patch(color=color, label=network) for network, color in manual_network_colors.items()]
    plt.legend(
        handles=legend_patches, 
        loc='upper left',  # Position legend at the top left
        bbox_to_anchor=(1.22, 1),  # Move legend outside the heatmap
        borderaxespad=0, 
        fontsize=10, 
        title="Functional Networks"
    )
    
    # Adjust layout to make room for the colored bars
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    # Show the plot
    #plt.show()
    return fig

## function: run GLM and extract contrasts
def fun_con(sub_label, run_list, task_label, data_dir, output_dir):
    """
    

    Parameters:
    ----------
    sub_label: Subject identifier.
    run_list: List of run identifiers.
    task_label: Task name.
    data_dir: Path to input data directory.
    output_dir: Path to store output results

    Returns:
    ----------
    
    """
    try:
        # Create subject-specific output directory
        subject_out_dir = os.path.join(output_dir, f'{sub_label}')
        os.makedirs(subject_out_dir, exist_ok=True)
        
        # Load repetition time (TR) from fMRIPrep JSON
        t_r = load_repetition_time(data_dir, sub_label, task_label)
        #logging.info(f"Loaded TR for subject {sub_label}: {t_r} seconds")

        # Initializes lists to store processed results across different runs
        # CHANGE to dictionary?
        cen_res_list = [] 
        uncen_res_list = []
        censored_vols = []
        outlier_vols = []
        half_vols = []

        for run_id in run_list:
            try:
                # File paths
                fmriprep_bold = os.path.join(data_dir, f"derivatives/fmriprep_24.1.1/{sub_label}/func/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_den-91k_bold.dtseries.nii")
                conf_file = os.path.join(data_dir, f"derivatives/fmriprep_24.1.1/{sub_label}/func/{sub_label}_task-{task_label}_run-{run_id}_desc-confounds_timeseries.tsv")
    
                #load confounds
                confounds = pd.read_csv(conf_file, sep='\t')
                confounds_final = manage_confounds(confounds)
                confounds_final = confounds_final.fillna(0)
                confounds_final.to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_confs.tsv')

                #Load events
                events_file = os.path.join(
                    data_dir, 
                    f"/your_path/{sub_label}/func/{sub_label}_task-{task_label}_run-{run_id}_events.tsv"
                )
                events = pd.read_csv(events_file, sep="\t")
                mapping = {
                    1: "decoded",
                    2: "non-decoded",
                    3: "non-decoded",
                    4: "non-decoded"}
                events["trial_type"] = events["trial_type"].map(mapping)
    
                # calculate frametimes using confounds file n_rows and T_R
                full_size = confounds_final.shape[0]
                frame_times = (np.arange(full_size) * t_r) 
    
                # identify and extract outliers
                outliers, censor_ind, surviving_volumes, valid_mask = flag_outliers(confounds_final)
                #outliers- list of detected outlier indices.
                #censor_ind- all indices to be removed, including surrounding volumes.
                #surviving_volumes- NumPy array of indices that survived the censoring
                #valid_mask - Boolean mask for valid data points, where False indicates outlier indices
                
                censored_vols.append(len(censor_ind))
                outlier_vols.append(len(outliers))
                half_vols.append(full_size/2)
                pd.DataFrame(valid_mask).to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_outliers.tsv')
                
                confounds_final = confounds_final.drop(['framewise_displacement', 'std_dvars'], axis=1,inplace=False) # drop fd and dvars cols before creating design mat
                # Standardize the confound variables using z-score normalization:
                scaler = StandardScaler()
                confounds_final_std = pd.DataFrame(scaler.fit_transform(confounds_final), columns = confounds_final.columns)
    
                # Create design matrix with confounds
                # create design mat
                design_matrix = make_first_level_design_matrix(
                    frame_times, 
                    events=events, 
                    hrf_model="spm", 
                    drift_model= None, 
                    high_pass=0, 
                    add_regs=confounds_final_std)
    
                # Remove flagged volumes (motion outliers) from the design matrix
                cenlist = [ind for i, ind in enumerate(design_matrix.index) if i in censor_ind]
                cen_des_mat = design_matrix.drop(cenlist, axis=0, inplace=False)
    
                # Collect all outlier columns in a dictionary
                outlier_cols = {}
                for n, outlier in enumerate(outliers):
                    col_name = f'outlier{n}'
                    out_vals = np.zeros(len(confounds_final))
                    out_vals[outlier] = 1  # Mark the outlier volume
                    outlier_cols[col_name] = out_vals
                
                # Turn that dictionary into a DataFrame
                outlier_df = pd.DataFrame(outlier_cols)
                outlier_df.index = design_matrix.index
                
                # Concatenate once, instead of repeatedly inserting
                design_matrix = pd.concat([design_matrix, outlier_df], axis=1)
    
                design_plot = plotting.plot_design_matrix(design_matrix)
                design_plot.figure.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_design.svg')
                design_matrix.to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_design.tsv')
                design_plot2 = plotting.plot_design_matrix(cen_des_mat)
                design_plot2.figure.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_censored-design.svg')
                cen_des_mat.to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_censored-design.tsv')
    
                #del confounds#, events
    
                # load image file
                cifti = nb.load(fmriprep_bold)
                cifti_data = cifti.get_fdata()
                cifti_hdr = cifti.header
                axes = [cifti_hdr.get_axis(i) for i in range(cifti.ndim)]
    
                # Standardize and despike fMRI data:
                std_uncen = nl.signal.clean(cifti_data, detrend=False, standardize='zscore_sample', confounds=None, standardize_confounds=False,
                    filter=False, low_pass=None, high_pass=None, t_r=t_r, ensure_finite=False)
                std_desp = despiking(std_uncen) #despike:
                # Remove censored volumes from the despiked data (scrub)
                std_desp_cen = np.delete(std_desp, censor_ind, axis=0)
                
                # Fit the GLM model to the censored and uncensored data
                labels, estimates = run_glm(std_desp_cen, cen_des_mat.values, noise_model='ar1')  # censored signal
                res_sig_cen = np.zeros((std_desp_cen.shape[0], len(labels)))
                for label, result in estimates.items():
                    voxel_indices = np.where(labels == label)[0]
                    res_sig_cen[:, voxel_indices] = result.residuals
    
                labels2, estimates2 = run_glm(std_desp, design_matrix.values, noise_model='ar1')  # uncensored signal
                # When noise model spesigied as 'ar1', nilearn internally segments the data into chunks where each chunk has its own AR(1) fit
                # The labels2 array tells which voxels belong to each “chunk” (i.e., which AR model applies to them). 
                # After fitting, the result for each chunk is stored in estimates2[label].residuals.
                res_sig_uncen = np.zeros((std_desp.shape[0], len(labels2))) # A 2D array of zeros with number of time points length
                for label, result in estimates2.items(): # For each chunk label in estimates2
                    voxel_indices = np.where(labels2 == label)[0] # find which voxel indices correspond to that chunk
                    res_sig_uncen[:, voxel_indices] = result.residuals # It then fills the appropriate columns in res_sig_uncen with the residuals associated with that chunk.
                # Essentially, because the AR(1) model divides the data into segments with separate noise parameters, 
                #the loop is needed to “stitch” all of the separate residual outputs back together into a single residual matrix. 
                plt.plot(res_sig_uncen)
    
                #del cifti_data, design_matrix, confounds_final, std_uncen, std_desp, std_desp_cen
    
                # save residuals
                uncen_res_img = convert_to_cifti(res_sig_uncen, axes, t_r)
                uncen_res_img.to_filename(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_den-91k_desc-uncensoredDespiked_residuals.dtseries.nii')
                cen_res_img = convert_to_cifti(res_sig_cen, axes, t_r)
                cen_res_img.to_filename(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_den-91k_desc-censoredDespiked_residuals.dtseries.nii')
    
                # Parcellate:
                parced_cen_res = hcp.parcellate(res_sig_cen, hcp.mmp)
                parced_uncen_res = hcp.parcellate(res_sig_uncen, hcp.mmp)
                # read glasser header from hcp
                headers = list(hcp.mmp.labels.values())[1:]
                # Save parcellation
                pd.DataFrame(parced_uncen_res, columns = headers).to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_atlas-Glasser_desc-uncensoredDespiked_parcelations.tsv')
                pd.DataFrame(parced_cen_res, columns = headers).to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_atlas-Glasser_desc-censoredDespiked_parcelations.tsv')
    
                # Computes connectivity matrices
                cor_mat_cen = compute_conn(parced_cen_res, subject_out_dir, sub_label, task_label, run_id, "censored")
                cor_mat_uncen = compute_conn(parced_uncen_res, subject_out_dir, sub_label, task_label, run_id, "uncensored")
                plt.close('all')

                net_fig_cen = network(cor_mat_cen)
                net_fig_cen.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_network-connectivity_censored.svg')
                net_fig_uncen = network(cor_mat_uncen)
                net_fig_uncen.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}_run-{run_id}_network-connectivity_uncensored.svg')
                
                cen_res_list.append(res_sig_cen)
                uncen_res_list.append(res_sig_uncen)

                pd.DataFrame({'round': run_id, 'del vols': censored_vols, 'N of vols needed': half_vols, 'high motion vols': outlier_vols}).to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_run_{run_id}_scrubbing_log.tsv')
    
                #del  parced_cen_res , res_sig_uncen , uncen_res_img , res_sig_cen, parced_uncen_res??
                gc.collect()
                plt.close('all')
            except:
                continue
        plt.close('all')
        #return uncen_res_list
        
        if len(cen_res_list)>1:
            ## combine directions and calculate mean 
            full_cen_res = np.concatenate(cen_res_list, axis=0)
            parced_full_cen_res = hcp.parcellate(full_cen_res, hcp.mmp)
            pd.DataFrame(parced_full_cen_res, columns = headers).to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_all_runs_space-fsLR_atlas-Glasser_desc-censored_parcelations.tsv')
            cor_mat_concat_cen = compute_conn(parced_full_cen_res, subject_out_dir, sub_label, task_label, "all_runs", "censored")
            plt.close('all')
            net_fig_concat_cen = network(cor_mat_concat_cen)
            net_fig_concat_cen.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}_all_runs_network-connectivity_censored.svg')
            
            full_uncen_res = np.concatenate(uncen_res_list, axis=0)
            parced_full_uncen_res = hcp.parcellate(full_uncen_res, hcp.mmp)
            pd.DataFrame(parced_full_uncen_res, columns = headers).to_csv(f'{subject_out_dir}/{sub_label}_task-{task_label}_all_runs_space-fsLR_atlas-Glasser_desc-uncensored_parcelations.tsv')
            ##plot nilearn parced correlation matrix
            cor_mat_concat_uncen = compute_conn(parced_full_uncen_res, subject_out_dir, sub_label, task_label, "all_runs", "uncensored")
            plt.close('all')
            net_fig_concat_uncen = network(cor_mat_concat_uncen)
            net_fig_concat_uncen.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}_all_runs_network-connectivity_uncensored.svg')
            
            plt.close('all')

        gc.collect()
        #return censored_vols, outlier_vols, half_vols
    except Exception as e:
        #error.append(sub_label)
        logging.error(traceback.format_exc())


import logging
import traceback

# Execution
for sid in subject_ID:
    try:
        logging.info(f"Starting processing subject {sid}")
        # Call the function for each subject
        fun_con(sid, run_list, task_label, data_dir, output_dir)
        logging.info(f"Successfully processed subject {sid}")
    except Exception as e:
        # Log the exception details
        logging.exception(f"Error processing subject {sid}: {e}")
        # Continue with the next subject
        continue

