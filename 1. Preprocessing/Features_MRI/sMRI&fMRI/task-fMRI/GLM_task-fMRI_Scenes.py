#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import nibabel as nb
import nilearn as nl
from nilearn import image
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.contrasts import compute_contrast
from nilearn.plotting import plot_contrast_matrix, plot_design_matrix
from nilearn.signal import clean
from nilearn.maskers import NiftiMasker
import json
import logging
import traceback
import gc # Manages garbage collection, freeing up unused memory
import warnings
from ordered_set import OrderedSet
import hcp_utils as hcp 
#from joblib import Parallel, delayed, parallel_backend  # For parallel processing

# Configure logging
logging.basicConfig(level=logging.INFO)


# Upload list of participants completed the task 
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
    # Store columns that contain "cosine"
    # High-pass filtering to remove low-frequency drift
    movement_regs = [
        'rot_x', 'rot_x_derivative1', 'rot_y', 'rot_y_derivative1',
        'rot_z', 'rot_z_derivative1', 'trans_x', 'trans_x_derivative1',
        'trans_y', 'trans_y_derivative1', 'trans_z', 'trans_z_derivative1'
    ]
    cosine_regs = original_confs.filter(regex='^cosine').columns.tolist()
    # high-pass filtering using cosine terms and principal components
    c_comp_cor = original_confs.filter(regex='^c_comp_cor_').iloc[:, :5].columns.tolist()
    w_comp_cor = original_confs.filter(regex='^w_comp_cor_').iloc[:, :5].columns.tolist()
    
    desired_confounds = movement_regs + cosine_regs + c_comp_cor + w_comp_cor

    available_confounds = [col for col in desired_confounds if col in original_confs.columns]
    cleaned_confounds = original_confs[available_confounds].fillna(0)
    cleaned_confounds['linear_trend'] = np.arange(len(cleaned_confounds))
    return cleaned_confounds

def prepare_run_data(sub_label, run_id, task_label, data_dir, t_r):
    """
    Load and prepare data for a single run.

    Returns
    -------
    events : pd.DataFrame
        Event data.
    confounds_final : pd.DataFrame
        Cleaned confound data.
    cifti_data : np.array
        fMRI data after dummy scan removal and cleaning.
    frame_times : np.array
        Timepoints corresponding to each frame in the data.
    axes: 
    """
    # Load paths
    fmriprep_bold = os.path.join(
        data_dir,
        f"derivatives/fmriprep_24.1.1/{sub_label}/func/{sub_label}_task-{task_label}_run-{run_id}_space-fsLR_den-91k_bold.dtseries.nii"
    )
    events_file = os.path.join(
        data_dir, 
        f"/your_path/{sub_label}/func/{sub_label}_task-{task_label}_run-{run_id}_events.tsv"
    )
    conf_file = os.path.join(
        data_dir,
        f"derivatives/fmriprep_24.1.1/{sub_label}/func/{sub_label}_task-{task_label}_run-{run_id}_desc-confounds_timeseries.tsv"
    )

    # Load data
    events = pd.read_csv(events_file, sep="\t")
    confounds = pd.read_csv(conf_file, sep="\t")
    confounds_final = manage_confounds(confounds)
    confounds_final = confounds_final.fillna(0)

    # Adjust data
    frame_times = np.arange(confounds_final.shape[0]) * t_r

    mapping = {
        1: "decoded",
        2: "non-decoded",
        3: "non-decoded",
        4: "non-decoded"}

    events["trial_type"] = events["trial_type"].map(mapping)

    cifti = nb.load(fmriprep_bold)
    cifti_data = cifti.get_fdata()
    cifti_hdr = cifti.header
    #axes[0]: Scalar Axis (e.g., labels like "z-statistic" or "effect size").
    #axes[1]: Brain Axis (e.g., surface vertices or voxels associated with the brain structure).
    axes = [cifti_hdr.get_axis(i) for i in range(cifti.ndim)]
    cifti_data = clean(cifti_data, detrend=False, standardize="zscore_sample", 
                       low_pass=None, high_pass=None, t_r=t_r, standardize_confounds=False, ensure_finite=True)
    

    return events, confounds_final, cifti_data, frame_times, axes


def fit_glm(cifti_data, design_matrix):
    """
    Fit a GLM to the data.

    Returns
    -------
    labels : np.array
        Labels for the GLM model.
    estimates : np.array
        Parameter estimates for the GLM model.
    """
    labels, estimates = run_glm(cifti_data, design_matrix.values, noise_model="ar1")
    return labels, estimates


def prepare_contrasts(design_matrix):
    """
    Prepare a dictionary of named contrasts from a design matrix.

    Parameters
    ----------
    design_matrix : pd.DataFrame
        The design matrix from make_first_level_design_matrix.

    Returns
    -------
    contrasts : dict
        Dictionary mapping contrast names to contrast vectors.
    """
    import numpy as np

    # Generate an identity matrix (all zeros, diagonal 1's) of size [n_columns x n_columns]
    contrast_matrix = np.eye(design_matrix.shape[1])
    
    # Create a dictionary mapping each column name to its corresponding row in contrast_matrix
    contrasts = {
        column: contrast_matrix[i] 
        for i, column in enumerate(design_matrix.columns)
    }

    custom_contrasts = {}

    # Safely define each contrast by checking if its columns exist
    if {'decoded', 'non-decoded'}.issubset(design_matrix.columns):
        custom_contrasts['remembering'] = contrasts['decoded'] - contrasts['non-decoded']

    if {'decoded', 'non-decoded'}.issubset(design_matrix.columns):
        custom_contrasts['all_imag'] = contrasts['decoded'] + contrasts['non-decoded']
        
    return custom_contrasts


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
def convert_to_cifti (stat_map, axes):
    """
    Convert a statistical map into a CIFTI format that can be saved and visualized.

    Parameters
    ----------
    stat_map : numpy.ndarray
        A 1D or 2D statistical map (e.g., z-scores, effect sizes).
    axes : list
        The axes (header information) from a CIFTI image, which describe the brain structure.

    Returns
    -------
    map_img : nibabel.Cifti2Image
        A CIFTI image that can be saved and visualized.
    """
    # Step 1: Reshape the input statistical map.
    # The stat_map (e.g., z-scores) is reshaped into a 2D array.
    # The first dimension (-1) keeps all rows, and the second dimension ensures 1 row per map.
    map = np.reshape(stat_map, (-1, stat_map.shape[0]))
    # Step 2: Create a scalar axis.
    # A "scalar axis" is like a label for the data. Here, we call it "stat-map".
    # You can give it custom names, such as "z-map" or "effect-size".
    scalar_axis_map = nb.cifti2.ScalarAxis(['stat-map'])  # Takes a list of names, one per row
    # Step 3: Create a CIFTI header.
    # The header combines the scalar axis (labels) and the second axis (brain structure).
    # The "axes[1]" input describes the spatial brain information (e.g., cortical or subcortical).
    map_header = nb.Cifti2Header.from_axes([scalar_axis_map, axes[1]])
    # Step 4: Create a CIFTI image.
    # The "map" (data) and "map_header" are combined to produce a valid CIFTI image.
    map_img = nb.Cifti2Image(map, header = map_header) 
                
    return map_img


def manage_plots(unparced_z, unparced_eff, sub_id, contrast_t, task_label, run, output_dir):
    """
    Generate and save interactive surface plots for z-scores and effect sizes.

    Parameters
    ----------
    unparced_z : numpy.ndarray
        Unparcellated z-score map to be visualized on the brain surface.
    unparced_eff : numpy.ndarray
        Unparcellated effect size map to be visualized on the brain surface.
    sub_id : str
        Subject identifier (e.g., 'sub-001').
    contrast_t : str
        Contrast name or type (e.g., 'task-condition').
    task_label : str
        Task label (e.g., 'nback').
    run : str
        Run identifier (e.g., '1', '2').
    output_dir : str
        Directory where the plots will be saved.
    """
    # Step 1: Create an interactive surface plot for the z-score map.
    # - `hcp.mesh.inflated` specifies the inflated brain surface.
    # - `hcp.cortex_data(unparced_z)` maps the z-scores to the brain surface.
    # - `hcp.mesh.sulc` adds the sulcal (folding) map as the background for reference.
    # - `cmap='bwr'` sets the colormap to blue-white-red for positive and negative values.
    surface_zs = nl.plotting.view_surf(
        hcp.mesh.inflated,       # Inflated brain surface mesh
        hcp.cortex_data(unparced_z),  # Z-score map mapped to brain cortex
        bg_map=hcp.mesh.sulc,    # Sulcal map as background for folds
        cmap='bwr'               # Blue-white-red colormap
    )
    
    # Step 2: Save the z-score surface plot as an interactive HTML file.
    surface_zs.save_as_html(
        output_dir + '/sub-%s_task-%s_run-%s_contrast-%s_z_parcelated_plot.html'
        % (sub_id, task_label, run, contrast_t)  # File naming with subject/task/run info
    )

    # Step 3: Create an interactive surface plot for the effect size map.
    # - Same process as for the z-score plot, but using the effect size data (`unparced_eff`).
    surface_eff = nl.plotting.view_surf(
        hcp.mesh.inflated,           # Inflated brain surface mesh
        hcp.cortex_data(unparced_eff),  # Effect size map mapped to brain cortex
        bg_map=hcp.mesh.sulc,        # Sulcal map as background for folds
        cmap='bwr'                   # Blue-white-red colormap
    )

    # Step 4: Save the effect size surface plot as an interactive HTML file.
    surface_eff.save_as_html(
        output_dir + '/sub-%s_task-%s_run-%s_contrast-%s_effect_unparcelated_plot.html'
        % (sub_id, task_label, run, contrast_t)  # File naming with subject/task/run info
    )

    # Step 5: Close all open Matplotlib figures to free up system memory.
    plt.close('all')

    # Step 6: Run garbage collection to clear unused objects from memory.
    gc.collect()


def calculate_fd(confounds, subject_id, run_id):
    """
    Calculate Framewise Displacement (FD) for motion QC and generate a QC report.

    Parameters
    ----------
    confounds : pd.DataFrame
        Confounds DataFrame containing motion parameters (trans_x, trans_y, trans_z, rot_x, rot_y, rot_z).
    subject_id : str
        Subject ID (e.g., 'sub-001').
    run_id : str
        Run ID (e.g., '1').

    Returns
    -------
    fd_series : pd.Series
        Framewise Displacement for each timepoint.
    """


    # Motion parameter columns
    motion_cols = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']
    
    # Check if required columns exist
    if not set(motion_cols).issubset(confounds.columns):
        logging.warning(f"Motion columns missing for subject {subject_id}, run {run_id}")
        return pd.Series([])  # Return empty series if columns are missing
    
    # Extract motion parameters
    motion_data = confounds[motion_cols].copy()
    
    # Convert rotations from radians to mm displacement (assuming radius = 50 mm)
    for rot in ['rot_x', 'rot_y', 'rot_z']:
        motion_data[rot] *= 50
    
    # Calculate FD as the sum of absolute differences
    fd_array = np.sum(np.abs(np.diff(motion_data, axis=0)), axis=1)
    fd_series = pd.Series(fd_array, name="FD")

    # QC statistics
    qc_stats = {
        "Subject": subject_id,
        "Run": run_id,
        "Mean FD (mm)": fd_series.mean(),
        "Max FD (mm)": fd_series.max(),
        "Frames > 0.5mm (%)": (fd_series > 0.5).mean()
    }

    # Save QC statistics to CSV
    qc_df = pd.DataFrame([qc_stats])

    # Plot FD time series
    qc_fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(fd_series, color='red')
    ax.axhline(y=0.5, color='black', linestyle='--', label='Threshold (0.5 mm)')
    ax.set_title(f"Framewise Displacement (FD): {subject_id} Run {run_id}")
    ax.set_xlabel("Volume")
    ax.set_ylabel("FD (mm)")
    ax.legend()
    plt.tight_layout()

    return fd_series, qc_df, qc_fig


def combine_run_level_estimates_fixed_effects(run_outputs):
    """
    Combine run-level effect sizes, variances, and z-maps using a fixed-effects 
    approach for each contrast present across the runs.
    Weights each run’s estimate by the inverse of its variance.

    Parameters
    ----------
    run_outputs : list of dict
        A list, where each element corresponds to one run.
        Each run is a dict with keys = contrast names (e.g. "high-fog"),
        and values = {"zmap": np.array(...), 
                      "effect_size": np.array(...), 
                      "variance": np.array(...)}.
    
    Returns
    -------
    combined_results : dict
        Dictionary with keys = contrast names,
        and values = {"zmap": combined_z (np.array),
                      "effect_size": combined_beta (np.array),
                      "variance": combined_var (np.array)}.
    """
    # 1) Collect all possible contrasts across runs for a participant
    all_contrasts = set()
    for run_dict in run_outputs:
        all_contrasts.update(run_dict.keys())

    combined_results = {}

    # 2) For each contrast, gather run-level betas and variances
    for contrast in all_contrasts:
        betas = []
        variances = []

        # Collect data from runs that have this contrast
        for run_dict in run_outputs:
            if contrast in run_dict:  # If this run has the contrast
                betas.append(run_dict[contrast]["effect_size"])
                variances.append(run_dict[contrast]["variance"])

        # If some runs do not have that contrast, they are simply skipped.

        if len(betas) < 1:
            # No runs had this contrast, skip
            continue
        if len(betas) == 1:
            # Only one run has this contrast
            single_run_dict = next(r for r in run_outputs if contrast in r)
            combined_results[contrast] = {
                "effect_size": betas[0],
                "variance": variances[0],
                "zmap": single_run_dict[contrast]["zmap"],
            }
            continue

        # 3) Stack betas & variances along a new axis = (num_runs, num_vertices)
        betas = np.stack(betas, axis=0)      # shape => (N_runs, 91282)
        variances = np.stack(variances, axis=0)  # shape => (N_runs, 91282)

        # 4) Fixed-effects combination
        #    inv_vars = 1.0 / sigma_i^2
        #    combined_beta = sum(betas_i * inv_vars_i) / sum(inv_vars_i)
        #    combined_var = 1.0 / sum(inv_vars_i)
        #    combined_z = combined_beta / sqrt(combined_var)

        # to avoid division by 0
        variances[variances < 1e-6] = 1e-6
        inv_vars = 1.0 / variances  # inverse variance: shape = (N_runs, 91282) 
        sum_inv_vars = np.sum(inv_vars, axis=0)  # the sum of weights across runs: shape = (91282,)

        sum_weighted_betas = np.sum(betas * inv_vars, axis=0)  # multiply each run’s betas by its weight and sum across runs: shape = (91282,)
        combined_beta = sum_weighted_betas / sum_inv_vars # then divide by the sum of weights
        
        combined_var = 1.0 / sum_inv_vars
        combined_z = combined_beta / np.sqrt(combined_var)

        # 5) Store combined results
        combined_results[contrast] = {
            "effect_size": combined_beta,
            "variance": combined_var,
            "zmap": combined_z,
        }

    return combined_results

def run_subject_glm(run_list, sub_label, task_label, data_dir, output_dir):
    """
    Main function to compute GLM contrasts for a subject 
    """
    try:
        # Create subject-specific output directory
        subject_out_dir = os.path.join(output_dir, f'{sub_label}')
        os.makedirs(subject_out_dir, exist_ok=True)

        # Load repetition time (TR) from fMRIPrep JSON
        t_r = load_repetition_time(data_dir, sub_label, task_label)
        #logging.info(f"Loaded TR for subject {sub_label}: {t_r} seconds")

        # Initialize storage for z-scores, effect sizes, and variances
        glm_mult_run = []
        
        for run_id in run_list:
            logging.info(f"Processing run {run_id} for subject {sub_label}")
            
            # Prepare data files for the current run
            events, confounds, cifti_data, frame_times, axes = prepare_run_data(
                sub_label, run_id, task_label, data_dir, t_r
            )
    
            # Calculate FD and generate QC report
            fd_series, qc_df, qc_fig = calculate_fd(confounds, sub_label, run_id)
            fd_series.to_csv(f"{subject_out_dir}/{sub_label}_framewise_displacement_run-{run_id}.csv")
            qc_df.to_csv(f"{subject_out_dir}/{sub_label}_motion_qc_run-{run_id}.csv")
            if qc_fig:
                qc_fig.savefig(f"{subject_out_dir}/{sub_label}_run-{run_id}_FD_plot.png")
                plt.close(qc_fig)
            
            # Create design matrix
            design_matrix = make_first_level_design_matrix(
                frame_times=frame_times,
                events=events,
                hrf_model="spm",
                add_regs=confounds,
                high_pass=0,
                drift_model=None,
            )
            design_matrix.to_csv(f"{subject_out_dir}/design_matrix_run-{run_id}.csv")
            
            # Plot the design matrix
            plot_design_matrix(design_matrix)
            plt.savefig(f"{subject_out_dir}/design_matrix_run-{run_id}.png")
    
            # GLM fitting
            labels, estimates = fit_glm(cifti_data, design_matrix)
    
            contrast_results = {} 
            # Define and process contrasts
            contrasts = prepare_contrasts(design_matrix)
            for contrast_name, contrast_vector in contrasts.items():
                contrast_map = compute_contrast(labels, estimates, contrast_vector, stat_type="t")
    
                zmap = contrast_map.z_score()
                effect_size = contrast_map.effect_size()
                variance = contrast_map.effect_variance()
    
                # Save each result in a dictionary keyed by contrast name 
                contrast_results[contrast_name] = { 
                    "zmap": zmap,
                    "effect_size": effect_size,
                    "variance": variance
                }
    
                #plot contrast design
                contrast_plot = plot_contrast_matrix(
                contrast_vector,
                design_matrix,
                colorbar=True,
                )
                contrast_plot.set_xlabel(contrast_name)
                contrast_plot.figure.set_figheight(2)
                contrast_plot.figure.set_constrained_layout(True)
                contrast_plot.figure.savefig(f'{subject_out_dir}/{sub_label}_task-{task_label}-_run-{run_id}_contrast-{contrast_name}.svg')
                plt.close('all')
            # Save this run
            glm_mult_run.append(contrast_results)
            
        # Combine run-level effect sizes, variances, and z-maps using a fixed-effects approach
        glm_combined = combine_run_level_estimates_fixed_effects(glm_mult_run)

        # Download results
        for contrast in glm_combined:
            parced_z, unparced_z = R_P(glm_combined[contrast]['zmap'])
            parced_eff, unparced_eff = R_P(glm_combined[contrast]['effect_size'])
            headers = list(hcp.mmp.labels.values())[1:]
            
            # Save parcellated z-scores and effect sizes to TSV files
            pd.DataFrame(parced_z, columns=headers).to_csv(f"{subject_out_dir}/{sub_label}_task-{task_label}_combined-runs_contrast-{contrast}_z_parcelations.tsv", sep='\t', index=False)
            pd.DataFrame(parced_eff, columns=headers).to_csv(f"{subject_out_dir}/{sub_label}_task-{task_label}_combined-runs_contrast-{contrast}_effectsize_parcelations.tsv", sep='\t', index=False)
            # Convert and save z-score maps and effect size maps in CIFTI format
            z_img = convert_to_cifti(glm_combined[contrast]['zmap'], axes)
            z_img.to_filename(f"{subject_out_dir}/{sub_label}_task-{task_label}_combined-runs_contrast-{contrast}_space-fsLR_den-91k_stat-z.dtseries.nii")
            eff_img = convert_to_cifti(glm_combined[contrast]['effect_size'], axes)
            eff_img.to_filename(f"{subject_out_dir}/{sub_label}_task-{task_label}_combined-runs_contrast-{contrast}_space-fsLR_den-91k_stat-effect.dtseries.nii")
            
            # Convert and save unparcellated (unparced) z-score and effect size maps
            unp_z_img = convert_to_cifti(unparced_z, axes)
            unp_z_img.to_filename(f"{subject_out_dir}/{sub_label}_task-{task_label}_combined-runs_contrast-{contrast}_space-fsLR_den-91k_stat-z_unparcellated.dtseries.nii")
            
            unp_eff_img = convert_to_cifti(unparced_eff, axes)
            unp_eff_img.to_filename(f"{subject_out_dir}/{sub_label}_task-{task_label}_combined-runs_contrast-{contrast}_space-fsLR_den-91k_stat-effect_unparcellated.dtseries.nii")
            
            # Plot contrast maps and save as interactive HTML
            manage_plots(unparced_z, glm_combined[contrast]['effect_size'], sub_label, contrast, task_label, "combined", subject_out_dir)
            plt.close('all')
        
        logging.info(f"Finished subject {sub_label}")
        return glm_mult_run

    except Exception as e:
        logging.error(f"Error with subject {sub_label}: {traceback.format_exc()}")


# Set working paths

data_dir = '/your_path/'
output_dir = "/your_path/"
os.makedirs(output_dir, exist_ok=True)

task_label = "Scenes"
space_label = "MNI152NLin2009cAsym"
run_list = ["1", "2", "3"]

import warnings
warnings.filterwarnings("ignore", "divide by zero encountered in divide", RuntimeWarning)

# Execution
for sid in subject_ID:
    try:
        logging.info(f"Starting processing subject {sid}")
            
        # Call the function for each subject
        run_subject_glm(run_list, sid, task_label, data_dir, output_dir)
        logging.info(f"Successfully processed subject {sid}")
    except Exception as e:
        logging.error(f"Error processing subject {sid}: {traceback.format_exc()}")

