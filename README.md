# Dallas

**Overview of the study**:\
The present study addresses this gap using longitudinal data from the Dallas Lifespan Brain Study (Park et al., 2024). Participants aged 21 to 90 years underwent repeated MRI scans at five-year intervals, up to three times. We developed machine learning models to predict cognitive functioning using 37 neuroimaging phenotypes across five MRI modalities: task-based functional MRI (task-fMRI), resting and task functional connectivity (FC), structural MRI (sMRI), diffusion‑weighted imaging (DWI), and arterial spin labelling (ASL). Models were initially trained separately on each phenotype, followed by modality-specific and multimodal stacking, to predict out-of-sample hierarchical g-scores (Panizzon et al., 2014), which served as a proxy of individual cognitive functioning. Predicted values from these models were treated as MRI-based markers. From these predictions, we computed two types of markers: a) within-person markers, defined as the deviation of predicted values within individuals across repeats, and b) between-person markers, defined as the mean of predicted values across repeats for each individual.

Our study pursued three primary objectives. First, we aimed to estimate how accurately cognitive functioning can be predicted from MRI-based markers and to compare performance across phenotypes and their stacked combinations. Second, we sought to quantify the extent to which MRI-based markers, both within-person and between-person, derived from various neuroimaging phenotypes accounted for within-person and between-person variation in cognitive functioning, respectively. To achieve this, we employed linear mixed models to decompose within-person from between-person variance of cognitive functioning and assessed how much each MRI-based marker explained each type of variance. Third, acknowledging that cognitive functioning changes with age, we aimed to determine how much of the age-related variance in cognitive performance could be explained by these MRI-based markers; this was addressed using commonality analyses. In summary, although both within-person and between-person MRI-based markers significantly predicted cognitive functioning, between-person markers explained a substantially greater proportion of the variance and accounted for a large share of the age-related variation in cognitive functioning.


**Repository Structure**:
```text
├── 1. Preprocessing
│   ├── Features_MRI
│   │   ├── ASL
│   │   │   ├── ASL_features.py
│   │   │   └── aslprep_experiment_2.sl
│   │   ├── DWI
│   │   │   ├── DWI_features.py
│   │   │   ├── DWI_prepare_for_preprocessing.py
│   │   │   ├── qsiprep.sl
│   │   │   ├── qsirecon_ACT.sl
│   │   │   └── qsirecon_pyafq.sl
│   │   └── sMRI&fMRI
│   │       ├── bids_validator.sl
│   │       ├── FC
│   │       │   ├── FC_resting_state.py
│   │       │   ├── FC_task_Scenes.py
│   │       │   └── FC_task_Words.py
│   │       ├── fmriprep.sl
│   │       ├── mriqc.sl
│   │       ├── sMRI
│   │       │   └── Structural_MRI.py
│   │       └── task-fMRI
│   │           ├── GLM_task-fMRI_Scenes.py
│   │           └── GLM_task-fMRI_Words.py
│   ├── K-folds.py
│   └── Target_Cognitive_functioning
│       ├── G-factor_ESEM_3F.R
│       └── K-folds for Cognitive scores.py
├── 2. ML_training
│   ├── 1-lv_models
│   │   ├── EN
│   │   │   ├── EN_ASL.py
│   │   │   ├── EN_DWI_ACT.py
│   │   │   ├── EN_DWI_pyafa.py
│   │   │   ├── EN_FC.py
│   │   │   ├── EN_sMRI.py
│   │   │   ├── EN_task-fMRI_Scenes.py
│   │   │   └── EN_task-fMRI_Words.py
│   │   ├── Feature importance
│   │   │   └── Feature importance_main.py
│   │   ├── KRR
│   │   │   ├── KRR_ASL.py
│   │   │   ├── KRR_DWI_ACT.py
│   │   │   ├── KRR_DWI_pyafa.py
│   │   │   ├── KRR_FC.py
│   │   │   ├── KRR_sMRI.py
│   │   │   ├── KRR_task-fMRI_Scenes.py
│   │   │   └── KRR_task-fMRI_Words.py
│   │   ├── PLS
│   │   │   ├── PLS_ASL.py
│   │   │   ├── PLS_DWI_ACT.py
│   │   │   ├── PLS_DWI_pyafa.py
│   │   │   ├── PLS_FC.py
│   │   │   ├── PLS_sMRI.py
│   │   │   ├── PLS_task-fMRI_Scenes.py
│   │   │   └── PLS_task-fMRI_Words.py
│   │   ├── RF
│   │   │   ├── RF_ASL.py
│   │   │   ├── RF_DWI_ACT.py
│   │   │   ├── RF_DWI_pyafa.py
│   │   │   ├── RF_FC.py
│   │   │   ├── RF_sMRI.py
│   │   │   ├── RF_task-fMRI_Scenes.py
│   │   │   └── RF_task-fMRI_Words.py
│   │   └── XGB
│   │       ├── XGB_ASL.py
│   │       ├── XGB_DWI_ACT.py
│   │       ├── XGB_DWI_pyafa.py
│   │       ├── XGB_FC.py
│   │       ├── XGB_sMRI.py
│   │       ├── XGB_task-fMRI_Scenes.py
│   │       └── XGB_task-fMRI_Words.py
│   └── 2-lv_models
│       ├── Stacking_by_modality.py
│       └── Stacking_multimodal.py
└── 3. Mixed_effects_models
    └── modeling_function_main.R
```
