
echo DALLAS
echo 0-955

subjects_string=`cat /your_path/subjects_DTI.csv`

IFS=',' read -r -a array <<< "$subjects_string"

participant_id="${array[${SLURM_ARRAY_TASK_ID}]}"

echo "participant id $participant_id"

work_dir_abs_path="/your_path/qsiprep_$participant_id"

export APPTAINER_BINDPATH="/your_path/"

image_path="/your_path/images/qsiprep_1.0.0.simg"

bids_path="/your_path/"

out_path="/your_path/"

work_dir_path="/your_path/qsiprep_$participant_id"

license_path="/your_path/license.txt"

dwi_series="${bids_path}/${participant_id}/dwi/${participant_id}_acq-DTI_run-1_dwi.nii.gz"

rm -rf ${work_dir_abs_path}
mkdir ${work_dir_abs_path}

trap "rm -rf $work_dir_abs_path" EXIT

apptainer run --cleanenv "${image_path}" \
    "${bids_path}" \
    "${out_path}" \
    participant \
    --participant-label "${participant_id}" \
    --fs-license-file "${license_path}" \
    -w "${work_dir_path}" \
    --output-resolution 1.8 \
    --verbose \
    --write-graph \
    --ignore fieldmaps \
    --b0-threshold 100 \
    --omp-nthreads 8 \
    --denoise-after-combining \
    --b0-to-t1w-transform Affine \
    --intramodal-template-transform SyN \
    --skip-bids-validation \
    --unringing-method mrdegibbs \
    --dwi-denoise-window auto

echo "finished $participant_id , removing working directory"
rm -rf ${work_dir_abs_path}
