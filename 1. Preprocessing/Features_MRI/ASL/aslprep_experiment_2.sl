echo DALLAS
echo 0-745

subjects_string=`cat /your_path/subjects_asl.csv`

IFS=',' read -r -a array <<< "$subjects_string"

participant_id="${array[${SLURM_ARRAY_TASK_ID}]}"

echo "participant id $participant_id"

work_dir_abs_path="/your_path/aslprep_$participant_id"

export APPTAINER_BINDPATH="/your_path/"

image_path="/your_path/fMRIPREP/images/aslprep_0.7.5.simg"

bids_path="/your_path/"

out_path="/your_path/"

work_dir_path="/your_path/aslprep_$participant_id"

license_path="/your_path/fs_licence/license.txt"

fs_subjects="/your_path/freesurfer/"

rm -rf ${work_dir_abs_path}
mkdir ${work_dir_abs_path}

trap "rm -rf $work_dir_abs_path" EXIT

apptainer run --cleanenv --writable-tmpfs "${image_path}" \
    "${bids_path}" \
    "${out_path}" \
    participant \
    --participant-label "${participant_id}" \
    --fs-license-file "${license_path}" \
    -w "${work_dir_path}" \
    --output-spaces MNI152NLin2009cAsym T1w \
    --fs-subjects-dir "${fs_subjects}" \
    --nthreads 8 \
    --omp-nthreads 8 \
    --write-graph \
    --scorescrub \
    --basil \
    --smooth_kernel 5 \
    --project-goodvoxels \
    --skip_bids_validation 


echo "finished $participant_id , removing working directory"
rm -rf ${work_dir_abs_path}
