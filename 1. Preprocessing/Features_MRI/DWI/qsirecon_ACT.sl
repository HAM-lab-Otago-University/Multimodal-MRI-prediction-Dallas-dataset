
echo DALLAS
echo 0-954

subjects_string=`cat /your_path/subjects_recon.csv`

IFS=',' read -r -a array <<< "$subjects_string"

participant_id="${array[${SLURM_ARRAY_TASK_ID}]}"

echo "participant id $participant_id"

work_dir_abs_path="/your_path/qsirecon_$participant_id"

export APPTAINER_BINDPATH="/your_path/"

image_path="/your_path/images/qsirecon_1.0.0.simg"

bids_path="/your_path/"

out_path="/your_path/"

work_dir_path="/your_path/qsirecon_$participant_id"

license_path="/your_path/license.txt"

fs_subjects="/your_path/"

rm -rf ${work_dir_abs_path}
mkdir ${work_dir_abs_path}

trap "rm -rf $work_dir_abs_path" EXIT

apptainer run --containall --writable-tmpfs \
    "${image_path}" \
    "${bids_path}" \
    "${out_path}" \
    participant \
    --participant-label "${participant_id}" \
    --fs-license-file "${license_path}" \
    -w "${work_dir_path}" \
    --input-type qsiprep \
    --nthreads 8 \
    --omp-nthreads 8 \
    --recon-spec mrtrix_singleshell_ss3t_ACT-hsvs \
    --fs-subjects-dir "${fs_subjects}"\
    --atlases 4S156Parcels 4S256Parcels 4S456Parcels Gordon333Ext \
    --write-graph \
    -v -v

echo "finished $participant_id , removing working directory"
rm -rf ${work_dir_abs_path}
