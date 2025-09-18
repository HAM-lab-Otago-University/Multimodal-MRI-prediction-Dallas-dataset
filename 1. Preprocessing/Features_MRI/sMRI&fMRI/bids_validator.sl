echo bids validator DALLAS

export APPTAINER_BINDPATH="/your_path/"

image_path="/your_path/images/bids_validator_1.14.6.simg"

bids_path="/your_path/"

apptainer run --cleanenv ${image_path} ${bids_path} 
