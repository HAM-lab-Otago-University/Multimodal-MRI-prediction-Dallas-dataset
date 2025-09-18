#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import json

def get_subjects(local_dir):
    subjects = [d for d in os.listdir(local_dir) if d.startswith('sub-')]
    return subjects

def save_subjects_sessions(local_dir, output_file):
    subjects = get_subjects(local_dir)
    print(f"Subjects and Sessions: {subjects}")
    with open(output_file, 'w') as f:
        json.dump(subjects, f, indent=4)
    print(f"Subjects and Sessions saved to {output_file}")

def generate_bidsignore(local_dir, subjects):
    ignore_paths = []
    for subject in subjects:
        for folder in ['func', 'pet', 'perf']:
            ignore_paths.append(os.path.join(subject, folder))
    
    # Add other folders to the ignore list
    ignore_paths.append('scripts')
    ignore_paths.append('subjects_list.json')

    print(f"Ignore paths: {ignore_paths}")

    bidsignore_path = os.path.join(local_dir, '.bidsignore')
    with open(bidsignore_path, 'w') as f:
        for path in ignore_paths:
            f.write(f"{path}\n")
    print(f".bidsignore file generated at {bidsignore_path}")

def display_bidsignore_content(bidsignore_path):
    # Check if the file exists
    if os.path.exists(bidsignore_path):
        with open(bidsignore_path, 'r') as f:
            bidsignore_content = f.read()
        print("Content of .bidsignore file:")
        print(bidsignore_content)
    else:
        print(".bidsignore file does not exist.")

if __name__ == "__main__":
    local_dir = "/your_path/"
    subjects_list_file = os.path.join(local_dir, "subjects_list.json")
    
    # Get subjects and sessions
    subjects = get_subjects(local_dir)
    
    # Save the list of subjects and sessions
    save_subjects_sessions(local_dir, subjects_list_file)
    
    # Check if the subjects_list.json file was created
    if os.path.exists(subjects_list_file):
        print(f"{subjects_list_file} has been created successfully.")
    else:
        print(f"Failed to create {subjects_list_file}.")
    
    # Generate .bidsignore file
    generate_bidsignore(local_dir, subjects)
    
    # Display the content of .bidsignore file
    display_bidsignore_content(os.path.join(local_dir, '.bidsignore'))


def update_json_files(local_dir):
    subjects_list = get_subjects(local_dir)
    
    for subject in subjects_list:
        json_file_path = os.path.join(local_dir, subject, 'dwi', f'{subject}_acq-DTI_run-1_dwi.json')
        if os.path.exists(json_file_path):
            with open(json_file_path, 'r') as f:
                data = json.load(f)

            data["TotalReadoutTime"] = 0.1
            data["PhaseEncodingDirection"] = "j"
                
            # Write the updated data back to the JSON file
            with open(json_file_path, 'w') as f:
                json.dump(data, f, indent=4)
                
            print(f"Updated {json_file_path}")
        else:
            print(f"{json_file_path} does not exist.")

local_dir = "/your_path/"
    
# Update JSON files
update_json_files(local_dir)
