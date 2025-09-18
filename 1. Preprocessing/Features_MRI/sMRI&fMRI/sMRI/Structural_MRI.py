#!/usr/bin/env python
# coding: utf-8

# In[15]:


import pandas as pd
import os
import glob


# In[16]:


def parse_aparc_stats(file_path, hemisphere):
    """
    Parses a FreeSurfer aparc.a2009s.stats file and extracts Surface Area values.
    It first extracts the column mapping from the header line that contains "ColHeaders".
    """
    data = {}
    col_mapping = None

    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith('#'):
                # Look for the header line that contains the column names.
                if 'ColHeaders' in line:
                    tokens = line.strip().split()[2:]  # Skip "#" and "ColHeaders"
                    col_mapping = {col: i for i, col in enumerate(tokens)}
                continue  # Skip header lines

            if col_mapping is None:
                continue

            columns = line.split()
            # Retrieve the region name and surface area using the column mapping
            region = columns[col_mapping['StructName']]
            surface_area = columns[col_mapping['SurfArea']]
            data[f"{hemisphere}_{region}"] = float(surface_area)
    return data

def create_cort_df(subjects, base_path):
    """
    Iterates over subjects, parsing the left and right hemisphere stats files,
    and creates a DataFrame with the Surface Area values for each Destrieux region.
    """
    all_data = []
    for subject_id in subjects:
        lh_file = os.path.join(base_path, subject_id, "stats", "lh.aparc.a2009s.stats")
        rh_file = os.path.join(base_path, subject_id, "stats", "rh.aparc.a2009s.stats")
        
        if os.path.exists(lh_file) and os.path.exists(rh_file):
            lh_data = parse_aparc_stats(lh_file, 'lh')
            rh_data = parse_aparc_stats(rh_file, 'rh')
            combined_data = {'SubjectID': subject_id, **lh_data, **rh_data}
            all_data.append(combined_data)
        else:
            print(f"Files missing for subject {subject_id}. Skipping.")
    
    df = pd.DataFrame(all_data)
    return df



base_path = "/your_path/freesurfer/"


# Create a pattern to match folders starting with "sub-" and containing "wave"
pattern = os.path.join(base_path, "sub-*wave*")

# Get all matching folder paths and extract just the folder names
subjects = [os.path.basename(folder) for folder in glob.glob(pattern) if os.path.isdir(folder)]



df_SurfArea_Destrieux = create_cort_df(subjects, base_path)
df_SurfArea_Destrieux.set_index('SubjectID', inplace = True)



df_SurfArea_Destrieux.to_csv('/your_path/CorticalSurfaceArea.csv')


def parse_aparc_stats(file_path, hemisphere):
    """
    Parses a FreeSurfer aparc.a2009s.stats file and extracts Surface Area values.
    It first extracts the column mapping from the header line that contains "ColHeaders".
    """
    data = {}
    col_mapping = None

    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith('#'):
                # Look for the header line that contains the column names.
                if 'ColHeaders' in line:
                    tokens = line.strip().split()[2:]  # Skip "#" and "ColHeaders"
                    col_mapping = {col: i for i, col in enumerate(tokens)}
                continue  # Skip header lines

            if col_mapping is None:
                # We haven't found the column mapping yet.
                continue

            columns = line.split()
            # Retrieve the region name and surface area using the column mapping
            region = columns[col_mapping['StructName']]
            surface_area = columns[col_mapping['ThickAvg']]
            data[f"{hemisphere}_{region}"] = float(surface_area)
    return data

def create_cort_df(subjects, base_path):
    """
    Iterates over subjects, parsing the left and right hemisphere stats files,
    and creates a DataFrame with the Surface Area values for each Destrieux region.
    """
    all_data = []
    for subject_id in subjects:
        lh_file = os.path.join(base_path, subject_id, "stats", "lh.aparc.a2009s.stats")
        rh_file = os.path.join(base_path, subject_id, "stats", "rh.aparc.a2009s.stats")
        
        if os.path.exists(lh_file) and os.path.exists(rh_file):
            lh_data = parse_aparc_stats(lh_file, 'lh')
            rh_data = parse_aparc_stats(rh_file, 'rh')
            combined_data = {'SubjectID': subject_id, **lh_data, **rh_data}
            all_data.append(combined_data)
        else:
            print(f"Files missing for subject {subject_id}. Skipping.")
    
    df = pd.DataFrame(all_data)
    return df




df_CortThick_Destrieux = create_cort_df(subjects, base_path)
df_CortThick_Destrieux.set_index('SubjectID', inplace = True)
df_CortThick_Destrieux



df_CortThick_Destrieux.to_csv('/your_path/CorticalThickness.csv')


def parse_aparc_stats(file_path):
    """
    Parses a FreeSurfer aseg.stats file and extracts subcortical volume.
    It first extracts the column mapping from the header line that contains "ColHeaders".
    """
    data = {}
    col_mapping = None

    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith('#'):
                # Look for the header line that contains the column names.
                if 'ColHeaders' in line:
                    tokens = line.strip().split()[2:]  # Skip "#" and "ColHeaders"
                    col_mapping = {col: i for i, col in enumerate(tokens)}
                continue  # Skip header lines

            if col_mapping is None:
                # We haven't found the column mapping yet.
                continue

            columns = line.split()
            # Retrieve the region name and surface area using the column mapping
            region = columns[col_mapping['StructName']]
            surface_area = columns[col_mapping['Volume_mm3']]
            data[f"{region}"] = float(surface_area)
    return data

def create_cort_df(subjects, base_path):
    """
    Iterates over subjects, parsing the left and right hemisphere stats files,
    and creates a DataFrame with the Surface Area values for each Destrieux region.
    """
    all_data = []
    for subject_id in subjects:
        file = os.path.join(base_path, subject_id, "stats", "aseg.stats")
        
        if os.path.exists(file):
            data = parse_aparc_stats(file)
            combined_data = {'SubjectID': subject_id, **data}
            all_data.append(combined_data)
        else:
            print(f"Files missing for subject {subject_id}. Skipping.")
    
    df = pd.DataFrame(all_data)
    return df



df_SubcVol = create_cort_df(subjects, base_path)
df_SubcVol.set_index('SubjectID', inplace = True)
df_SubcVol


df_SubcVol.to_csv('/your_path/SubcorticalVolume.csv')


def parse_aparc_stats(file_path, hemisphere):
    """
    Parses a FreeSurfer aparc.a2009s.stats file and extracts Surface Area values.
    It first extracts the column mapping from the header line that contains "ColHeaders".
    """
    data = {}
    col_mapping = None

    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith('#'):
                # Look for the header line that contains the column names.
                if 'ColHeaders' in line:
                    tokens = line.strip().split()[2:]  # Skip "#" and "ColHeaders"
                    col_mapping = {col: i for i, col in enumerate(tokens)}
                continue  # Skip header lines

            if col_mapping is None:
                # We haven't found the column mapping yet.
                continue

            columns = line.split()
            # Retrieve the region name and surface area using the column mapping
            region = columns[col_mapping['StructName']]
            surface_area = columns[col_mapping['GrayVol']]
            data[f"{hemisphere}_{region}"] = float(surface_area)
    return data

def create_cort_df(subjects, base_path):
    """
    Iterates over subjects, parsing the left and right hemisphere stats files,
    and creates a DataFrame with the Surface Area values for each Destrieux region.
    """
    all_data = []
    for subject_id in subjects:
        lh_file = os.path.join(base_path, subject_id, "stats", "lh.aparc.a2009s.stats")
        rh_file = os.path.join(base_path, subject_id, "stats", "rh.aparc.a2009s.stats")
        
        if os.path.exists(lh_file) and os.path.exists(rh_file):
            lh_data = parse_aparc_stats(lh_file, 'lh')
            rh_data = parse_aparc_stats(rh_file, 'rh')
            combined_data = {'SubjectID': subject_id, **lh_data, **rh_data}
            all_data.append(combined_data)
        else:
            print(f"Files missing for subject {subject_id}. Skipping.")
    
    df = pd.DataFrame(all_data)
    return df


df_CorticalVol = create_cort_df(subjects, base_path)
df_CorticalVol.set_index('SubjectID', inplace = True)



df_CorticalVol.to_csv('/your_path/CorticalVolume.csv')

def extract_measurements(file_path):
    # read all lines from the file
    with open(file_path, 'r') as f:
        lines = f.readlines()

    # filter lines that start with "# Measure"
    measure_lines = [line.strip() for line in lines if line.startswith("# Measure")]

    # each line is of the form:
    # Measure <measure>, <alias>, <description>, <value>, <units>
    data = []
    for line in measure_lines:
        # remove the prefix "# Measure " (note the space)
        line_clean = line[len("# Measure "):]
        # split by comma and trim whitespace
        parts = [part.strip() for part in line_clean.split(',')]
        if len(parts) != 5:
            print(f"Skipping line with unexpected format: {line}")
            continue
        data.append(parts)

    # create a dataframe with columns for the measure info
    df = pd.DataFrame(data, columns=['area', 'measure', 'description', 'value', 'units'])
    df.drop(columns = ['area', 'description', 'units'], inplace = True)
    # convert the value to a numeric type
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    #selection = ['CortexVol', 'CerebralWhiteMatterVol', 'SubCortGrayVol', 'BrainSegVol-to-eTIV', 'eTIV']
    #df_sort = df[df['measure'].isin(selection)].copy()
    fin = pd.DataFrame([df.set_index('measure')['value'].to_dict()])
    return fin


all_data = {}
for subject_id in subjects:
    file = os.path.join(base_path, subject_id, "stats", "aseg.stats")
    
    if os.path.exists(file):
        data = extract_measurements(file)
        #data['SubjectID'] = subject_id
        all_data[subject_id] = data
    else:
        print(f"Files missing for subject {subject_id}. Skipping.")
TotBrVol = pd.concat(all_data, names=['SubjectID']).reset_index(level=0)
TotBrVol.set_index('SubjectID', inplace = True)


TotBrVol.to_csv('/your_path/TotalBrainVolume.csv')
