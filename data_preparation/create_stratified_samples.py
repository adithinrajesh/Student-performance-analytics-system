import pandas as pd
from sklearn.model_selection import train_test_split
import os
import sys

# ==========================================
# CONFIGURATION
# ==========================================
# 1. Define Paths (Adjust 'data' to where your files actually are)
DATA_FOLDER = 'preprocessed_data' 

# We look for the files. If not found, we warn you.
files = {
    'info': '/Users/saadzain/Group-Assignment-FAIDM/data/preprocessed_data/studentInfo_preprocessed.csv',  # <--- THE NEW ONE YOU UPLOADED
    'vle': '/Users/saadzain/Group-Assignment-FAIDM/data/preprocessed_data/studentVle_preprocessed.csv', # <--- YOUR LOCAL BIG FILE
    'assess': '/Users/saadzain/Group-Assignment-FAIDM/data/preprocessed_data/studentAssessment_preprocessed.csv',
    'reg': '/Users/saadzain/Group-Assignment-FAIDM/data/preprocessed_data/studentRegistration_preprocessed.csv'
}

# 2. Output Directory
output_dir = '/Users/saadzain/Group-Assignment-FAIDM/data/preprocessed_data/sampled_preprocessed_data'
os.makedirs(output_dir, exist_ok=True)

# 3. Sampling Rate 
# We increase slightly to 10% because the population is smaller (dropped withdrawals)
SAMPLE_RATE = 0.10 
# ==========================================

def create_updated_sample():
    print(f"--- STARTING SAMPLING (Rate: {SAMPLE_RATE*100}%) ---")
    
    # ---------------------------------------------------------
    # STEP 1: LOAD THE NEW STUDENT INFO (The "Master List")
    # ---------------------------------------------------------
    print(f"Loading Master Info File: {files['info']}...")
    if not os.path.exists(files['info']):
        # Fallback: Check if it's in the current folder
        if os.path.exists('studentInfo_preprocessed.csv'):
            files['info'] = 'studentInfo_preprocessed.csv'
        else:
            print("❌ ERROR: Cannot find the new 'studentInfo_preprocessed.csv'.")
            return

    df_info = pd.read_csv(files['info'])
    
    # Ensure unique students
    unique_students = df_info.drop_duplicates(subset=['id_student'])
    print(f"Cleaned Population: {len(unique_students)} students")
    print(f"Classes: {unique_students['final_result'].unique()}")

    # ---------------------------------------------------------
    # STEP 2: STRATIFIED SAMPLING
    # ---------------------------------------------------------
    print("Selecting Stratified Sample...")
    
    # We stratify by 'final_result' (Pass/Fail/Distinction)
    _, sample_students = train_test_split(
        unique_students,
        test_size=SAMPLE_RATE,
        stratify=unique_students['final_result'], 
        random_state=42
    )
    
    selected_ids = sample_students['id_student'].unique()
    print(f"VIP List Created: {len(selected_ids)} students.")

    # Save the Sampled Info
    sample_info = df_info[df_info['id_student'].isin(selected_ids)]
    sample_info.to_csv(f"{output_dir}/studentInfo_sample.csv", index=False)
    print("-> Saved studentInfo_sample.csv")

    # ---------------------------------------------------------
    # STEP 3: FILTER STUDENT VLE (The Big Task)
    # ---------------------------------------------------------
    print(f"Processing VLE Data (from {files['vle']})...")
    
    if not os.path.exists(files['vle']):
        print(f"❌ ERROR: Could not find the BIG file '{files['vle']}'")
        print("Please edit the 'DATA_FOLDER' variable in the script to point to it.")
        return

    chunk_size = 1_000_000
    first_chunk = True
    vle_out_path = f"{output_dir}/studentVle_sample.csv"
    
    for chunk in pd.read_csv(files['vle'], chunksize=chunk_size):
        # The Magic: Keep rows ONLY if student is in our New Cleaned List
        filtered_chunk = chunk[chunk['id_student'].isin(selected_ids)]
        
        if not filtered_chunk.empty:
            mode = 'w' if first_chunk else 'a'
            header = first_chunk
            filtered_chunk.to_csv(vle_out_path, mode=mode, header=header, index=False)
            first_chunk = False
            
    print("-> Saved studentVle_sample.csv")

    # ---------------------------------------------------------
    # STEP 4: FILTER OTHERS (Assessments & Registration)
    # ---------------------------------------------------------
    for key, path in {'assess': files['assess'], 'reg': files['reg']}.items():
        if os.path.exists(path):
            print(f"Processing {key}...")
            df = pd.read_csv(path)
            sample = df[df['id_student'].isin(selected_ids)]
            sample.to_csv(f"{output_dir}/student{key.capitalize()}_sample.csv", index=False)
            print(f"-> Saved student{key.capitalize()}_sample.csv")
        else:
            print(f"⚠️ Warning: Could not find {path}. Skipping.")

    print(f"\n✅ SUCCESS! Upload the files in '{output_dir}' to GPT.")

if __name__ == "__main__":
    create_updated_sample()