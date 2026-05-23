import os
import shutil
import pandas as pd

def deduplicate_file(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return False
        
    print(f"\nProcessing file: {file_path}")
    print("-" * 50)
    
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv(file_path, encoding='cp1252', low_memory=False)
    initial_shape = df.shape
    print(f"Original shape: {initial_shape[0]:,} rows, {initial_shape[1]} columns")
    
    # Check exact row-level duplicates
    exact_duplicates = df.duplicated().sum()
    print(f"Exact row-level duplicates found: {exact_duplicates:,}")
    
    # Check duplicates on supervisor records (sub_ID + event_date + record_comptype)
    # This is a common logical duplicate in behavioral event tracking
    logical_dup_keys = ['sub_ID', 'event_date', 'record_comptype']
    logical_duplicates = df.duplicated(subset=logical_dup_keys).sum()
    print(f"Logical duplicates on {logical_dup_keys}: {logical_duplicates:,}")
    
    # We will deduplicate exact duplicate rows to maintain data integrity
    if exact_duplicates > 0:
        # Create a backup before modifying
        backup_path = file_path + ".backup"
        print(f"Creating backup: {backup_path}")
        shutil.copyfile(file_path, backup_path)
        
        # Drop exact duplicates
        df_clean = df.drop_duplicates()
        final_shape = df_clean.shape
        print(f"Deduplicated shape: {final_shape[0]:,} rows")
        
        # Save back to file
        print("Saving cleaned dataset back to disk...")
        df_clean.to_csv(file_path, encoding='cp1252', index=False)
        print("Dataset successfully deduplicated and updated!")
    else:
        print("No exact duplicate rows found. No file modifications needed.")
        
    return True

def main():
    print("=" * 60)
    print("Employee Dataset Deduplication Utility")
    print("=" * 60)
    
    # In the workspace, we have two copies of the employee dataset:
    # 1. data/employee_data.csv (used by RAG)
    # 2. wfs_behaviors_and_records_508p-546d-98r_20220722173739.csv (original backup)
    
    paths = [
        "data/employee_data.csv",
        "wfs_behaviors_and_records_508p-546d-98r_20220722173739.csv"
    ]
    
    for path in paths:
        deduplicate_file(path)
        
    print("\nDeduplication scan complete!")

if __name__ == "__main__":
    main()
