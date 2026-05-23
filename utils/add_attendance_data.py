import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np

def generate_attendance_for_dataset(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return False
        
    print(f"\nProcessing file: {file_path}")
    print("-" * 50)
    
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv(file_path, encoding='cp1252', low_memory=False)
    print(f"Loaded {len(df):,} rows.")
    
    # Identify unique employee IDs
    unique_ids = df['sub_ID'].unique()
    print(f"Found {len(unique_ids)} unique employees.")
    
    # Generate all weekdays in 2021
    all_dates = pd.date_range(start='2021-01-01', end='2021-12-31')
    weekdays = all_dates[all_dates.dayofweek < 5].strftime('%Y-%m-%d').tolist()
    
    # Dictionary to hold the attendance stats for each employee
    attendance_data = {}
    
    print("Generating attendance data...")
    for sub_id in unique_ids:
        # Use employee ID as seed for deterministic generation
        rng = np.random.default_rng(int(sub_id))
        
        working_days = 250
        present_days = rng.integers(220, 246)  # 220 to 245 inclusive
        leave_days = working_days - present_days
        
        # Pick random leave dates from the weekdays
        chosen_leaves = rng.choice(weekdays, size=leave_days, replace=False)
        chosen_leaves = sorted(chosen_leaves)
        leave_dates_str = ", ".join(chosen_leaves)
        
        attendance_data[sub_id] = {
            'attendance_working_days': working_days,
            'attendance_present_days': present_days,
            'attendance_leave_days': leave_days,
            'attendance_leave_dates': leave_dates_str
        }
        
    # Map the generated stats back to the main DataFrame
    print("Mapping generated data back to dataset...")
    df['attendance_working_days'] = df['sub_ID'].map(lambda x: attendance_data[x]['attendance_working_days'])
    df['attendance_present_days'] = df['sub_ID'].map(lambda x: attendance_data[x]['attendance_present_days'])
    df['attendance_leave_days'] = df['sub_ID'].map(lambda x: attendance_data[x]['attendance_leave_days'])
    df['attendance_leave_dates'] = df['sub_ID'].map(lambda x: attendance_data[x]['attendance_leave_dates'])
    
    # Save back to CSV file
    print("Saving updated dataset back to disk...")
    df.to_csv(file_path, encoding='cp1252', index=False)
    print("Dataset updated successfully!")
    return True

def main():
    print("=" * 60)
    print("Attendance & Leave Data Generator")
    print("=" * 60)
    
    paths = [
        "data/employee_data.csv",
        "wfs_behaviors_and_records_508p-546d-98r_20220722173739.csv"
    ]
    
    for path in paths:
        generate_attendance_for_dataset(path)
        
    print("\nAttendance data generation complete for all datasets!")

if __name__ == "__main__":
    main()
