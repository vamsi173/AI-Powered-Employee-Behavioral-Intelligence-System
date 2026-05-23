import pandas as pd
# pyrefly: ignore [missing-import]
from langchain_core.documents import Document

def load_and_transform_data(csv_path="data/employee_data.csv", max_rows=5000):
    # Use nrows to load only the required records instantly without parsing the 184MB file!
    df = pd.read_csv(csv_path, encoding='cp1252', low_memory=False, nrows=max_rows)
    
    # Defensive deduplication to ensure ingestion pipeline loads clean and unique entries
    initial_len = len(df)
    df = df.drop_duplicates()
    final_len = len(df)
    if initial_len > final_len:
        print(f"Removed {initial_len - final_len} duplicate records during data loading.")
    
    documents = []
    for _, row in df.iterrows():
        # Handle nans
        row = row.fillna("Unknown")
        
        name = f"{row['sub_fname']} {row['sub_lname']}"
        manager = f"{row['sup_fname']} {row['sup_lname']}"
        
        text = f"Employee {name} (Age {row['sub_age']}, {row['sub_sex']}) works as a {row['sub_role']} in {row['sub_team']} on {row['sub_shift']}. "
        text += f"Employee {name} is supervised by {manager} ({row['sup_role']}). "
        text += f"The behavioral metrics of Employee {name} are: Commitment={row['sub_commitment_h']}, Sociality={row['sub_sociality_h']}, "
        text += f"Perceptiveness={row['sub_perceptiveness_h']}, Dexterity={row['sub_dexterity_h']}, "
        text += f"Goodness={row['sub_goodness_h']}, Strength={row['sub_strength_h']}, Openmindedness={row['sub_openmindedness_h']}, "
        text += f"Workstyle={row['sub_workstyle_h']}. "
        
        # Add yearly attendance details
        text += f"In the year 2021, Employee {name} had an attendance record of {row.get('attendance_present_days', 'Unknown')} present days "
        text += f"out of {row.get('attendance_working_days', 'Unknown')} total working days. "
        text += f"Employee {name} took {row.get('attendance_leave_days', 'Unknown')} leave days on the following dates: {row.get('attendance_leave_dates', 'None')}. "
        
        if row['event_date'] != "Unknown":
            text += f"On {row['event_date']} ({row['event_weekday_name']}), a {row['behav_comptype_h']} behavior of Employee {name} was observed. "
            text += f"Efficacy metric: {row.get('actual_efficacy_h', 'Unknown')}. "

            
        metadata = {
            "employee_id": row['sub_ID'],
            "name": name,
            "team": row['sub_team'],
            "role": row['sub_role'],
            "attendance_present_days": row.get('attendance_present_days', 'Unknown'),
            "attendance_leave_days": row.get('attendance_leave_days', 'Unknown')
        }
        
        documents.append(Document(page_content=text, metadata=metadata))
        
    return documents
