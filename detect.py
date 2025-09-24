import pandas as pd
import os

# Path to your file
file_path = r"C:\\Users\\SRI VAISHNAV\Desktop\\lang chain\\customer_training.xlsx"

# Detect file type based on extension
file_ext = os.path.splitext(file_path)[1].lower()

try:
    if file_ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path, engine="openpyxl")
        print("File detected as Excel. Successfully loaded.")
    elif file_ext == '.csv':
        df = pd.read_csv(file_path)
        print("File detected as CSV. Successfully loaded.")
    else:
        raise ValueError(f"Unsupported file type: {file_ext}")

    # Display first few rows
    print(df.head())

except Exception as e:
    print(f"Error reading file: {e}")
