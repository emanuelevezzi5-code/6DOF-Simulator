# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 22:09:30 2026

@author: Emanuele
"""

import pandas as pd
import os

def sanitize_config(file_path="data/spacecraft_config.xlsx"):
    """
    Loads the Excel configuration file, removes all completely empty rows/columns,
    drops any row with a NaN in the 'area' column, and saves a sanitized version.
    """
    if not os.path.exists(file_path):
        print(f"Fatal Error: {file_path} does not exist.")
        return

    print(f"Starting sanitization of: {file_path}")
    
    # Load all sheets from the Excel file
    sheets = pd.read_excel(file_path, sheet_name=None)
    
    # Create a new file name to avoid overwriting the original immediately
    clean_file = file_path.replace(".xlsx", "_CLEANED.xlsx")
    
    with pd.ExcelWriter(clean_file, engine='openpyxl') as writer:
        for sheet_name, df in sheets.items():
            print(f"\nScanning sheet: [{sheet_name}]")
            initial_shape = df.shape
            
            # 1. Destroy completely empty rows and columns (the 'ghost bounds')
            df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
            
            # 2. Target the physics-breaking NaN values directly
            # If the sheet contains surface data (has an 'area' column), drop NaN areas
            if 'Area_m2' in df.columns:
                df = df.dropna(subset=['Area_m2'])
                
            final_shape = df.shape
            rows_killed = initial_shape[0] - final_shape[0]
            cols_killed = initial_shape[1] - final_shape[1]
            
            if rows_killed > 0 or cols_killed > 0:
                print(f" -> PURGED: {rows_killed} ghost rows and {cols_killed} ghost columns.")
            else:
                print(" -> Clean. No NaNs found.")
                
            # Save the surviving, pure data back to the new Excel file
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            
    print(f"\nSanitization complete. Pristine file saved as: {clean_file}")

if __name__ == "__main__":
    sanitize_config()