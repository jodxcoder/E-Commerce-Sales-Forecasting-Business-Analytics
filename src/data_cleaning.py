import pandas as pd
import numpy as np
import os

def clean_data():
    raw_path = 'data/raw_superstore_sales.csv'
    
    # Check if raw data exists before trying to read it
    if not os.path.exists(raw_path):
        print(f"Error: {raw_path} not found! Run src/data_loader.py first.")
        return
        
    print("--- STEP 1: LOADING RAW DATA ---")
    # Load with Latin-1 encoding to prevent crashes with special characters
    df = pd.read_csv(raw_path, encoding='ISO-8859-1')
    print(f"Loaded raw data successfully. Shape: {df.shape} (Rows, Columns)")
    
    print("\n--- STEP 2: REMOVING DUPLICATES ---")
    duplicate_count = df.duplicated().sum()
    print(f"Number of duplicate rows found: {duplicate_count}")
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Removed duplicates. New Shape: {df.shape}")
        
    print("\n--- STEP 3: CONVERTING DATES TO DATETIME FORMAT ---")
    # Convert date strings into proper pandas datetime objects
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    min_date = df['Order Date'].min().date()
    max_date = df['Order Date'].max().date()
    print(f"Date range of transactions: {min_date} to {max_date}")
    
    print("\n--- STEP 4: HANDLING MISSING VALUES ---")
    # Check for missing values in critical columns
    for col in ['Sales', 'Profit', 'Quantity', 'Discount']:
        missing_count = df[col].isnull().sum()
        print(f"Missing values in column '{col}': {missing_count}")
        if missing_count > 0:
            # Impute missing values with the median of their specific Sub-Category
            df[col] = df.groupby('Sub-Category')[col].transform(lambda x: x.fillna(x.median()))
            print(f"  -> Imputed {missing_count} missing values in '{col}' using Sub-Category median.")
            
    print("\n--- STEP 5: FILTERING OUT INVALID VALUES ---")
    # Ensure all sales and quantities are positive numbers
    invalid_sales = (df['Sales'] <= 0).sum()
    invalid_qty = (df['Quantity'] <= 0).sum()
    print(f"Rows with Sales <= 0: {invalid_sales}")
    print(f"Rows with Quantity <= 0: {invalid_qty}")
    
    if invalid_sales > 0 or invalid_qty > 0:
        df = df[(df['Sales'] > 0) & (df['Quantity'] > 0)].copy()
        print(f"Filtered out invalid rows. New Shape: {df.shape}")
        
    print("\n--- STEP 6: CHRONOLOGICAL SORTING ---")
    # Sort chronologically by Order Date and reset the dataframe index.
    # This is essential for time-series forecasting!
    df = df.sort_values(by='Order Date').reset_index(drop=True)
    print("Sorted dataset chronologically by Order Date.")
    
    # Save the cleaned dataset
    clean_path = 'data/cleaned_sales.csv'
    df.to_csv(clean_path, index=False)
    print(f"\nCleaned dataset saved successfully to: '{clean_path}'")
    print(f"Final dataset shape: {df.shape}")

if __name__ == "__main__":
    clean_data()
