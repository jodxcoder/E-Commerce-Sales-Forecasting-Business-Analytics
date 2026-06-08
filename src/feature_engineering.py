import pandas as pd
import numpy as np
import os

def engineer_features():
    clean_path = 'data/cleaned_sales.csv'
    if not os.path.exists(clean_path):
        print(f"Error: {clean_path} not found! Run src/data_cleaning.py first.")
        return None
    
    print("=" * 60)
    print("STARTING FEATURE ENGINEERING")
    print("=" * 60)
    
    df = pd.read_csv(clean_path)
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    
    # -------------------------------------------------------------------------
    # STEP 1: Aggregate daily transactions to monthly level
    # -------------------------------------------------------------------------
    print("STEP 1: Monthly Aggregation")
    monthly = df.set_index('Order Date').resample('ME').agg(
        Sales=('Sales', 'sum'),
        Profit=('Profit', 'sum'),
        Order_Count=('Order ID', 'nunique'),
        Avg_Discount=('Discount', 'mean'),
        Avg_Quantity=('Quantity', 'mean'),
        Total_Quantity=('Quantity', 'sum')
    ).reset_index()
    
    monthly.rename(columns={'Order Date': 'Date'}, inplace=True)
    print(f"Monthly records created: {len(monthly)}")
    
    # -------------------------------------------------------------------------
    # STEP 2: Calendar / Seasonal Features
    # -------------------------------------------------------------------------
    print("\nSTEP 2: Calendar Features")
    
    monthly['Month'] = monthly['Date'].dt.month
    monthly['Quarter'] = monthly['Date'].dt.quarter
    monthly['Year'] = monthly['Date'].dt.year
    monthly['Is_Holiday_Season'] = monthly['Month'].isin([11, 12]).astype(int)
    
    # -------------------------------------------------------------------------
    # STEP 3: Lag Features
    # -------------------------------------------------------------------------
    print("\nSTEP 3: Lag Features")
    
    for lag in [1, 2, 3]:
        monthly[f'Sales_Lag_{lag}'] = monthly['Sales'].shift(lag)
    
    # -------------------------------------------------------------------------
    # STEP 4: Rolling Window Features
    # -------------------------------------------------------------------------
    print("\nSTEP 4: Rolling Window Features")
    
    monthly['Rolling_Mean_3'] = monthly['Sales'].shift(1).rolling(window=3).mean()
    monthly['Rolling_Mean_6'] = monthly['Sales'].shift(1).rolling(window=6).mean()
    monthly['Rolling_Std_3'] = monthly['Sales'].shift(1).rolling(window=3).std()
    
    # -------------------------------------------------------------------------
    # STEP 5: Derived Features
    # -------------------------------------------------------------------------
    print("\nSTEP 5: Derived Features")
    
    monthly['Profit_Margin'] = (monthly['Profit'] / monthly['Sales']) * 100
    
    # -------------------------------------------------------------------------
    # STEP 6: Save
    # -------------------------------------------------------------------------
    print("\nSTEP 6: Saving")
    
    output_path = 'data/monthly_features.csv'
    monthly.to_csv(output_path, index=False)
    
    print(f"\nFeature dataset saved to: '{output_path}'")
    print(f"Shape: {monthly.shape}")
    print(f"Usable rows: {len(monthly.dropna())}")
    
    return monthly

if __name__ == "__main__":
    engineer_features()
