import pandas as pd
import numpy as np
import os
from statsmodels.tsa.stattools import adfuller
from pmdarima import auto_arima
from xgboost import XGBRegressor
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')

def run_forecasting():
    features_path = 'data/monthly_features.csv'
    if not os.path.exists(features_path):
        print(f"Error: {features_path} not found! Run src/feature_engineering.py first.")
        return
        
    df = pd.read_csv(features_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # =========================================================================
    # STEP 1: STATIONARITY CHECK (ADF TEST)
    # =========================================================================
    print("=" * 60)
    print("STEP 1: STATIONARITY CHECK (ADF TEST)")
    print("=" * 60)
    
    # We test the raw monthly sales column
    sales_series = df['Sales']
    adf_result = adfuller(sales_series)
    p_value = adf_result[1]
    
    print(f"ADF Statistic: {adf_result[0]:.4f}")
    print(f"p-value: {p_value:.4f}")
    if p_value < 0.05:
        print("Result: Sales series is STATIONARY (p < 0.05).")
    else:
        print("Result: Sales series is NON-STATIONARY (p >= 0.05). Differencing is needed.")
        
    # =========================================================================
    # STEP 2: CHRONOLOGICAL TRAIN/TEST SPLIT
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: CHRONOLOGICAL TRAIN/TEST SPLIT")
    print("=" * 60)
    
    # We drop the first 6 rows because they contain NaNs from our lag/rolling features
    model_data = df.dropna().reset_index(drop=True)
    
    # Split: Keep last 6 months as Test, use everything else for Training
    test_months = 6
    train_df = model_data[:-test_months]
    test_df = model_data[-test_months:]
    
    print(f"Total usable records: {len(model_data)}")
    print(f"Training set: {len(train_df)} months ({train_df['Date'].min().date()} to {train_df['Date'].max().date()})")
    print(f"Testing set:  {len(test_df)} months ({test_df['Date'].min().date()} to {test_df['Date'].max().date()})")
    
    # =========================================================================
    # STEP 3: ARIMA FORECASTING
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: TRAINING ARIMA MODEL")
    print("=" * 60)
    
    # ARIMA models only require the target variable (Sales)
    train_sales = train_df['Sales'].values
    
    # auto_arima searches for the best (p, d, q) combination automatically
    arima_model = auto_arima(
        train_sales, 
        seasonal=True, 
        m=12,  # Monthly seasonality cycle
        stepwise=True, 
        suppress_warnings=True
    )
    print(f"Best ARIMA model chosen: {arima_model.summary().tables[0].data[1][1]}")
    
    # Forecast the next 6 months (the length of the test set)
    arima_forecast = arima_model.predict(n_periods=test_months)
    
    # =========================================================================
    # STEP 4: XGBOOST FORECASTING (ML MODEL)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: TRAINING XGBOOST REGRESSOR")
    print("=" * 60)
    
    # Define features to feed the ML model (cannot include Date, Sales, or Profit directly)
    feature_cols = ['Sales_Lag_1', 'Sales_Lag_2', 'Sales_Lag_3', 
                    'Rolling_Mean_3', 'Rolling_Mean_6', 'Rolling_Std_3',
                    'Month', 'Quarter', 'Is_Holiday_Season', 'Avg_Discount']
    
    X_train = train_df[feature_cols]
    y_train = train_df['Sales']
    X_test = test_df[feature_cols]
    
    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42)
    xgb_model.fit(X_train, y_train)
    
    xgb_forecast = xgb_model.predict(X_test)
    
    # =========================================================================
    # STEP 5: PROPHET FORECASTING
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 5: TRAINING FB PROPHET MODEL")
    print("=" * 60)
    
    # Prophet requires exact column names: 'ds' (datestamp) and 'y' (target value)
    prophet_train = train_df[['Date', 'Sales']].rename(columns={'Date': 'ds', 'Sales': 'y'})
    prophet_test = test_df[['Date', 'Sales']].rename(columns={'Date': 'ds', 'Sales': 'y'})
    
    prophet_model = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False)
    prophet_model.fit(prophet_train)
    
    # Generate dates for prediction
    future = prophet_model.make_future_dataframe(periods=test_months, freq='ME')
    prophet_pred = prophet_model.predict(future)
    
    # Extract the predictions that match our test dates (the last 6 rows)
    prophet_forecast = prophet_pred['yhat'].values[-test_months:]
    
    # =========================================================================
    # STEP 6: SAVE FORECAST RESULTS
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 6: SAVING FORECAST RESULTS")
    print("=" * 60)
    
    results = pd.DataFrame({
        'Date': test_df['Date'],
        'Actual_Sales': test_df['Sales'],
        'ARIMA_Forecast': arima_forecast,
        'XGBoost_Forecast': xgb_forecast,
        'Prophet_Forecast': prophet_forecast
    })
    
    results_path = 'data/forecast_results.csv'
    results.to_csv(results_path, index=False)
    print(f"Saved test set forecasts to: '{results_path}'")
    print(results.to_string(index=False))

if __name__ == "__main__":
    run_forecasting()
