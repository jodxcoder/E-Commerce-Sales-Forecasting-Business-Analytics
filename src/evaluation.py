import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_models():
    results_path = 'data/forecast_results.csv'
    if not os.path.exists(results_path):
        print(f"Error: {results_path} not found! Run src/forecasting.py first.")
        return
        
    df = pd.read_csv(results_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    actual = df['Actual_Sales']
    models = {
        'ARIMA': df['ARIMA_Forecast'],
        'XGBoost': df['XGBoost_Forecast'],
        'Prophet': df['Prophet_Forecast']
    }
    
    # =========================================================================
    # STEP 1: CALCULATING EVALUATION METRICS
    # =========================================================================
    print("=" * 60)
    print("STEP 1: MODEL EVALUATION METRICS")
    print("=" * 60)
    
    comparison_data = []
    
    for name, forecast in models.items():
        # 1. Mean Absolute Error
        mae = mean_absolute_error(actual, forecast)
        
        # 2. Root Mean Squared Error
        rmse = np.sqrt(mean_squared_error(actual, forecast))
        
        # 3. Mean Absolute Percentage Error (MAPE)
        mape = np.mean(np.abs((actual - forecast) / actual)) * 100
        
        comparison_data.append({
            'Model': name,
            'MAE ($)': mae,
            'RMSE ($)': rmse,
            'MAPE (%)': mape
        })
        
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    # Identify the best model based on the lowest MAPE
    best_model = comparison_df.loc[comparison_df['MAPE (%)'].idxmin()]['Model']
    print(f"\nBest Model selected (lowest MAPE): {best_model}")
    
    # =========================================================================
    # STEP 2: PLOTTING ACTUAL VS FORECAST COMPARISON
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: GENERATING ACTUAL VS FORECAST PLOT")
    print("=" * 60)
    
    os.makedirs('plots', exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    
    # Plot Actual Sales as a thick black line
    plt.plot(df['Date'], actual, label='Actual Sales', color='black', linewidth=2.5, marker='o')
    
    # Plot forecast lines
    plt.plot(df['Date'], df['ARIMA_Forecast'], label='ARIMA Forecast', linestyle='--', alpha=0.8, marker='x')
    plt.plot(df['Date'], df['XGBoost_Forecast'], label='XGBoost Forecast', linestyle='--', alpha=0.8, marker='s')
    plt.plot(df['Date'], df['Prophet_Forecast'], label='Prophet Forecast', linestyle='--', alpha=0.8, marker='d')
    
    plt.title('Sales Forecast Model Comparison (Actual vs Predicted)', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    
    plot_path = 'plots/actual_vs_predicted_comparison.png'
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    print(f"Comparison plot saved successfully to: '{plot_path}'")

if __name__ == "__main__":
    evaluate_models()
