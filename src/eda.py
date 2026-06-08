import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

def run_eda():
    clean_path = 'data/cleaned_sales.csv'
    
    # Check if cleaned data exists
    if not os.path.exists(clean_path):
        print(f"Error: {clean_path} not found! Run src/data_cleaning.py first.")
        return
        
    df = pd.read_csv(clean_path)
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    
    # Create a folder to save our analysis plots
    os.makedirs('plots', exist_ok=True)
    
    # =========================================================================
    # STEP 1: BUSINESS METRICS OVERVIEW
    # =========================================================================
    print("=" * 60)
    print("STEP 1: BUSINESS METRICS OVERVIEW")
    print("=" * 60)
    total_sales = df['Sales'].sum()
    total_profit = df['Profit'].sum()
    total_orders = df['Order ID'].nunique()
    overall_margin = (total_profit / total_sales) * 100
    avg_order_value = total_sales / total_orders
    
    print(f"Total Revenue:        ${total_sales:,.2f}")
    print(f"Total Profit:         ${total_profit:,.2f}")
    print(f"Overall Profit Margin: {overall_margin:.2f}%")
    print(f"Total Unique Orders:   {total_orders}")
    print(f"Avg Order Value:       ${avg_order_value:,.2f}")
    
    # =========================================================================
    # STEP 2: MONTHLY SALES & PROFIT TRENDS
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: GENERATING MONTHLY TREND PLOTS")
    print("=" * 60)
    # Resample sales and profits by Month End ('ME')
    monthly_df = df.set_index('Order Date')[['Sales', 'Profit']].resample('ME').sum().reset_index()
    
    plt.figure(figsize=(12, 5))
    plt.plot(monthly_df['Order Date'], monthly_df['Sales'], label='Sales (Revenue)', color='#1f77b4', marker='o', linewidth=2)
    plt.plot(monthly_df['Order Date'], monthly_df['Profit'], label='Profit', color='#2ca02c', marker='s', linewidth=2)
    plt.title('Monthly Sales & Profit Trends', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Amount ($)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('plots/monthly_sales_profit_trends.png', dpi=150)
    plt.close()
    
    print("Monthly trend plot saved to 'plots/monthly_sales_profit_trends.png'")
    
    # =========================================================================
    # STEP 3: REGIONAL PERFORMANCE
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: REGIONAL PERFORMANCE")
    print("=" * 60)
    # Aggregate sales and profit by Region
    regional_perf = df.groupby('Region')[['Sales', 'Profit']].sum().reset_index()
    regional_perf['Profit Margin (%)'] = (regional_perf['Profit'] / regional_perf['Sales']) * 100
    print(regional_perf.to_string(index=False))
    
    # Melt dataframe to long-format for grouped bar chart visualization
    regional_melt = pd.melt(regional_perf, id_vars=['Region'], value_vars=['Sales', 'Profit'], 
                            var_name='Metric', value_name='Amount')
    
    plt.figure(figsize=(10, 5))
    sns.barplot(data=regional_melt, x='Region', y='Amount', hue='Metric', palette=['#1f77b4', '#2ca02c'])
    plt.title('Sales & Profit by Region', fontsize=14, fontweight='bold')
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Amount ($)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('plots/regional_performance.png', dpi=150)
    plt.close()
    
    print("Regional performance plot saved to 'plots/regional_performance.png'")
    
    # =========================================================================
    # STEP 4: CATEGORY & SUB-CATEGORY BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: CATEGORY & SUB-CATEGORY BREAKDOWN")
    print("=" * 60)
    category_perf = df.groupby('Category')[['Sales', 'Profit']].sum().sort_values(by='Sales', ascending=False).reset_index()
    category_perf['Profit Margin (%)'] = (category_perf['Profit'] / category_perf['Sales']) * 100
    print("\nCategory Performance:")
    print(category_perf.to_string(index=False))
    
    # Sub-category level — identify loss-makers
    subcat_perf = df.groupby('Sub-Category')[['Sales', 'Profit']].sum().sort_values(by='Profit').reset_index()
    
    # Horizontal bar chart — highlights loss-making sub-categories in red
    colors = ['#d32f2f' if p < 0 else '#2ca02c' for p in subcat_perf['Profit']]
    plt.figure(figsize=(10, 7))
    plt.barh(subcat_perf['Sub-Category'], subcat_perf['Profit'], color=colors)
    plt.title('Profit by Sub-Category (Red = Loss-Making)', fontsize=14, fontweight='bold')
    plt.xlabel('Profit ($)', fontsize=12)
    plt.axvline(x=0, color='black', linewidth=0.8)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('plots/subcategory_profit.png', dpi=150)
    plt.close()
    
    print("\nLoss-making sub-categories:")
    loss_makers = subcat_perf[subcat_perf['Profit'] < 0]
    if len(loss_makers) > 0:
        print(loss_makers.to_string(index=False))
    else:
        print("  None found.")
    print("Sub-category profit chart saved to 'plots/subcategory_profit.png'")
    
    # =========================================================================
    # STEP 5: DISCOUNT vs PROFIT ANALYSIS
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 5: DISCOUNT vs PROFIT ANALYSIS")
    print("=" * 60)
    
    # Correlation between discount and profit
    corr = df['Discount'].corr(df['Profit'])
    print(f"Correlation between Discount and Profit: {corr:.4f}")
    
    # Average profit at different discount levels
    df['Discount Bucket'] = pd.cut(df['Discount'], bins=[0, 0.0, 0.1, 0.2, 0.3, 0.5, 1.0],
                                    labels=['0%', '1-10%', '11-20%', '21-30%', '31-50%', '50%+'],
                                    include_lowest=True)
    discount_impact = df.groupby('Discount Bucket', observed=False).agg(
        Avg_Profit=('Profit', 'mean'),
        Avg_Sales=('Sales', 'mean'),
        Order_Count=('Sales', 'count')
    ).reset_index()
    print("\nProfit by Discount Level:")
    print(discount_impact.to_string(index=False))
    
    # Scatter plot
    plt.figure(figsize=(10, 5))
    plt.scatter(df['Discount'], df['Profit'], alpha=0.3, s=15, color='#1f77b4')
    plt.title(f'Discount vs Profit (Correlation: {corr:.3f})', fontsize=14, fontweight='bold')
    plt.xlabel('Discount', fontsize=12)
    plt.ylabel('Profit ($)', fontsize=12)
    plt.axhline(y=0, color='red', linewidth=1, linestyle='--')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('plots/discount_vs_profit.png', dpi=150)
    plt.close()
    
    print("Discount vs Profit scatter plot saved to 'plots/discount_vs_profit.png'")
    
    # Clean up temporary column
    df.drop(columns=['Discount Bucket'], inplace=True)
    
    # =========================================================================
    # STEP 6: PARETO ANALYSIS (80/20 Rule)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 6: PARETO ANALYSIS (80/20 Rule)")
    print("=" * 60)
    
    product_sales = df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False).reset_index()
    product_sales['Cumulative Sales'] = product_sales['Sales'].cumsum()
    product_sales['Cumulative %'] = (product_sales['Cumulative Sales'] / product_sales['Sales'].sum()) * 100
    
    # Find how many products drive 80% of revenue
    products_for_80 = (product_sales['Cumulative %'] <= 80).sum()
    total_products = len(product_sales)
    pct_products = (products_for_80 / total_products) * 100
    
    print(f"Total unique products: {total_products}")
    print(f"Products driving 80% of revenue: {products_for_80} ({pct_products:.1f}%)")
    
    # Pareto chart (top 30 products)
    top_n = 30
    top_products = product_sales.head(top_n)
    
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax1.bar(range(top_n), top_products['Sales'], color='#1f77b4', alpha=0.8)
    ax1.set_xlabel('Product Rank', fontsize=12)
    ax1.set_ylabel('Sales ($)', fontsize=12, color='#1f77b4')
    ax1.set_xticks(range(0, top_n, 5))
    
    ax2 = ax1.twinx()
    ax2.plot(range(top_n), top_products['Cumulative %'], color='#d32f2f', marker='o', linewidth=2, markersize=4)
    ax2.set_ylabel('Cumulative Revenue %', fontsize=12, color='#d32f2f')
    ax2.axhline(y=80, color='#d32f2f', linewidth=1, linestyle='--', alpha=0.6)
    
    plt.title(f'Pareto Analysis — Top {top_n} Products', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/pareto_analysis.png', dpi=150)
    plt.close()
    
    print(f"Pareto chart saved to 'plots/pareto_analysis.png'")
    
    # =========================================================================
    # STEP 7: SEASONAL DECOMPOSITION
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 7: SEASONAL DECOMPOSITION")
    print("=" * 60)
    
    # Use the monthly sales series for decomposition
    monthly_series = df.set_index('Order Date')['Sales'].resample('ME').sum()
    
    if len(monthly_series) >= 24:
        decomposition = seasonal_decompose(monthly_series, model='additive', period=12)
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        
        decomposition.observed.plot(ax=axes[0], color='#1f77b4', linewidth=1.5)
        axes[0].set_ylabel('Observed', fontsize=10)
        axes[0].set_title('Seasonal Decomposition of Monthly Sales', fontsize=14, fontweight='bold')
        
        decomposition.trend.plot(ax=axes[1], color='#ff7f0e', linewidth=1.5)
        axes[1].set_ylabel('Trend', fontsize=10)
        
        decomposition.seasonal.plot(ax=axes[2], color='#2ca02c', linewidth=1.5)
        axes[2].set_ylabel('Seasonal', fontsize=10)
        
        decomposition.resid.plot(ax=axes[3], color='#d62728', linewidth=1.5)
        axes[3].set_ylabel('Residual', fontsize=10)
        
        for ax in axes:
            ax.grid(True, linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig('plots/seasonal_decomposition.png', dpi=150)
        plt.close()
        
        print("Seasonal decomposition plot saved to 'plots/seasonal_decomposition.png'")
    else:
        print(f"Not enough data for seasonal decomposition (need 24+ months, have {len(monthly_series)}).")
    
    print("\n" + "=" * 60)
    print("EDA COMPLETE — All plots saved to 'plots/' directory")
    print("=" * 60)

if __name__ == "__main__":
    run_eda()
