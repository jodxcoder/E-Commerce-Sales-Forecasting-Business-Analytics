# 📈 E-Commerce Sales Forecasting & Business Analytics Dashboard

An end-to-end Data Science and Business Intelligence project that cleans retail transaction data, extracts deep business insights, forecasts future monthly sales using Machine Learning, and visualizes the results on an interactive Tableau/Power BI Dashboard.

---

## 💼 Business Problem
An e-commerce business with thousands of historical sales records wants to make data-driven decisions. They need answers to key business questions:
1. **Are sales increasing or decreasing overall?**
2. **Which products generate the most revenue, and which ones cause financial losses?**
3. **How do discounts impact product profitability?**
4. **What will sales look like next month or next quarter to help plan inventory?**

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3.11
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn, Tableau/Power BI
* **Statistical Modeling & ML:** statsmodels, pmdarima (Auto-ARIMA), Facebook Prophet, XGBoost Regressor
* **Model Evaluation:** Scikit-learn

---

## 📁 Project Architecture
```text
e-commerce ml project/
├── data/
│   ├── raw_superstore_sales.csv      # Raw downloaded data
│   ├── cleaned_sales.csv             # Deduplicated & cleaned data
│   ├── monthly_features.csv          # Feature engineered monthly dataset
│   └── forecast_results.csv          # Actual vs Predicted sales output
├── src/
│   ├── data_loader.py                # Downloads raw dataset
│   ├── data_cleaning.py              # Preprocessing & deduplication
│   ├── eda.py                        # Exploratory Data Analysis & plots
│   ├── feature_engineering.py        # Lag and rolling features creation
│   ├── forecasting.py                # ADF test + ARIMA + Prophet + XGBoost
│   └── evaluation.py                 # Calculates MAE, RMSE, MAPE metrics
├── plots/                            # Auto-generated analysis charts
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🔄 Project Pipeline

### 1. Data Cleaning (`data_cleaning.py`)
Raw retail transaction logs are messy. We preprocessed the data to prevent inaccurate analysis:
* **Deduplication:** Dropped duplicate records.
* **Encoding Resolution:** Resolved character conflicts using `ISO-8859-1` encoding.
* **Type Conversion:** Converted date strings to proper pandas `datetime` format.
* **Group Imputation:** Filled missing sales/profit records using the **median of their specific Sub-Category** (e.g., missing price of a Chair filled with the median price of Chairs, not standard office paper).
* **Outlier Filtering:** Removed transactions with invalid values (Sales $\le$ 0 or Quantity $\le$ 0).
* **Chronological Sorting:** Sorted the dataset from earliest to latest order dates (mandatory for time-series).

### 2. Exploratory Data Analysis (`eda.py`)
We extracted major business insights, saving the charts into the `plots/` folder:
* **Loss-Maker Detection:** Identified that **Tables** and **Bookcases** generate high sales volume but yield **negative profits** (net losses) due to high shipping overheads and aggressive discounting.
* **Discount vs. Profit Correlation:** Discovered a negative correlation of **-0.22**. Transactions with discounts exceeding **20%** almost always result in a net loss.
* **Pareto Analysis (80/20 Rule):** Confirmed that **2.6% of products** drive **80% of total revenue**, highlighting which items are business-critical to keep in stock.
* **Seasonal Decomposition:** Decomposed sales into **Trend**, **Seasonality** (showing significant spikes in November and December), and **Residuals** (noise) using `statsmodels`.

### 3. Feature Engineering (`feature_engineering.py`)
To train regression-based Machine Learning models on sequential data, we aggregated daily transactions into monthly intervals and generated:
* **Lag Features:** `Sales_Lag_1`, `Sales_Lag_2`, `Sales_Lag_3` (shifting sales downward to give the model context of past months).
* **Rolling Features:** Moving average (`Rolling_Mean_3`, `Rolling_Mean_6`) and standard deviation (`Rolling_Std_3`) of previous sales. We shifted by 1 first to prevent **data leakage**.
* **Calendar / Seasonal Features:** Extracted `Month`, `Quarter`, `Year`, and added a binary `Is_Holiday_Season` flag for Nov-Dec to signal seasonal spikes to XGBoost.

### 4. Forecasting & Modeling (`forecasting.py`)
* **Stationarity Check (ADF Test):** Ran the Augmented Dickey-Fuller test. With a p-value of **0.0002**, the series was proven stationary, allowing forecasting models to work effectively.
* **Chronological Split:** Train/test split was performed sequentially (not randomly). We used the last 6 months (July 2017 to Dec 2017) as the test set.
* **Model Training:** Trained three models:
  * **ARIMA (Statistical Baseline):** Automatically tuned via `auto_arima` to find optimal `(p, d, q)` parameters.
  * **XGBoost (Pure ML):** Learns non-linear relationships using engineered lag and calendar features.
  * **Facebook Prophet (Seasonality Champion):** Learns trend change-points and annual holiday spikes.

---

## 📈 Model Performance & Evaluation
We compared model predictions on the 6-month test set using **Mean Absolute Percentage Error (MAPE)**:

| Model | MAE ($) | RMSE ($) | MAPE (%) |
|---|---|---|---|
| **Facebook Prophet** | **$14,601.58** | **$17,889.68** | **17.63%** |
| **ARIMA** | $16,028.61 | $19,093.40 | 18.98% |
| **XGBoost** | $18,521.48 | $22,292.82 | 22.94% |

### Key Takeaway:
* **Prophet** outperformed the other models (MAPE of **17.63%**) because it excels at capturing annual holiday seasonality.
* **XGBoost** struggled because monthly aggregation reduced our sample size to **36 training months**. Tabular machine learning algorithms require larger datasets to outperform statistical baselines.

---

## 📊 Business Intelligence Dashboard (Tableau / Power BI)
To present these insights visually to stakeholders, we designed an interactive BI dashboard with:
1. **Executive Overview:** Sales, Profit, and Margin KPIs with YoY change maps.
2. **Product Analysis:** Category treemaps and a loss-making horizontal bar chart.
3. **Discount Strategy:** A scatter plot mapping discount rates vs profit to highlight margin leaks.
4. **Forecast Viewer:** Historic sales plotted alongside ARIMA, Prophet, and XGBoost forecasts.

---

## 🚀 How to Run the Project

1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd <repo-folder>
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the data pipeline step-by-step:**
   ```bash
   # Step 1: Download raw data
   python src/data_loader.py
   
   # Step 2: Clean the dataset
   python src/data_cleaning.py
   
   # Step 3: Run EDA and generate plots
   python src/eda.py
   
   # Step 4: Run Feature Engineering
   python src/feature_engineering.py
   
   # Step 5: Train models and forecast sales
   python src/forecasting.py
   
   # Step 6: Evaluate models and generate comparison charts
   python src/evaluation.py
   ```
