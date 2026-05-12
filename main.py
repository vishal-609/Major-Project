import pandas as pd
import numpy as np
from sklearn import metrics
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import scipy.stats as stats

def prepare_research_data(df):
    df = df.copy()

    # Target: predict closing price 5 days ahead
    df['Target'] = df['Close'].shift(-5)

    # Lagged features (1–5 days)
    for col in ['Open','High','Low','Close']:
        for k in range(1,6):
            df[f'{col}_lag_{k}'] = df[col].shift(k)  #creating lag features

    # Volume-weighted daily return (paper feature)
    vol_min, vol_max = df['Volume'].min(), df['Volume'].max() # finds min and max volume
    df['Return'] = (df['Close'] - df['Close'].shift(1)) / df['Close'].shift(1) # return formula between 2 consecutive days
    df['Weight'] = (df['Volume'] - vol_min) / (vol_max - vol_min + 1e-9) # weight formula (1e-9 to avoid devision by 0)
    df['Weighted_Return'] = df['Return'] * df['Weight'] # volume-weighted return

    return df.dropna() #remove rows where column value is NaN


# loading data
ticker = input("Enter the stock ticker (e.g., RELIANCE.NS): ")

try:
    df = pd.read_csv(f"./{ticker}_1d_data.csv")
except FileNotFoundError:
    print("Error: Please run scraper.py first.")
    exit()

# ensure order oldest to new
if 'Timestamp' in df.columns:
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df.sort_values('Timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)

# preprocess dataset
df = prepare_research_data(df)

# dataset info
print("\n--- Dataset Info ---")
print("Total samples after preprocessing:", len(df)) # no. of rows

# feature groups for F-test (if we remove a particular feature group how will the performance affect (will it get worse))
# T.c of LR = O(n.k^2). n = no. of samples, k = no. of features 
groups = {
    'Open': ['Open'] + [f'Open_lag_{k}' for k in range(1,6)],
    'High': ['High'] + [f'High_lag_{k}' for k in range(1,6)],
    'Low': ['Low'] + [f'Low_lag_{k}' for k in range(1,6)],
    'Close': ['Close'] + [f'Close_lag_{k}' for k in range(1,6)]
}

all_features = [f for g in groups.values() for f in g]
print("Total features used:", len(all_features))

# OHLC price trends over time
plt.figure(figsize=(12,6))
plt.plot(df['Open'].values, label='Open Price', alpha=0.8)
plt.plot(df['High'].values, label='High Price', alpha=0.8)
plt.plot(df['Low'].values, label='Low Price', alpha=0.8)
plt.plot(df['Close'].values, label='Close Price', alpha=0.8)
plt.title(f"{ticker}: Price Trends Over Time")
plt.xlabel("Time Index")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.show()


# Weighted Daily Growth Rate
plt.figure(figsize=(12,5))
plt.plot(df['Weighted_Return'].values, color='purple', linewidth=1)
plt.title(f"{ticker}: Weighted Daily Growth Rate Over Time")
plt.xlabel("Time Index")
plt.ylabel("Weighted Growth Rate")
plt.grid(True)
plt.show()

# train split test

split = int(len(df)*0.8)  # it calculates: 80% of the total number of rows in dataset. (coz : training data : 80%)
train_df = df.iloc[:split] # iloc (Integer-location based indexing) 0 -> split-1 (training 80%)
test_df  = df.iloc[split:] # split -> end (testing 20%)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))

# model training
model = LinearRegression()
model.fit(train_df[all_features], train_df['Target']) # Calculates Close(t+5) actual L.R (y^​=β0​+β1​X1​+β2​X2​+...+βk​Xk​) learning equation

train_preds = model.predict(train_df[all_features]) # applies learned equation to training data set
test_preds  = model.predict(test_df[all_features]) # applies learned equation to test data set


# metrics(errors)
r2 = metrics.r2_score(test_df['Target'], test_preds)  # back-testing (R² measures: % of variance explained)
mse = metrics.mean_squared_error(test_df['Target'], test_preds) # lower MSE = better accuracy (mse measures : size of prediction error)

print(f"\n--- {ticker} Research Performance ---")
print(f"R-squared: {r2:.4f}")
print(f"MSE: {mse:.4f}")

#Coefficient table
coef_df = pd.DataFrame({
    "Feature": all_features,
    "Coefficient": model.coef_
}).sort_values("Coefficient", key=abs, ascending=False)

print("\n--- Model Coefficients (sorted by impact) ---")
print(coef_df)

# ------------------ GROUPED F-TEST ------------------   (to check if all (Open, High, Low, Close + their lags) are important)

n, k, q = len(train_df), len(all_features), 6
rss_full = np.sum((train_df['Target'] - train_preds)**2) # RSS (Residual Sum of Squares) (calculates overall error)

print("\n--- Feature Group Significance (Grouped F-Test) ---")

for name, cols in groups.items():
    rest_features = [f for f in all_features if f not in cols]

    res_model = LinearRegression()
    res_model.fit(train_df[rest_features], train_df['Target'])
    res_preds = res_model.predict(train_df[rest_features])

    rss_res = np.sum((train_df['Target'] - res_preds)**2) # RSS of the reduced model

    f_stat = ((rss_res - rss_full)/q) / (rss_full/(n-k-1)) # F-test formula : F = ((RSS_restricted-RSS_full)/q) / (RSS_full/(n-k-1))
    p_val  = 1 - stats.f.cdf(f_stat, q, n-k-1) # converts f-test to probability value for comparing

    result = "Significant" if p_val < 0.05 else "Not Significant" # 0.05 is the standard statistical threshold
    print(f"{name} Group: F-value={f_stat:.3f}, p-value={p_val:.4f} ({result})")

# Actual vs Predicted price graph (final)
plt.figure(figsize=(12,6))
plt.plot(test_df['Target'].values, label='Actual Price', alpha=0.7)
plt.plot(test_preds, '--', color='red', label='Predicted Price (5-day ahead)')
plt.title(f"{ticker}: 5-Day Ahead Price Prediction")
plt.legend()
plt.grid(True)
plt.show()