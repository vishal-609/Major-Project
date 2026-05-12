import requests
import pandas as pd
import time
import datetime

stock_ticker = 'RELIANCE.NS'
interval = '1d'              
# FIX: Increased from 30 to 1825 days to match the 5-year research window
period_days = 1825             

end_time = int(time.time())
start_time = int((datetime.datetime.now() - datetime.timedelta(days=period_days)).timestamp())

url = f"https://query1.finance.yahoo.com/v8/finance/chart/{stock_ticker}"

params = {
    "period1": str(start_time),
    "period2": str(end_time),
    "interval": interval,
    "events": "history"
}

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

print(f"Fetching 5 years of data for {stock_ticker}...")
response = requests.get(url, headers=headers, params=params)

if response.status_code == 200:
    print("Data fetched successfully!")
    data = response.json()

    result = data['chart']['result'][0]
    timestamps = result['timestamp']
    ohlc = result['indicators']['quote'][0]

    df = pd.DataFrame({
        'Timestamp': pd.to_datetime(timestamps, unit='s').tz_localize('utc').tz_convert('Asia/Kolkata'),
        'Open': ohlc['open'],
        'High': ohlc['high'],
        'Low': ohlc['low'],
        'Close': ohlc['close'],
        'Volume': ohlc['volume']
    })
    
    # Cleaning any incomplete rows
    df.dropna(inplace=True)

    df.sort_values('Timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)

    file_name = f'{stock_ticker}_{interval}_data.csv'
    df.to_csv(file_name, index=False)
    
    print(f"Data saved to {file_name}")
    print(f"Total rows collected: {len(df)}")
    print(df.head())

else:
    print(f"Failed to fetch data. Status Code: {response.status_code}")