import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import datetime
import os
from dotenv import load_dotenv
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import scipy.stats as stats
import plotly.express as px
import plotly.graph_objects as go

# LINKING THE AI FILE
from llm_analyzer import generate_llm_summary

# --- LOAD ENVIRONMENT VARIABLES ---
load_dotenv() 
api_key = os.getenv("GROQ_API_KEY")

# --- CONFIGURATION ---
st.set_page_config(page_title="Stock Predictor Pro", layout="wide", page_icon="📈")
st.title("📈 Stock Price Research & Prediction")
st.markdown("Analyze historical trends, engineer volume-weighted features, and forecast upcoming prices.")

# --- SIDEBAR INPUTS ---
st.sidebar.header("⚙️ Model Settings")
ticker = st.sidebar.text_input("Enter Stock Ticker (Yahoo Finance)", value="RELIANCE.NS")
period_days = st.sidebar.slider("Research Window (Days)", 365, 3650, 1825)
predict_days = 5

st.sidebar.divider()
st.sidebar.header("🤖 AI Analyst Settings")
st.sidebar.write("AI Assistant is ready.")

# --- FUNCTION: SCRAPE DATA ---
@st.cache_data(ttl=3600)
def fetch_stock_data(stock_ticker, days):
    end_time = int(time.time())
    start_time = int((datetime.datetime.now() - datetime.timedelta(days=days)).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{stock_ticker}"
    params = {"period1": str(start_time), "period2": str(end_time), "interval": "1d", "events": "history"}
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    response = requests.get(url, headers=headers, params=params)
    if response.status_code == 200:
        data = response.json()
        result = data['chart']['result'][0]
        raw_dates = pd.to_datetime(result['timestamp'], unit='s').tz_localize('utc').tz_convert('Asia/Kolkata').tz_localize(None)
        
        df = pd.DataFrame({
            'Date': raw_dates,
            'Open': result['indicators']['quote'][0]['open'],
            'High': result['indicators']['quote'][0]['high'],
            'Low': result['indicators']['quote'][0]['low'],
            'Close': result['indicators']['quote'][0]['close'],
            'Volume': result['indicators']['quote'][0]['volume']
        })
        return df.dropna().sort_values('Date').reset_index(drop=True)
    return None

# --- FUNCTION: PREPROCESS & TRAIN ---
def run_analysis(df):
    df = df.copy()
    groups = {
        'Open': ['Open'] + [f'Open_lag_{k}' for k in range(1, 6)],
        'High': ['High'] + [f'High_lag_{k}' for k in range(1, 6)],
        'Low': ['Low'] + [f'Low_lag_{k}' for k in range(1, 6)],
        'Close': ['Close'] + [f'Close_lag_{k}' for k in range(1, 6)]
    }
    
    for col in ['Open','High','Low','Close']:
        for k in range(1,6):
            df[f'{col}_lag_{k}'] = df[col].shift(k)
            
    vol_min, vol_max = df['Volume'].min(), df['Volume'].max()
    df['Weighted_Return'] = ((df['Close'] - df['Close'].shift(1)) / df['Close'].shift(1)) * ((df['Volume'] - vol_min) / (vol_max - vol_min + 1e-9))
    
    df['Target'] = df['Close'].shift(-predict_days)
    all_features = [f for g in groups.values() for f in g]
    
    clean_df = df.dropna(subset=all_features + ['Target', 'Weighted_Return']).copy()
    future_df = df[df['Target'].isna()].dropna(subset=all_features).copy() 
    
    split = int(len(clean_df) * 0.8)
    train_df, test_df = clean_df.iloc[:split].copy(), clean_df.iloc[split:].copy()
    
    model = LinearRegression()
    model.fit(train_df[all_features], train_df['Target'])
    
    test_preds = model.predict(test_df[all_features])
    train_preds = model.predict(train_df[all_features])
    test_df['Predicted_Target'] = test_preds
    
    if not future_df.empty:
        future_df['Forecast'] = model.predict(future_df[all_features])
    
    return df, train_df, test_df, test_preds, train_preds, future_df, model, all_features, groups

# --- MAIN APP LOGIC ---
if st.sidebar.button("Run Analysis", type="primary"):
    with st.spinner(f"Fetching market data for {ticker}..."):
        df_raw = fetch_stock_data(ticker, period_days)
        
    if df_raw is not None:
        df, train_df, test_df, test_preds, train_preds, future_df, model, all_features, groups = run_analysis(df_raw)
        
        st.subheader("📊 Quick Overview")
        col1, col2, col3, col4 = st.columns(4)
        r2 = metrics.r2_score(test_df['Target'], test_preds)
        mse = metrics.mean_squared_error(test_df['Target'], test_preds)
        mae = metrics.mean_absolute_error(test_df['Target'], test_preds)
        
        col1.metric("R-Squared Score", f"{r2:.4f}")
        col2.metric("Mean Squared Error", f"{mse:.2f}")
        col3.metric("Mean Absolute Error", f"{mae:.2f}")
        col4.metric("Total Rows Analyzed", len(train_df) + len(test_df))

        st.divider()

        st.subheader("🚀 Upcoming 5-Day Forecast")
        if not future_df.empty:
            forecast_display = future_df[['Date', 'Close', 'Forecast']].tail(5).copy()
            forecast_display.rename(columns={'Close': 'Current Close', 'Forecast': 'Predicted Price in 5 Days'}, inplace=True)
            forecast_display['Date'] = forecast_display['Date'].dt.strftime('%Y-%m-%d')
            st.dataframe(forecast_display, use_container_width=True, hide_index=True)
        else:
            st.warning("Not enough recent data to generate a future forecast.")

        st.divider()

        st.subheader("🔍 Deep Dive Analysis")
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🤖 AI Analyst Report", 
            "📈 Candlestick Chart", 
            "🌊 Weighted Growth", 
            "🔮 Backtesting Plot",
            "⚖️ Feature Impact", 
            "🧪 F-Test Significance"
        ])
        
        with tab1:
            if api_key:
                with st.spinner("Llama is analyzing your model's results..."):
                    coef_df = pd.DataFrame({"Feature": all_features, "Impact": model.coef_}).sort_values("Impact", ascending=False, key=abs)
                    top_3_features = coef_df['Feature'].head(3).tolist()
                    
                    current_price = df['Close'].iloc[-1]
                    forecast_list = [f"{p:.2f}" for p in future_df['Forecast'].tail(5).tolist()] if not future_df.empty else "N/A"
                    
                    # New contextual variables extracted for the LLM
                    hist_high = df['High'].max()
                    hist_low = df['Low'].min()
                    days_analyzed = len(df)
                    
                    llm_report = generate_llm_summary(
                        api_key, ticker, r2, mse, mae, current_price, forecast_list, 
                        top_3_features, hist_high, hist_low, days_analyzed
                    )
                    st.markdown(llm_report)
            else:
                st.error("⚠️ Cannot generate AI report because the .env file is missing or the GROQ_API_KEY is not set.")

        with tab2:
            fig_candle = go.Figure(data=[go.Candlestick(x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'])])
            fig_candle.update_layout(xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_candle, use_container_width=True)

        with tab3:
            fig_growth = px.line(df, x='Date', y='Weighted_Return', color_discrete_sequence=['purple'])
            fig_growth.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_growth, use_container_width=True)
            
        with tab4:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=test_df['Date'], y=test_df['Target'], mode='lines', name='Actual Price', line=dict(color='#1f77b4')))
            fig.add_trace(go.Scatter(x=test_df['Date'], y=test_df['Predicted_Target'], mode='lines', name='Predicted Price', line=dict(color='#ff7f0e', dash='dash')))
            fig.update_layout(hovermode="x unified", xaxis_title="Date", yaxis_title="Price", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)
            
        with tab5:
            coef_df = pd.DataFrame({"Feature": all_features, "Impact": model.coef_}).sort_values("Impact", ascending=False, key=abs)
            st.dataframe(coef_df, use_container_width=True, column_config={"Impact": st.column_config.ProgressColumn("Coefficient Weight", min_value=float(coef_df['Impact'].min()), max_value=float(coef_df['Impact'].max()))})

        with tab6:
            n, k, q = len(train_df), len(all_features), 6
            rss_full = np.sum((train_df['Target'] - train_preds)**2)
            
            for name, cols in groups.items():
                rest_features = [f for f in all_features if f not in cols]
                res_model = LinearRegression().fit(train_df[rest_features], train_df['Target'])
                rss_res = np.sum((train_df['Target'] - res_model.predict(train_df[rest_features]))**2)
                f_stat = ((rss_res - rss_full)/q) / (rss_full/(n-k-1))
                p_val = 1 - stats.f.cdf(f_stat, q, n-k-1)
                if p_val < 0.05:
                    st.success(f"**{name} Group**: p-value = {p_val:.4f} (Significant ✅)")
                else:
                    st.error(f"**{name} Group**: p-value = {p_val:.4f} (Not Significant ❌)")
                    
    else:
        st.error("Failed to fetch data.")
else:
    st.info("👈 Enter your settings in the sidebar and click 'Run Analysis'.")