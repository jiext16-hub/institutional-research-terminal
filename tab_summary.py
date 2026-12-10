import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def get_start_date(last_date, timeframe):
    if timeframe == "1M": return last_date - pd.DateOffset(months=1)
    elif timeframe == "6M": return last_date - pd.DateOffset(months=6)
    elif timeframe == "YTD": return pd.to_datetime(f"{last_date.year}-01-01")
    elif timeframe == "1Y": return last_date - pd.DateOffset(years=1)
    elif timeframe == "3Y": return last_date - pd.DateOffset(years=3)
    elif timeframe == "5Y": return last_date - pd.DateOffset(years=5)
    return last_date - pd.DateOffset(years=10)

def render_summary_tab(data, ticker_input, data_engine):
    if data and data.get("Price", 0) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Market Cap", f"${data['Market_Cap']/1e9:.2f}B")
        c2.metric("Enterprise Value", f"${data.get('Enterprise_Value', 0)/1e9:.2f}B")
        c3.metric("Total Revenue (TTM)", f"${data['Total_Revenue']/1e9:.2f}B")
        net_margin = (data['Net_Income'] / data['Total_Revenue'] * 100) if data['Total_Revenue'] > 0 else 0
        c4.metric("Net Margin %", f"{net_margin:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Trailing P/E", f"{data.get('Trailing_PE', 0):.2f}x" if data.get('Trailing_PE') else "N/A")
        c6.metric("P/B Ratio", f"{data.get('PB', 0):.2f}x" if data.get('PB') else "N/A")
        c7.metric("Beta", f"{data['Beta']:.2f}")
        
        target_mean = data.get('Target_Mean', 0)
        upside = ((target_mean - data['Price']) / data['Price'] * 100) if target_mean > 0 else 0
        c8.metric("Wall St Target", f"${target_mean:.2f}" if target_mean > 0 else "N/A", f"{upside:+.2f}% Upside" if target_mean > 0 else None)
        
        st.markdown("---")
        high, low, current = data.get("52W_High", 0), data.get("52W_Low", 0), data["Price"]
        if high > low:
            progress = min(max((current - low) / (high - low), 0.0), 1.0)
            colA, colB, colC = st.columns([1, 8, 1])
            colA.write(f"**52W Low: ${low:.2f}**")
            colB.progress(progress)
            colC.write(f"**52W High: ${high:.2f}**")
        
        st.markdown("### 📊 Technical Chart")
        tc1, tc2, tc3, tc4 = st.columns(4)
        t_timeframe = tc1.selectbox("Timeframe", ["1M", "6M", "YTD", "1Y", "3Y", "5Y", "10Y"], index=3, key="t_time")
        t_type = tc2.radio("Chart Type", ["Candlestick", "Line"], horizontal=True)
        t_overlays = tc3.multiselect("Price Overlays", ["SMA 20", "SMA 50", "SMA 200", "EMA 20", "Bollinger Bands"], default=["SMA 50", "SMA 200"])
        t_osc = tc4.radio("Bottom Oscillator", ["Volume Only", "RSI (14)", "MACD (12,26,9)"], horizontal=True)
        
        df_tech = data_engine.get_technical_chart_data(ticker_input)
        
        if df_tech is not None:
            # Safe clamping
            today = pd.Timestamp.today().normalize()
            last_date = min(df_tech.index.max(), today)
            start_date = max(get_start_date(last_date, t_timeframe), df_tech.index.min())

            row_heights = [0.7, 0.3] if t_osc == "Volume Only" else [0.6, 0.2, 0.2]
            rows = 2 if t_osc == "Volume Only" else 3
            fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=row_heights, vertical_spacing=0.03)
            
            if t_type == "Candlestick":
                fig.add_trace(go.Candlestick(x=df_tech.index, open=df_tech['Open'], high=df_tech['High'], low=df_tech['Low'], close=df_tech['Close'], name='Price'), row=1, col=1)
            else:
                fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['Close'], line=dict(color='#00b4d8', width=2), name='Close'), row=1, col=1)
                
            if "SMA 20" in t_overlays: fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['SMA_20'], line=dict(color='#f9c74f', width=1.2), name='SMA 20'), row=1, col=1)
            if "SMA 50" in t_overlays: fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['SMA_50'], line=dict(color='#f3722c', width=1.5), name='SMA 50'), row=1, col=1)
            if "SMA 200" in t_overlays: fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['SMA_200'], line=dict(color='#f94144', width=1.5), name='SMA 200'), row=1, col=1)
            if "EMA 20" in t_overlays: fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['EMA_20'], line=dict(color='#90be6d', width=1.2, dash='dot'), name='EMA 20'), row=1, col=1)
            if "Bollinger Bands" in t_overlays:
                fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['BB_Upper'], line=dict(color='rgba(255,255,255,0.2)'), name='BB Upper'), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['BB_Lower'], line=dict(color='rgba(255,255,255,0.2)'), fill='tonexty', fillcolor='rgba(255,255,255,0.05)', name='BB Lower'), row=1, col=1)

            vol_colors = ['#2ca02c' if c >= o else '#d62728' for c, o in zip(df_tech['Close'], df_tech['Open'])]
            fig.add_trace(go.Bar(x=df_tech.index, y=df_tech['Volume'], marker_color=vol_colors, name='Volume'), row=2, col=1)
            
            if rows == 3:
                if t_osc == "RSI (14)":
                    fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['RSI'], line=dict(color='#9d4edd', width=1.5), name='RSI'), row=3, col=1)
                    fig.add_hline(y=70, line_dash="dash", line_color="#d62728", row=3, col=1)
                    fig.add_hline(y=30, line_dash="dash", line_color="#2ca02c", row=3, col=1)
                    fig.update_yaxes(range=[0, 100], row=3, col=1)
                else:
                    fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['MACD'], line=dict(color='#4cc9f0', width=1.5), name='MACD'), row=3, col=1)
                    fig.add_trace(go.Scatter(x=df_tech.index, y=df_tech['Signal'], line=dict(color='#f8961e', width=1.5), name='Signal'), row=3, col=1)
                    macd_col = ['#2ca02c' if val >= 0 else '#d62728' for val in df_tech['MACD_Hist']]
                    fig.add_trace(go.Bar(x=df_tech.index, y=df_tech['MACD_Hist'], marker_color=macd_col, name='Hist'), row=3, col=1)

            fig.update_layout(
                template="plotly_dark", height=600, showlegend=False, dragmode="pan", hovermode='x unified',
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(
                    range=[start_date, last_date], 
                    rangeslider=dict(visible=True, thickness=0.08),
                    rangebreaks=[dict(bounds=["sat", "mon"])]
                )
            )
            st.plotly_chart(fig, use_container_width=True, config={'scrollZoom': True})
    else:
        st.error("No valid data available for this ticker.")
