import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def get_start_date(last_date, timeframe):
    if timeframe == "1M":
        return last_date - pd.DateOffset(months=1)
    elif timeframe == "3M":
        return last_date - pd.DateOffset(months=3)
    elif timeframe == "6M":
        return last_date - pd.DateOffset(months=6)
    elif timeframe == "YTD":
        return pd.to_datetime(f"{last_date.year}-01-01")
    elif timeframe == "1Y":
        return last_date - pd.DateOffset(years=1)
    elif timeframe == "3Y":
        return last_date - pd.DateOffset(years=3)
    elif timeframe == "5Y":
        return last_date - pd.DateOffset(years=5)
    return last_date - pd.DateOffset(years=10)


def render_summary_tab(data, ticker_input, data_engine):
    if data and data.get("Price", 0) > 0:
        price = float(data["Price"])
        shares = float(data.get("Shares") or 0.0)
        if shares <= 100_000:
            shares = float(data_engine.get_reliable_shares_outstanding(ticker_input, price=price) or 0.0)

        market_cap = float(data.get("Market_Cap") or 0.0)
        if market_cap <= 0 and shares > 100_000:
            market_cap = price * shares

        ev = float(data.get("Enterprise_Value") or 0.0)
        if ev <= 0 and market_cap > 0:
            ev = market_cap + float(data.get("Net_Debt") or 0.0)

        total_rev = float(data.get("Total_Revenue") or 0.0)
        net_inc = float(data.get("Net_Income") or 0.0)
        equity = float(data.get("Stockholders_Equity") or 0.0)
        if equity <= 0:
            assets = float(data.get("Total_Assets") or 0.0)
            liab = float(data.get("Total_Liabilities") or 0.0)
            if assets > liab > 0:
                equity = assets - liab

        trailing_pe = float(data.get("Trailing_PE") or 0.0)
        if trailing_pe <= 0 and market_cap > 0 and net_inc > 0:
            trailing_pe = market_cap / net_inc

        pb = float(data.get("PB") or 0.0)
        if pb <= 0 and market_cap > 0 and equity > 0:
            pb = market_cap / equity

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Market Cap", f"${market_cap / 1e9:.2f}B" if market_cap > 0 else "N/A")
        c2.metric("Enterprise Value", f"${ev / 1e9:.2f}B" if ev > 0 else "N/A")
        c3.metric("Total Revenue (TTM)", f"${total_rev / 1e9:.2f}B" if total_rev > 0 else "N/A")
        net_margin = (net_inc / total_rev * 100.0) if total_rev > 0 else 0.0
        c4.metric("Net Margin %", f"{net_margin:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Trailing P/E", f"{trailing_pe:.2f}x" if trailing_pe > 0 else "N/A")
        c6.metric("P/B Ratio", f"{pb:.2f}x" if pb > 0 else "N/A")
        c7.metric("Beta", f"{float(data.get('Beta') or 1.0):.2f}")

        target_mean = float(data.get("Target_Mean") or 0.0)
        upside = ((target_mean - price) / price * 100.0) if target_mean > 0 else 0.0
        c8.metric(
            "Wall St Target",
            f"${target_mean:.2f}" if target_mean > 0 else "N/A",
            f"{upside:+.2f}% Upside" if target_mean > 0 else None,
        )

        st.markdown("---")
        high, low, current = float(data.get("52W_High") or 0.0), float(data.get("52W_Low") or 0.0), price
        if high > low:
            progress = min(max((current - low) / (high - low), 0.0), 1.0)
            colA, colB, colC = st.columns([1, 8, 1])
            colA.write(f"**52W Low: ${low:.2f}**")
            colB.progress(progress)
            colC.write(f"**52W High: ${high:.2f}**")

        st.markdown("### 📊 Technical Chart")
        tc1, tc2, tc3, tc4 = st.columns(4)
        t_timeframe = tc1.selectbox(
            "Timeframe",
            ["1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "10Y"],
            index=4,
            key="t_time",
        )
        t_type = tc2.radio("Chart Type", ["Candlestick", "Line"], horizontal=True)
        t_overlays = tc3.multiselect(
            "Price Overlays",
            ["SMA 20", "SMA 50", "SMA 200", "EMA 20", "Bollinger Bands"],
            default=["SMA 50", "SMA 200"],
        )
        t_osc = tc4.radio("Bottom Oscillator", ["Volume Only", "RSI (14)", "MACD (12,26,9)"], horizontal=True)

        # Indicators (SMA 20/50/200, EMA 20, BB, RSI, MACD) are pre-computed on full 10Y history first
        df_tech = data_engine.get_technical_chart_data(ticker_input)

        if df_tech is not None and not df_tech.empty:
            today = pd.Timestamp.today().normalize()
            last_date = min(df_tech.index.max(), today)
            start_date = max(get_start_date(last_date, t_timeframe), df_tech.index.min())

            # Slice AFTER computing full-history indicators so timeframes filter crisply without warm-up gaps
            df_plot = df_tech[(df_tech.index >= start_date) & (df_tech.index <= last_date)].copy()
            if df_plot.empty:
                df_plot = df_tech.tail(20).copy()

            row_heights = [0.72, 0.28] if t_osc == "Volume Only" else [0.58, 0.20, 0.22]
            rows = 2 if t_osc == "Volume Only" else 3
            fig = make_subplots(
                rows=rows,
                cols=1,
                shared_xaxes=True,
                row_heights=row_heights,
                vertical_spacing=0.03,
            )

            if t_type == "Candlestick":
                fig.add_trace(
                    go.Candlestick(
                        x=df_plot.index,
                        open=df_plot["Open"],
                        high=df_plot["High"],
                        low=df_plot["Low"],
                        close=df_plot["Close"],
                        name="Price",
                    ),
                    row=1,
                    col=1,
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=df_plot.index,
                        y=df_plot["Close"],
                        line=dict(color="#00b4d8", width=2),
                        name="Close",
                    ),
                    row=1,
                    col=1,
                )

            overlay_series = [df_plot["Low"], df_plot["High"]]
            if "SMA 20" in t_overlays:
                fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["SMA_20"], line=dict(color="#f9c74f", width=1.2), name="SMA 20"), row=1, col=1)
                overlay_series.append(df_plot["SMA_20"])
            if "SMA 50" in t_overlays:
                fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["SMA_50"], line=dict(color="#f3722c", width=1.5), name="SMA 50"), row=1, col=1)
                overlay_series.append(df_plot["SMA_50"])
            if "SMA 200" in t_overlays:
                fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["SMA_200"], line=dict(color="#f94144", width=1.5), name="SMA 200"), row=1, col=1)
                overlay_series.append(df_plot["SMA_200"])
            if "EMA 20" in t_overlays:
                fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA_20"], line=dict(color="#90be6d", width=1.2, dash="dot"), name="EMA 20"), row=1, col=1)
                overlay_series.append(df_plot["EMA_20"])
            if "Bollinger Bands" in t_overlays:
                fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["BB_Upper"], line=dict(color="rgba(255,255,255,0.25)"), name="BB Upper"), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["BB_Lower"], line=dict(color="rgba(255,255,255,0.25)"), fill="tonexty", fillcolor="rgba(255,255,255,0.05)", name="BB Lower"), row=1, col=1)
                overlay_series.extend([df_plot["BB_Upper"], df_plot["BB_Lower"]])

            vol_colors = ["#2ca02c" if c >= o else "#d62728" for c, o in zip(df_plot["Close"], df_plot["Open"])]
            fig.add_trace(go.Bar(x=df_plot.index, y=df_plot["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)

            if rows == 3:
                if t_osc == "RSI (14)":
                    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["RSI"], line=dict(color="#9d4edd", width=1.5), name="RSI"), row=3, col=1)
                    fig.add_hline(y=70, line_dash="dash", line_color="#d62728", row=3, col=1)
                    fig.add_hline(y=30, line_dash="dash", line_color="#2ca02c", row=3, col=1)
                    fig.update_yaxes(range=[0, 100], row=3, col=1)
                else:
                    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["MACD"], line=dict(color="#4cc9f0", width=1.5), name="MACD"), row=3, col=1)
                    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["Signal"], line=dict(color="#f8961e", width=1.5), name="Signal"), row=3, col=1)
                    macd_col = ["#2ca02c" if val >= 0 else "#d62728" for val in df_plot["MACD_Hist"]]
                    fig.add_trace(go.Bar(x=df_plot.index, y=df_plot["MACD_Hist"], marker_color=macd_col, name="Hist"), row=3, col=1)

            # Dynamic Y-axis range on row 1 with 5% padding around the sliced window
            combined_y = pd.concat(overlay_series, axis=0).dropna()
            if not combined_y.empty:
                y_min = float(combined_y.min())
                y_max = float(combined_y.max())
                pad = max((y_max - y_min) * 0.05, y_max * 0.01)
                fig.update_yaxes(range=[max(0.0, y_min - pad), y_max + pad], fixedrange=False, row=1, col=1)

            x_min, x_max = df_plot.index.min(), df_plot.index.max()
            fig.update_xaxes(
                range=[x_min, x_max],
                rangeslider=dict(visible=False),
                rangebreaks=[dict(bounds=["sat", "mon"])],
            )
            fig.update_layout(
                template="plotly_dark",
                height=620,
                showlegend=False,
                dragmode="zoom",
                hovermode="x unified",
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
    else:
        st.error("No valid data available for this ticker.")
