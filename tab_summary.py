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


def visible_y_range(values, pad_ratio=0.02):
    """
    Compute an initial Y-axis range framed strictly on the values visible inside [start_date, end_date].
    Implements [visible_min * 0.98, visible_max * 1.02] in a sign-aware way (so negative values such as
    MACD or % change still get outward padding), and guarantees a non-zero span. Returns None if no data.
    """
    if values is None:
        return None
    if isinstance(values, (list, tuple)):
        parts = [pd.to_numeric(pd.Series(v), errors="coerce") for v in values if v is not None]
        if not parts:
            return None
        s = pd.concat(parts, axis=0)
    else:
        s = pd.to_numeric(pd.Series(values), errors="coerce")
    s = s.replace([float("inf"), float("-inf")], pd.NA).dropna()
    if s.empty:
        return None
    vmin, vmax = float(s.min()), float(s.max())
    span = vmax - vmin
    lo = vmin * (1 - pad_ratio) if vmin > 0 else (vmin * (1 + pad_ratio) if vmin < 0 else -span * pad_ratio)
    hi = vmax * (1 + pad_ratio) if vmax > 0 else (vmax * (1 - pad_ratio) if vmax < 0 else span * pad_ratio)
    if hi - lo <= 1e-12:
        bump = abs(vmax) * 0.01 if vmax != 0 else 1.0
        lo, hi = vmin - bump, vmax + bump
    return [lo, hi]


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

        # Full deep history (10Y viewport + 1Y lookback) with SMA/EMA/BB/RSI/MACD pre-computed on the FULL series.
        # Cached by ticker only -> switching timeframe never re-fetches.
        df_tech = data_engine.get_technical_chart_data(ticker_input)

        if df_tech is not None and not df_tech.empty:
            today = pd.Timestamp.today().normalize()
            last_date = min(df_tech.index.max(), today)
            df_full = df_tech[df_tech.index <= last_date]
            start_date = max(get_start_date(last_date, t_timeframe), df_full.index.min())

            # Visible window is used ONLY to frame the initial viewport (x/y ranges); the full history is plotted
            vis = df_full[(df_full.index >= start_date) & (df_full.index <= last_date)]
            if vis.empty:
                vis = df_full.tail(20)
                start_date = vis.index.min()

            row_heights = [0.72, 0.28] if t_osc == "Volume Only" else [0.58, 0.20, 0.22]
            rows = 2 if t_osc == "Volume Only" else 3
            fig = make_subplots(
                rows=rows,
                cols=1,
                shared_xaxes=True,
                row_heights=row_heights,
                vertical_spacing=0.03,
            )

            x_full = df_full.index
            if t_type == "Candlestick":
                fig.add_trace(
                    go.Candlestick(
                        x=x_full,
                        open=df_full["Open"],
                        high=df_full["High"],
                        low=df_full["Low"],
                        close=df_full["Close"],
                        name="Price",
                    ),
                    row=1,
                    col=1,
                )
                price_vis_cols = [vis["Low"], vis["High"]]
            else:
                fig.add_trace(
                    go.Scatter(
                        x=x_full,
                        y=df_full["Close"],
                        line=dict(color="#00b4d8", width=2),
                        name="Close",
                    ),
                    row=1,
                    col=1,
                )
                price_vis_cols = [vis["Close"]]

            overlay_specs = {
                "SMA 20": [("SMA_20", dict(color="#f9c74f", width=1.2))],
                "SMA 50": [("SMA_50", dict(color="#f3722c", width=1.5))],
                "SMA 200": [("SMA_200", dict(color="#f94144", width=1.5))],
                "EMA 20": [("EMA_20", dict(color="#90be6d", width=1.2, dash="dot"))],
            }
            for ov_name, specs in overlay_specs.items():
                if ov_name in t_overlays:
                    for col_name, line_cfg in specs:
                        fig.add_trace(go.Scatter(x=x_full, y=df_full[col_name], line=line_cfg, name=ov_name), row=1, col=1)
                        price_vis_cols.append(vis[col_name])
            if "Bollinger Bands" in t_overlays:
                fig.add_trace(go.Scatter(x=x_full, y=df_full["BB_Upper"], line=dict(color="rgba(255,255,255,0.25)"), name="BB Upper"), row=1, col=1)
                fig.add_trace(go.Scatter(x=x_full, y=df_full["BB_Lower"], line=dict(color="rgba(255,255,255,0.25)"), fill="tonexty", fillcolor="rgba(255,255,255,0.05)", name="BB Lower"), row=1, col=1)
                price_vis_cols.extend([vis["BB_Upper"], vis["BB_Lower"]])

            vol_colors = ["#2ca02c" if c >= o else "#d62728" for c, o in zip(df_full["Close"], df_full["Open"])]
            fig.add_trace(go.Bar(x=x_full, y=df_full["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)

            if rows == 3:
                if t_osc == "RSI (14)":
                    fig.add_trace(go.Scatter(x=x_full, y=df_full["RSI"], line=dict(color="#9d4edd", width=1.5), name="RSI"), row=3, col=1)
                    fig.add_hline(y=70, line_dash="dash", line_color="#d62728", row=3, col=1)
                    fig.add_hline(y=30, line_dash="dash", line_color="#2ca02c", row=3, col=1)
                    fig.update_yaxes(range=[0, 100], fixedrange=False, row=3, col=1)
                else:
                    fig.add_trace(go.Scatter(x=x_full, y=df_full["MACD"], line=dict(color="#4cc9f0", width=1.5), name="MACD"), row=3, col=1)
                    fig.add_trace(go.Scatter(x=x_full, y=df_full["Signal"], line=dict(color="#f8961e", width=1.5), name="Signal"), row=3, col=1)
                    macd_col = ["#2ca02c" if val >= 0 else "#d62728" for val in df_full["MACD_Hist"]]
                    fig.add_trace(go.Bar(x=x_full, y=df_full["MACD_Hist"], marker_color=macd_col, name="Hist"), row=3, col=1)
                    macd_rng = visible_y_range([vis["MACD"], vis["Signal"], vis["MACD_Hist"]], pad_ratio=0.10)
                    if macd_rng:
                        fig.update_yaxes(range=macd_rng, fixedrange=False, row=3, col=1)

            # Frame the initial Y viewport on the VISIBLE window only (full 10Y is still loaded for panning)
            price_rng = visible_y_range(price_vis_cols, pad_ratio=0.02)
            if price_rng:
                fig.update_yaxes(range=price_rng, fixedrange=False, row=1, col=1)
            vol_max = float(pd.to_numeric(vis["Volume"], errors="coerce").max() or 0.0)
            if vol_max > 0:
                fig.update_yaxes(range=[0, vol_max * 1.05], fixedrange=False, row=2, col=1)

            # Initial X viewport = selected timeframe; drag/pan left reveals older history with no rerun or fetch
            fig.update_xaxes(
                range=[start_date - pd.Timedelta(hours=12), last_date + pd.Timedelta(hours=12)],
                rangeslider=dict(visible=False),
                rangebreaks=[dict(bounds=["sat", "mon"])],
            )
            fig.update_layout(
                template="plotly_dark",
                height=620,
                showlegend=False,
                dragmode="pan",
                hovermode="x unified",
                margin=dict(l=10, r=10, t=10, b=10),
                # Reset viewport when timeframe/ticker/chart config changes; preserve user pan/zoom otherwise
                uirevision=f"tech-{ticker_input}-{t_timeframe}-{t_type}-{t_osc}",
            )
            st.caption("🖱️ Drag to pan into older history · scroll to zoom · double-click to reset the view.")
            st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
    else:
        st.error("No valid data available for this ticker.")
