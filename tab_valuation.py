import streamlit as st
import numpy as np
import plotly.graph_objects as go
import data_engine


def render_valuation_tab(data):
    if data and data.get("Price", 0) > 0:
        st.markdown("### 🧮 Terminal Valuation Models")

        ticker = data.get("Ticker", "")
        price = float(data["Price"])
        fcf = float(data.get("FCF") or 0.0)
        net_income = float(data.get("Net_Income") or 0.0)
        div = float(data.get("Dividend_Rate") or 0.0)
        payout = float(data.get("Payout_Ratio") or 0.0)
        net_debt = float(data.get("Net_Debt") or 0.0)

        # Ensure reliable raw share count (> 100,000) so we NEVER divide Total Equity by 1
        shares = float(data.get("Shares") or 0.0)
        if shares <= 100_000 and ticker:
            shares = float(data_engine.get_reliable_shares_outstanding(ticker, price=price) or 0.0)
        has_valid_shares = shares > 100_000

        market_cap = float(data.get("Market_Cap") or 0.0)
        if market_cap <= 0 and has_valid_shares:
            market_cap = price * shares

        stockholders_equity = float(data.get("Stockholders_Equity") or 0.0)
        if stockholders_equity <= 0:
            assets = float(data.get("Total_Assets") or 0.0)
            liab = float(data.get("Total_Liabilities") or 0.0)
            if assets > liab > 0:
                stockholders_equity = assets - liab

        fwd_eps = float(data.get("Forward_EPS") or 0.0)
        if fwd_eps <= 0 and net_income > 0 and has_valid_shares:
            fwd_eps = net_income / shares

        bvps = float(data.get("Book_Value_Per_Share") or 0.0)
        if bvps <= 0 and stockholders_equity > 0 and has_valid_shares:
            bvps = stockholders_equity / shares

        trailing_pe = float(data.get("Trailing_PE") or 0.0)
        if trailing_pe <= 0 and market_cap > 0 and net_income > 0:
            trailing_pe = market_cap / net_income

        pb = float(data.get("PB") or 0.0)
        if pb <= 0 and market_cap > 0 and stockholders_equity > 0:
            pb = market_cap / stockholders_equity

        if not has_valid_shares:
            st.warning(
                "Shares outstanding could not be retrieved from yfinance or SEC EDGAR for this ticker. "
                "Per-share valuation models are paused to prevent distorted outputs."
            )

        default_pe = round(trailing_pe, 2) if (0 < trailing_pe < 100) else 18.0
        default_pb = round(pb, 2) if (0 < pb < 100) else 1.5

        with st.expander("⚙️ Valuation Assumptions & Bridge Adjustments", expanded=True):
            col_a, col_b, col_c, col_d = st.columns(4)
            wacc = col_a.number_input("Discount Rate (%)", value=9.5, step=0.5, help="WACC for Unlevered FCF. Ke for Net Income.") / 100
            term_g = col_b.number_input("Terminal Growth (%)", value=2.5, step=0.1) / 100
            term_g = min(term_g, wacc - 0.005)

            stage1_g = col_c.number_input("Stage 1 Growth (1-5 Yr) (%)", value=12.0, step=1.0) / 100
            base_cf_choice = col_d.selectbox("Discount Metric Bridge", ["Unlevered FCF (EV Bridge)", "Net Income (Equity Bridge)"], index=0 if fcf > 0 else 1)

            st.markdown("<hr style='margin:0.5rem 0'>", unsafe_allow_html=True)
            col_e, col_f, _, _ = st.columns(4)
            tgt_pe = col_e.number_input("Target P/E Benchmark", value=float(default_pe), key=f"val_tgt_pe_{ticker}")
            tgt_pb = col_f.number_input("Target P/B Benchmark", value=float(default_pb), key=f"val_tgt_pb_{ticker}")

        base_cf = fcf if "FCF" in base_cf_choice else net_income

        dcf_value = 0.0
        if base_cf > 0 and has_valid_shares:
            cfs = [base_cf * (1 + stage1_g) ** i for i in range(1, 6)]
            pv_cfs = sum(cfs[i - 1] / (1 + wacc) ** i for i in range(1, 6))
            tv = cfs[-1] * (1 + term_g) / (wacc - term_g)
            pv_total = pv_cfs + (tv / (1 + wacc) ** 5)
            equity_val = (pv_total - net_debt) if "FCF" in base_cf_choice else pv_total
            dcf_value = max(equity_val / shares, 0.0)

        comps_pe_val = fwd_eps * tgt_pe if fwd_eps > 0 else 0.0
        comps_pb_val = bvps * tgt_pb if bvps > 0 else 0.0

        ddm_value = (div * (1 + term_g) / (wacc - term_g)) if div > 0 else 0.0
        is_ddm_valid = (payout > 0.10 and div > 0)

        # Reverse DCF (Market Implied Growth) using true Market Cap / Per-Share FCF
        implied_g = None
        if base_cf > 0 and market_cap > 0 and has_valid_shares:
            tgt_target = (market_cap + net_debt) if "FCF" in base_cf_choice else market_cap
            if tgt_target > 0:
                low, high = -0.30, 1.00
                for _ in range(40):
                    mid = (low + high) / 2.0
                    t_cfs = [base_cf * (1 + mid) ** i for i in range(1, 6)]
                    t_pv_total = (
                        sum(t_cfs[i - 1] / (1 + wacc) ** i for i in range(1, 6))
                        + (t_cfs[-1] * (1 + term_g) / (wacc - term_g) / (1 + wacc) ** 5)
                    )
                    if t_pv_total < tgt_target:
                        low = mid
                    else:
                        high = mid
                implied_g = (low + high) / 2.0

        valid_models = [v for v in [dcf_value, comps_pe_val, comps_pb_val] if v > 0]
        if is_ddm_valid and ddm_value > 0:
            valid_models.append(ddm_value)

        avg_intrinsic = float(np.mean(valid_models)) if valid_models else 0.0
        implied_upside = ((avg_intrinsic - price) / price * 100.0) if avg_intrinsic > 0 else 0.0
        mos = ((avg_intrinsic - price) / avg_intrinsic * 100.0) if avg_intrinsic > price else 0.0

        st.markdown("### Valuation Outputs")
        vc1, vc2, vc3, vc4, vc5 = st.columns(5)
        vc1.metric("DCF Value", f"${dcf_value:.2f}" if dcf_value > 0 else "N/A")
        vc2.metric("Comps (P/E)", f"${comps_pe_val:.2f}" if comps_pe_val > 0 else "N/A")
        vc3.metric("Comps (P/B)", f"${comps_pb_val:.2f}" if comps_pb_val > 0 else "N/A")
        ddm_label = "Gordon DDM" if is_ddm_valid else "DDM (Excluded <10% Payout)"
        vc4.metric(ddm_label, f"${ddm_value:.2f}" if ddm_value > 0 else "N/A")
        vc5.metric("Market Implied Growth", f"{implied_g * 100:.1f}%" if implied_g is not None else "N/A")

        colX, colY = st.columns(2)
        colX.metric("🎯 Blended Intrinsic Value", f"${avg_intrinsic:.2f}" if avg_intrinsic > 0 else "N/A", f"{implied_upside:+.1f}% Implied Upside" if avg_intrinsic > 0 else None)
        colY.metric("🛡️ True Margin of Safety", f"{mos:.1f}%" if mos > 0 else "0.0%", "Safety Buffer" if mos > 0 else "Overvalued")

        st.markdown("### 🏟️ Football Field Valuation (±15% Sensitivity)")
        fig3 = go.Figure()

        def add_football_bar(name, base_val, color, excluded=False):
            if base_val > 0:
                low_val, high_val = base_val * 0.85, base_val * 1.15
                opacity = 0.3 if excluded else 1.0
                fig3.add_trace(
                    go.Bar(
                        y=[name],
                        x=[high_val - low_val],
                        base=[low_val],
                        orientation="h",
                        name=name,
                        marker_color=color,
                        opacity=opacity,
                        text=f"${low_val:.1f} - ${high_val:.1f}",
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(color="white"),
                    )
                )

        add_football_bar("DCF Model", dcf_value, "#1f77b4")
        add_football_bar("Comps (P/E)", comps_pe_val, "#ff7f0e")
        add_football_bar("Comps (P/B)", comps_pb_val, "#2ca02c")
        add_football_bar("DDM", ddm_value, "#9467bd", excluded=not is_ddm_valid)

        t_low, t_high = float(data.get("Target_Low") or 0), float(data.get("Target_High") or 0)
        if t_low > 0 and t_high > 0:
            fig3.add_trace(
                go.Bar(
                    y=["Wall St Targets"],
                    x=[t_high - t_low],
                    base=[t_low],
                    orientation="h",
                    name="Targets",
                    marker_color="#8c564b",
                    text=f"${t_low:.1f} - ${t_high:.1f}",
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(color="white"),
                )
            )

        fig3.add_vline(
            x=price,
            line_dash="dash",
            line_color="red",
            layer="below",
            annotation=dict(
                text=f"Current: ${price:.2f}",
                y=1.05,
                yref="paper",
                showarrow=False,
                font=dict(color="red", size=13),
            ),
        )

        fig3.update_layout(
            barmode="overlay",
            height=500,
            showlegend=False,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=50, b=0),
            xaxis=dict(title="Implied Share Price ($)"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig3, width="stretch")
