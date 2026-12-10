import streamlit as st
import numpy as np
import plotly.graph_objects as go

def render_valuation_tab(data):
    if data and data.get("Price", 0) > 0:
        st.markdown("### 🧮 Terminal Valuation Models")
        
        fcf = data.get("FCF", 0)
        net_income = data.get("Net_Income", 0)
        fwd_eps = data.get("Forward_EPS", 0)
        trailing_pe = data.get("Trailing_PE", 15.0)
        pb = data.get("PB", 1.0)
        div = data.get("Dividend_Rate", 0.0)
        payout = data.get("Payout_Ratio", 0.0)
        shares = data.get("Shares", 1)
        price = data["Price"]
        
        default_pe = trailing_pe if (trailing_pe > 0 and trailing_pe < 100) else 18.0
        default_pb = pb if pb > 0 else 1.5
        
        with st.expander("⚙️ Valuation Assumptions & Bridge Adjustments", expanded=True):
            col_a, col_b, col_c, col_d = st.columns(4)
            wacc = col_a.number_input("Discount Rate (%)", value=9.5, step=0.5, help="WACC for Unlevered FCF. Ke for Net Income.") / 100
            term_g = col_b.number_input("Terminal Growth (%)", value=2.5, step=0.1) / 100
            term_g = min(term_g, wacc - 0.005)
            
            stage1_g = col_c.number_input("Stage 1 Growth (1-5 Yr) (%)", value=12.0, step=1.0) / 100
            base_cf_choice = col_d.selectbox("Discount Metric Bridge", ["Unlevered FCF (EV Bridge)", "Net Income (Equity Bridge)"], index=0 if fcf > 0 else 1)
            
            st.markdown("<hr style='margin:0.5rem 0'>", unsafe_allow_html=True)
            col_e, col_f, _, _ = st.columns(4)
            tgt_pe = col_e.number_input("Target P/E Benchmark", value=float(default_pe))
            tgt_pb = col_f.number_input("Target P/B Benchmark", value=float(default_pb))
        
        base_cf = fcf if "FCF" in base_cf_choice else net_income
        
        dcf_value = 0.0
        if base_cf > 0:
            cfs = [base_cf * (1 + stage1_g)**i for i in range(1, 6)]
            pv_cfs = sum(cfs[i-1] / (1 + wacc)**i for i in range(1, 6))
            tv = cfs[-1] * (1 + term_g) / (wacc - term_g)
            pv_total = pv_cfs + (tv / (1 + wacc)**5)
            equity_val = (pv_total - data.get("Net_Debt", 0)) if "FCF" in base_cf_choice else pv_total
            dcf_value = max(equity_val / shares, 0)
            
        comps_pe_val = fwd_eps * tgt_pe if fwd_eps > 0 else 0.0
        comps_pb_val = data.get("Book_Value_Per_Share", 0) * tgt_pb
        
        ddm_value = (div * (1 + term_g) / (wacc - term_g)) if div > 0 else 0.0
        is_ddm_valid = (payout > 0.10 and div > 0)
        
        implied_g = 0.0
        if base_cf > 0 and price > 0:
            tgt_target = (price * shares) + data.get("Net_Debt", 0) if "FCF" in base_cf_choice else (price * shares)
            low, high = -0.3, 1.0 
            for _ in range(35):
                mid = (low + high) / 2
                t_cfs = [base_cf * (1 + mid)**i for i in range(1, 6)]
                t_pv_total = sum(t_cfs[i-1] / (1 + wacc)**i for i in range(1, 6)) + (t_cfs[-1] * (1 + term_g) / (wacc - term_g) / (1 + wacc)**5)
                if t_pv_total < tgt_target: low = mid
                else: high = mid
            implied_g = (low + high) / 2

        valid_models = [v for v in [dcf_value, comps_pe_val, comps_pb_val] if v > 0]
        if is_ddm_valid and ddm_value > 0: valid_models.append(ddm_value)
        
        avg_intrinsic = np.mean(valid_models) if valid_models else 0.0
        implied_upside = ((avg_intrinsic - price) / price * 100) if avg_intrinsic > 0 else 0.0
        mos = ((avg_intrinsic - price) / avg_intrinsic * 100) if avg_intrinsic > price else 0.0

        st.markdown("### Valuation Outputs")
        vc1, vc2, vc3, vc4, vc5 = st.columns(5)
        vc1.metric("DCF Value", f"${dcf_value:.2f}" if dcf_value > 0 else "N/A")
        vc2.metric("Comps (P/E)", f"${comps_pe_val:.2f}" if comps_pe_val > 0 else "N/A")
        vc3.metric("Comps (P/B)", f"${comps_pb_val:.2f}" if comps_pb_val > 0 else "N/A")
        ddm_label = "Gordon DDM" if is_ddm_valid else "DDM (Excluded <10% Payout)"
        vc4.metric(ddm_label, f"${ddm_value:.2f}" if ddm_value > 0 else "N/A")
        vc5.metric("Market Implied Growth", f"{implied_g*100:.1f}%" if implied_g != 0 else "N/A")

        colX, colY = st.columns(2)
        colX.metric("🎯 Blended Intrinsic Value", f"${avg_intrinsic:.2f}" if avg_intrinsic > 0 else "N/A", f"{implied_upside:+.1f}% Implied Upside")
        colY.metric("🛡️ True Margin of Safety", f"{mos:.1f}%" if mos > 0 else "0.0%", "Safety Buffer" if mos > 0 else "Overvalued")

        st.markdown("### 🏟️ Football Field Valuation (±15% Sensitivity)")
        fig3 = go.Figure()
        
        def add_football_bar(name, base_val, color, excluded=False):
            if base_val > 0:
                low_val, high_val = base_val * 0.85, base_val * 1.15
                opacity = 0.3 if excluded else 1.0
                fig3.add_trace(go.Bar(
                    y=[name], x=[high_val - low_val], base=[low_val],
                    orientation='h', name=name, marker_color=color, opacity=opacity,
                    text=f"${low_val:.1f} - ${high_val:.1f}", textposition='inside', insidetextanchor='middle', textfont=dict(color='white')
                ))

        add_football_bar("DCF Model", dcf_value, '#1f77b4')
        add_football_bar("Comps (P/E)", comps_pe_val, '#ff7f0e')
        add_football_bar("Comps (P/B)", comps_pb_val, '#2ca02c')
        add_football_bar("DDM", ddm_value, '#9467bd', excluded=not is_ddm_valid)

        t_low, t_high = data.get("Target_Low", 0), data.get("Target_High", 0)
        if t_low > 0 and t_high > 0:
            fig3.add_trace(go.Bar(
                y=["Wall St Targets"], x=[t_high - t_low], base=[t_low],
                orientation='h', name='Targets', marker_color='#8c564b',
                text=f"${t_low:.1f} - ${t_high:.1f}", textposition='inside', insidetextanchor='middle', textfont=dict(color='white')
            ))

        fig3.add_vline(x=price, line_dash="dash", line_color="red", layer="below",
            annotation=dict(text=f"Current: ${price:.2f}", y=1.05, yref='paper', showarrow=False, font=dict(color="red", size=13)))

        fig3.update_layout(
            barmode='overlay', height=500, showlegend=False, template="plotly_dark",
            margin=dict(l=0, r=0, t=50, b=0), xaxis=dict(title="Implied Share Price ($)"), yaxis=dict(title="")
        )
        st.plotly_chart(fig3, use_container_width=True)
