import streamlit as st
import data_engine
import tab_summary
import tab_charting
import tab_valuation
import tab_financials

# ==========================================
# 1. Page Config & CSS
# ==========================================
st.set_page_config(page_title="Seeking Alpha Terminal", layout="wide", page_icon="🏦")

st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {padding-top: 1.5rem;}
        div[data-testid="stMetricValue"] {font-size: 1.6rem;}
        .stMultiSelect span {font-size: 0.9rem;}
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Sidebar Navigation & Data Initialization
# ==========================================
with st.sidebar:
    st.markdown("## ⚙️ Terminal Engine")
    fmp_key = st.text_input("FMP API Key (Optional)", type="password", help="Leave blank to default to EDGAR + yfinance.")
    ticker_input = st.text_input("Search Ticker", value="GOOGL").upper()
    
    # Init Data Engine cache
    data = data_engine.get_company_data(ticker_input, fmp_key)
    
    st.markdown("---")
    st.markdown("### 📊 Live Quote")
    if data and data.get("Price", 0) > 0:
        st.metric("Price", f"${data['Price']:.2f}")
        st.metric("Market Cap", f"${data['Market_Cap']/1e9:.2f}B")
        if "✅" in data["Status"]: st.success(data["Status"])
        else: st.warning(data["Status"])

# ==========================================
# 3. Main Routing Layout
# ==========================================
st.markdown(f"# {ticker_input} - Institutional Research Terminal")

tab1, tab2, tab3, tab4 = st.tabs([
    "📑 Summary & Technicals", 
    "📈 Fundamental Charting", 
    "🧮 Valuation Workbench", 
    "🤖 Financials & AI Insights"
])

with tab1:
    tab_summary.render_summary_tab(data, ticker_input, data_engine)

with tab2:
    tab_charting.render_charting_tab(ticker_input, data_engine)

with tab3:
    tab_valuation.render_valuation_tab(data)

with tab4:
    tab_financials.render_financials_tab(ticker_input)
