import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tab_summary import visible_y_range

# ==========================================
# Seeking Alpha-Style Color Palette & Catalog
# ==========================================
SERIES_COLORS = [
    "#29b6f6",  # Sky Blue
    "#ff9800",  # Amber Orange
    "#26a69a",  # Teal Green
    "#ef5350",  # Coral Red
    "#ab47bc",  # Purple
    "#ec407a",  # Magenta Pink
    "#fdd835",  # Gold Yellow
]

TIMEFRAMES = ["1D", "5D", "1M", "6M", "YTD", "1Y", "3Y", "5Y", "10Y"]

METRIC_CATEGORIES = {
    "Company Details": [
        "Diluted Shares Outstanding",
        "Book Value Per Share",
        "Revenue Per Share (TTM)",
        "FCF Per Share (TTM)",
        "Cash Per Share",
    ],
    "Earnings": [
        "EPS Diluted (TTM)",
        "EPS Diluted (Quarterly)",
        "EPS Growth YoY (%)",
        "Earnings Yield (%)",
    ],
    "Dividends": [
        "Dividend Yield (TTM %)",
        "Annual Dividend Per Share (TTM)",
        "Dividends Paid (TTM)",
        "Dividend Payout Ratio (%)",
    ],
    "Valuation": [
        "Market Cap",
        "Enterprise Value",
        "P/E (TTM)",
        "P/S (TTM)",
        "P/B",
        "EV / EBITDA (TTM)",
        "EV / Revenue (TTM)",
        "Price / Free Cash Flow",
        "FCF Yield (%)",
    ],
    "Growth": [
        "Revenue Growth YoY (%)",
        "Gross Profit Growth YoY (%)",
        "Operating Income Growth YoY (%)",
        "Net Income Growth YoY (%)",
        "FCF Growth YoY (%)",
    ],
    "Performance": [
        "Price",
        "Price Return (%)",
        "Total Return (%)",
        "Volume",
        "50-Day SMA",
        "200-Day SMA",
    ],
    "Profitability": [
        "Gross Margin (%)",
        "Operating Margin (%)",
        "EBITDA Margin (%)",
        "Net Margin (%)",
        "FCF Margin (%)",
        "ROE (%)",
        "ROA (%)",
        "ROIC (%)",
    ],
    "Ownership": [
        "Share Buybacks (TTM)",
        "Buyback Yield (%)",
        "Shareholder Yield (%)",
        "Net Share Count Change YoY (%)",
    ],
    "Debt": [
        "Total Debt",
        "Net Debt",
        "Debt to Equity",
        "Debt to Assets (%)",
        "Net Debt / EBITDA",
        "Current Ratio",
    ],
    "Income Statement": [
        "Total Revenue (TTM)",
        "Total Revenue (Quarterly)",
        "Gross Profit (TTM)",
        "Operating Income (TTM)",
        "EBITDA (TTM)",
        "Net Income (TTM)",
        "R&D Expense (TTM)",
    ],
    "Balance Sheet": [
        "Total Assets",
        "Current Assets",
        "Cash & Short-Term Investments",
        "Total Liabilities",
        "Current Liabilities",
        "Stockholders Equity",
    ],
    "Cash Flow": [
        "Operating Cash Flow (TTM)",
        "Capital Expenditure (TTM)",
        "Free Cash Flow (TTM)",
        "Operating Cash Flow (Quarterly)",
        "Free Cash Flow (Quarterly)",
    ],
}

METRIC_TO_CATEGORY = {
    metric: cat
    for cat, metrics in METRIC_CATEGORIES.items()
    for metric in metrics
}

PER_SHARE_METRICS = {
    "Price",
    "50-Day SMA",
    "200-Day SMA",
    "EPS Diluted (TTM)",
    "EPS Diluted (Quarterly)",
    "Book Value Per Share",
    "Revenue Per Share (TTM)",
    "FCF Per Share (TTM)",
    "Cash Per Share",
    "Annual Dividend Per Share (TTM)",
}

LARGE_CURRENCY_METRICS = {
    "Market Cap",
    "Enterprise Value",
    "Total Revenue (TTM)",
    "Total Revenue (Quarterly)",
    "Gross Profit (TTM)",
    "Operating Income (TTM)",
    "EBITDA (TTM)",
    "Net Income (TTM)",
    "R&D Expense (TTM)",
    "Total Assets",
    "Current Assets",
    "Cash & Short-Term Investments",
    "Total Liabilities",
    "Current Liabilities",
    "Stockholders Equity",
    "Total Debt",
    "Net Debt",
    "Operating Cash Flow (TTM)",
    "Capital Expenditure (TTM)",
    "Free Cash Flow (TTM)",
    "Operating Cash Flow (Quarterly)",
    "Free Cash Flow (Quarterly)",
    "Dividends Paid (TTM)",
    "Share Buybacks (TTM)",
}

RATIO_METRICS = {
    "P/E (TTM)",
    "P/S (TTM)",
    "P/B",
    "EV / EBITDA (TTM)",
    "EV / Revenue (TTM)",
    "Price / Free Cash Flow",
    "Debt to Equity",
    "Net Debt / EBITDA",
    "Current Ratio",
}

VALUATION_MULTIPLE_CAPS = {
    "P/E (TTM)": 120.0,
    "EV / EBITDA (TTM)": 100.0,
    "Price / Free Cash Flow": 120.0,
    "P/S (TTM)": 60.0,
    "EV / Revenue (TTM)": 60.0,
    "P/B": 60.0,
}

COUNT_METRICS = {
    "Diluted Shares Outstanding",
    "Volume",
}


# ==========================================
# Formatting & Timeframe Helpers
# ==========================================
def get_metric_unit_group(metric_name):
    if "%" in metric_name:
        return "pct"
    if metric_name in PER_SHARE_METRICS:
        return "per_share"
    if metric_name in LARGE_CURRENCY_METRICS:
        return "currency_large"
    if metric_name in RATIO_METRICS:
        return "ratio"
    if metric_name in COUNT_METRICS:
        return "count"
    return "other"


def format_large_number(val, prefix=""):
    if val is None or pd.isna(val):
        return "N/A"
    sign = "-" if val < 0 else ""
    av = abs(float(val))
    if av >= 1e12:
        return f"{sign}{prefix}{av / 1e12:.2f}T"
    if av >= 1e9:
        return f"{sign}{prefix}{av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}{prefix}{av / 1e6:.2f}M"
    if av >= 1e3:
        return f"{sign}{prefix}{av / 1e3:.2f}K"
    return f"{sign}{prefix}{av:.2f}"


def format_metric_value(val, metric_name, is_pct_normalized=False):
    if val is None or pd.isna(val):
        return "N/A"
    if is_pct_normalized:
        return f"{val:+.2f}%"
    group = get_metric_unit_group(metric_name)
    if group == "pct":
        if metric_name in ("Price Return (%)", "Total Return (%)"):
            return f"{val:+.2f}%"
        return f"{val:.2f}%"
    if group == "per_share":
        return f"${val:,.2f}"
    if group == "currency_large":
        return format_large_number(val, prefix="$")
    if group == "ratio":
        return f"{val:.2f}x"
    if group == "count":
        return format_large_number(val, prefix="")
    return f"{val:,.2f}"


def get_axis_title(unit_group, is_pct_normalized=False):
    if is_pct_normalized:
        return "% Change"
    titles = {
        "pct": "Percentage (%)",
        "per_share": "USD / Share ($)",
        "currency_large": "USD ($)",
        "ratio": "Multiple / Ratio (x)",
        "count": "Shares / Volume",
    }
    return titles.get(unit_group, "Value")


def compute_start_date(last_date, timeframe):
    if timeframe == "1D":
        return last_date - pd.Timedelta(days=1)
    if timeframe == "5D":
        return last_date - pd.Timedelta(days=7)
    if timeframe == "1M":
        return last_date - pd.DateOffset(months=1)
    if timeframe == "6M":
        return last_date - pd.DateOffset(months=6)
    if timeframe == "YTD":
        return pd.Timestamp(year=last_date.year, month=1, day=1)
    if timeframe == "1Y":
        return last_date - pd.DateOffset(years=1)
    if timeframe == "3Y":
        return last_date - pd.DateOffset(years=3)
    if timeframe == "5Y":
        return last_date - pd.DateOffset(years=5)
    return last_date - pd.DateOffset(years=10)


# ==========================================
# State Initialization & Seeking Alpha Rules
# ==========================================
def _init_chart_state(ticker_input):
    primary = (ticker_input or "GOOGL").strip().upper()
    if "chart_primary_ticker" not in st.session_state:
        st.session_state.chart_primary_ticker = primary
        st.session_state.chart_symbols = [primary]
    elif st.session_state.chart_primary_ticker != primary:
        # User changed the sidebar search ticker -> update primary symbol cleanly
        old_primary = st.session_state.chart_primary_ticker
        st.session_state.chart_primary_ticker = primary
        existing = [s for s in st.session_state.get("chart_symbols", []) if s != old_primary and s != primary]
        st.session_state.chart_symbols = [primary] + existing[:6]

    if "chart_symbols" not in st.session_state or not st.session_state.chart_symbols:
        st.session_state.chart_symbols = [primary]
    if "chart_metrics" not in st.session_state or not st.session_state.chart_metrics:
        st.session_state.chart_metrics = ["Price"]
    if "chart_timeframe" not in st.session_state:
        st.session_state.chart_timeframe = "5Y"
    if "chart_scale_mode" not in st.session_state:
        st.session_state.chart_scale_mode = "Absolute Values"
    if "chart_cap_multiples" not in st.session_state:
        st.session_state.chart_cap_multiples = True
    if "chart_rule_notice" not in st.session_state:
        st.session_state.chart_rule_notice = None


def _apply_symbols_commit(new_symbols, primary_fallback):
    cleaned = []
    for s in new_symbols:
        sym = s.strip().upper()
        if sym and sym not in cleaned:
            cleaned.append(sym)
    if not cleaned:
        cleaned = [primary_fallback]
    cleaned = cleaned[:7]

    st.session_state.chart_symbols = cleaned
    if len(cleaned) > 1 and len(st.session_state.chart_metrics) > 1:
        kept_metric = st.session_state.chart_metrics[0]
        st.session_state.chart_metrics = [kept_metric]
        st.session_state.chart_rule_notice = (
            f"Multi-symbol comparison plots 1 metric at a time. Metrics trimmed to '{kept_metric}'."
        )
    else:
        st.session_state.chart_rule_notice = None


def _apply_metrics_commit(new_metrics):
    cleaned = []
    for m in new_metrics:
        if m in METRIC_TO_CATEGORY and m not in cleaned:
            cleaned.append(m)
    if not cleaned:
        cleaned = ["Price"]
    cleaned = cleaned[:7]

    st.session_state.chart_metrics = cleaned
    if len(cleaned) > 1 and len(st.session_state.chart_symbols) > 1:
        primary = st.session_state.chart_symbols[0]
        cleared_peers = st.session_state.chart_symbols[1:]
        st.session_state.chart_symbols = [primary]
        st.session_state.chart_rule_notice = (
            f"Multiple metrics can only be plotted for a single symbol. Cleared peer symbol(s): {', '.join(cleared_peers)}."
        )
    else:
        st.session_state.chart_rule_notice = None


# ==========================================
# Modal 1: + Select Symbols (st.dialog)
# ==========================================
@st.dialog("Select Symbols (Up to 7)", width="medium")
def open_symbols_modal(primary_ticker, data_engine):
    if "dlg_symbols_draft" not in st.session_state:
        st.session_state.dlg_symbols_draft = list(st.session_state.chart_symbols)

    draft = st.session_state.dlg_symbols_draft

    st.caption(
        "Compare up to 7 ticker symbols side-by-side. "
        "Note: Comparing multiple symbols limits the chart to 1 metric at a time."
    )
    if len(st.session_state.chart_metrics) > 1:
        st.warning(
            f"You currently have {len(st.session_state.chart_metrics)} metrics selected. "
            f"Adding peer symbols will automatically keep only '{st.session_state.chart_metrics[0]}'."
        )

    # Search / Add Ticker form
    with st.form("add_symbol_form", clear_on_submit=True):
        c_inp, c_btn = st.columns([4, 1])
        new_sym = c_inp.text_input(
            "Add Ticker Symbol",
            placeholder="Type ticker symbol (e.g. MSFT, AAPL, NVDA)...",
            label_visibility="collapsed",
        )
        submitted = c_btn.form_submit_button("Add", use_container_width=True, type="primary")
        if submitted and new_sym.strip():
            for token in new_sym.replace(" ", ",").split(","):
                sym = token.strip().upper()
                if sym and sym not in draft and len(draft) < 7:
                    draft.append(sym)
            st.session_state.dlg_symbols_draft = draft
            st.rerun(scope="fragment")

    # Quick-Add Related Peer Suggestions
    peers = data_engine.get_peer_suggestions(primary_ticker)
    st.markdown("**Related Peer Suggestions**")
    peer_cols = st.columns(len(peers))
    for i, peer in enumerate(peers):
        already = peer in draft
        btn_label = f"✓ {peer}" if already else f"+ {peer}"
        if peer_cols[i].button(
            btn_label,
            key=f"peer_add_{peer}",
            disabled=already or len(draft) >= 7,
            use_container_width=True,
        ):
            draft.append(peer)
            st.session_state.dlg_symbols_draft = draft
            st.rerun(scope="fragment")

    st.markdown("---")
    st.markdown(f"**Selected Symbols ({len(draft)} / 7)**")

    if not draft:
        st.info("No symbols selected. Add at least one ticker above.")
    else:
        for idx, sym in enumerate(draft):
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            r_num, r_sym, r_del = st.columns([0.8, 4.2, 1])
            r_num.markdown(
                f"<div style='padding-top:6px; font-weight:700; color:{color};'>#{idx + 1}</div>",
                unsafe_allow_html=True,
            )
            tag = " (Primary)" if idx == 0 else ""
            r_sym.markdown(
                f"<div style='padding-top:6px;'>"
                f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{color};margin-right:8px;'></span>"
                f"<b>{sym}</b><span style='color:#8b949e;font-size:0.85rem;'>{tag}</span></div>",
                unsafe_allow_html=True,
            )
            if r_del.button("✕", key=f"rm_sym_dlg_{idx}_{sym}", disabled=len(draft) <= 1, use_container_width=True):
                draft.pop(idx)
                st.session_state.dlg_symbols_draft = draft
                st.rerun(scope="fragment")

    st.markdown("---")
    b1, b2, b3 = st.columns([1.5, 1.5, 2])
    if b1.button("Reset to Primary", use_container_width=True):
        st.session_state.dlg_symbols_draft = [primary_ticker]
        st.rerun(scope="fragment")
    if b2.button("Cancel", use_container_width=True):
        st.session_state.pop("dlg_symbols_draft", None)
        st.rerun()
    if b3.button("Update Chart", type="primary", use_container_width=True):
        committed = list(st.session_state.dlg_symbols_draft)
        st.session_state.pop("dlg_symbols_draft", None)
        _apply_symbols_commit(committed, primary_ticker)
        st.rerun()


# ==========================================
# Modal 2: + Select Metrics (st.dialog, 3-Column)
# ==========================================
@st.dialog("Select Metrics (Up to 7)", width="large")
def open_metrics_modal():
    if "dlg_metrics_draft" not in st.session_state:
        st.session_state.dlg_metrics_draft = list(st.session_state.chart_metrics)
    if "dlg_active_category" not in st.session_state:
        first_m = st.session_state.dlg_metrics_draft[0] if st.session_state.dlg_metrics_draft else "Price"
        st.session_state.dlg_active_category = METRIC_TO_CATEGORY.get(first_m, "Performance")

    draft = st.session_state.dlg_metrics_draft

    # Seeking Alpha Rule Warning Note
    if len(st.session_state.chart_symbols) > 1:
        st.warning(
            f"⚠️ Seeking Alpha Rule: Multiple metrics can only be plotted for a single symbol. "
            f"Selecting more than 1 metric will automatically clear peer symbols ({', '.join(st.session_state.chart_symbols[1:])}) "
            f"and keep only {st.session_state.chart_symbols[0]}."
        )
    else:
        st.info(
            "ℹ️ Multiple metrics can only be plotted for a single symbol (up to 7 metrics). "
            "If you later add peer symbols, only the first metric will be compared."
        )

    # Top Search Bar
    search_query = st.text_input(
        "Search Metrics",
        placeholder="🔍 Search metrics across all 12 categories (e.g. Revenue, EBITDA, P/E, FCF, ROE, Dividend)...",
        label_visibility="collapsed",
        key="dlg_metric_search",
    ).strip()

    # 3-Column Seeking Alpha Layout
    col_cat, col_met, col_sel = st.columns([1.15, 1.65, 1.2], gap="medium")

    # --- Column 1: Categories (12 Categories) ---
    with col_cat:
        st.markdown("##### Categories")
        with st.container(height=420, border=True):
            for cat, cat_metrics in METRIC_CATEGORIES.items():
                sel_count = sum(1 for m in cat_metrics if m in draft)
                is_active = (st.session_state.dlg_active_category == cat) and not search_query
                badge = f" ({sel_count})" if sel_count > 0 else ""
                if st.button(
                    f"{cat}{badge}",
                    key=f"cat_btn_{cat}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.dlg_active_category = cat
                    st.rerun(scope="fragment")

    # --- Column 2: Metrics Checkboxes ---
    with col_met:
        if search_query:
            st.markdown(f"##### Matches for '{search_query}'")
            q_lower = search_query.lower()
            visible_items = [
                (cat, m)
                for cat, m_list in METRIC_CATEGORIES.items()
                for m in m_list
                if q_lower in m.lower() or q_lower in cat.lower()
            ]
        else:
            active_cat = st.session_state.dlg_active_category
            st.markdown(f"##### {active_cat}")
            visible_items = [(active_cat, m) for m in METRIC_CATEGORIES[active_cat]]

        with st.container(height=420, border=True):
            if not visible_items:
                st.caption("No metrics match your search.")
            else:
                at_limit = len(draft) >= 7
                for cat, m in visible_items:
                    checked = m in draft
                    label = f"{m}  ·  _{cat}_" if search_query else m
                    new_val = st.checkbox(
                        label,
                        value=checked,
                        key=f"mchk_{cat}_{m}_{1 if checked else 0}",
                        disabled=(at_limit and not checked),
                    )
                    if new_val and not checked:
                        if len(draft) < 7:
                            draft.append(m)
                            st.session_state.dlg_metrics_draft = draft
                            st.rerun(scope="fragment")
                    elif not new_val and checked:
                        draft.remove(m)
                        st.session_state.dlg_metrics_draft = draft
                        st.rerun(scope="fragment")

    # --- Column 3: Selected Metrics (Up to 7) ---
    with col_sel:
        st.markdown(f"##### Selected ({len(draft)} / 7)")
        with st.container(height=360, border=True):
            if not draft:
                st.caption("Select 1 to 7 metrics from the middle column.")
            else:
                for idx, m in enumerate(draft):
                    color = SERIES_COLORS[idx % len(SERIES_COLORS)]
                    s_lbl, s_rm = st.columns([4.2, 1])
                    s_lbl.markdown(
                        f"<div style='padding-top:4px; font-size:0.88rem;'>"
                        f"<span style='display:inline-block;width:9px;height:9px;border-radius:50%;background:{color};margin-right:6px;'></span>"
                        f"<b>{m}</b></div>",
                        unsafe_allow_html=True,
                    )
                    if s_rm.button("✕", key=f"rm_met_dlg_{idx}_{m}", use_container_width=True):
                        draft.remove(m)
                        st.session_state.dlg_metrics_draft = draft
                        st.rerun(scope="fragment")

        b_clr, b_upd = st.columns([1, 1.6])
        if b_clr.button("Clear All", use_container_width=True, disabled=len(draft) == 0):
            st.session_state.dlg_metrics_draft = []
            st.rerun(scope="fragment")
        if b_upd.button("Update Chart", type="primary", use_container_width=True, disabled=len(draft) == 0):
            committed = list(st.session_state.dlg_metrics_draft)
            st.session_state.pop("dlg_metrics_draft", None)
            _apply_metrics_commit(committed)
            st.rerun()


# ==========================================
# Main Fundamental Charting Tab Renderer
# ==========================================
def render_charting_tab(ticker_input, data_engine):
    _init_chart_state(ticker_input)

    symbols = st.session_state.chart_symbols
    metrics = st.session_state.chart_metrics
    primary_ticker = symbols[0]

    # Enforce Seeking Alpha rule defensively
    if len(symbols) > 1 and len(metrics) > 1:
        metrics = [metrics[0]]
        st.session_state.chart_metrics = metrics

    # Inject subtle Seeking Alpha card & toolbar polish CSS
    st.markdown(
        """
        <style>
            .sa-card-title {
                font-size: 0.82rem;
                color: #b0bec5;
                font-weight: 600;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                line-height: 1.3;
            }
            .sa-card-val {
                font-size: 1.25rem;
                font-weight: 700;
                color: #ffffff;
                line-height: 1.25;
                margin-top: 2px;
            }
            .sa-card-delta-pos {
                font-size: 0.82rem;
                font-weight: 600;
                color: #26a69a;
            }
            .sa-card-delta-neg {
                font-size: 0.82rem;
                font-weight: 600;
                color: #ef5350;
            }
            .sa-card-delta-flat {
                font-size: 0.82rem;
                font-weight: 600;
                color: #9e9e9e;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    h_left, h_right = st.columns([3, 2])
    with h_left:
        st.markdown("### 📈 Fundamental & Peer Comparison Chart")
        st.caption("10-Year SEC EDGAR XBRL Fundamentals & Market History — Seeking Alpha Style Workbench")

    # Top Action Bar: + Select Symbols | + Select Metrics | Scale Toggle | Outlier Cap Toggle
    act1, act2, act3, act4 = st.columns([1.3, 1.3, 1.7, 1.3], vertical_alignment="center")
    with act1:
        sym_label = f"+ Select Symbols ({len(symbols)})"
        if st.button(sym_label, use_container_width=True, type="secondary", key="btn_open_symbols"):
            st.session_state.dlg_symbols_draft = list(symbols)
            open_symbols_modal(primary_ticker, data_engine)
    with act2:
        met_label = f"+ Select Metrics ({len(metrics)})"
        if st.button(met_label, use_container_width=True, type="secondary", key="btn_open_metrics"):
            st.session_state.dlg_metrics_draft = list(metrics)
            open_metrics_modal()
    with act3:
        scale_mode = st.segmented_control(
            "Scale Mode",
            options=["Absolute Values", "% Change"],
            default=st.session_state.chart_scale_mode,
            selection_mode="single",
            required=True,
            label_visibility="collapsed",
            key="sa_scale_mode",
        )
        if scale_mode:
            st.session_state.chart_scale_mode = scale_mode
    with act4:
        cap_multiples = st.checkbox(
            "Cap Extreme Multiples",
            value=st.session_state.chart_cap_multiples,
            key="sa_cap_multiples",
            help="Clips valuation ratio spikes (e.g. P/E > 120x) so one outlier quarter doesn't flatten peer lines. Hover always shows exact values.",
        )
        st.session_state.chart_cap_multiples = cap_multiples

    # Horizontal Timeframe Bar: 1D | 5D | 1M | 6M | YTD | 1Y | 3Y | 5Y | 10Y
    timeframe = st.segmented_control(
        "Timeframe",
        options=TIMEFRAMES,
        default=st.session_state.chart_timeframe,
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="sa_timeframe",
    )
    if timeframe:
        st.session_state.chart_timeframe = timeframe

    # Rule adjustment notification banner
    if st.session_state.chart_rule_notice:
        st.warning(f"⚠️ {st.session_state.chart_rule_notice}")

    is_pct_mode = st.session_state.chart_scale_mode == "% Change"
    active_tf = st.session_state.chart_timeframe

    # Intraday (5-min bars, 5 sessions) only for 1D / 5D with pure price/return metrics;
    # every other timeframe uses the deep daily history (10Y viewport + 1Y lookback).
    intraday_compatible = active_tf in ("1D", "5D") and all(
        m in ("Price", "Price Return (%)", "Total Return (%)") for m in metrics
    )

    def _load_all(use_intraday):
        loaded, miss = {}, []
        for sym in symbols:
            # Both loaders are @st.cache_data keyed by ticker ONLY -> timeframe switches never re-fetch
            df_f = (
                data_engine.get_intraday_history(sym)
                if use_intraday
                else data_engine.get_fundamental_chart_data(sym)
            )
            if df_f is not None and not df_f.empty:
                loaded[sym] = df_f
            else:
                miss.append(sym)
        return loaded, miss

    with st.spinner("Loading SEC EDGAR & market data..."):
        data_dict, missing_symbols = _load_all(intraday_compatible)
        if intraday_compatible and (missing_symbols or not data_dict):
            # Intraday unavailable (holiday / pre-market / throttled) -> fall back to deep daily history for all
            intraday_compatible = False
            data_dict, missing_symbols = _load_all(False)

    if missing_symbols:
        st.warning(f"No data found for symbol(s): {', '.join(missing_symbols)}")

    if not data_dict:
        st.error("Unable to load data for the selected symbol(s). Please verify ticker symbols and retry.")
        return

    # Initial viewport [start_date, end_date] for the selected timeframe (strictly clamped to today)
    today_clamp = pd.Timestamp.today().normalize()
    global_max_date = max(df.index.max() for df in data_dict.values())
    min_avail = min(df.index.min() for df in data_dict.values())
    if intraday_compatible:
        end_date = global_max_date
        if active_tf == "1D":
            last_session = end_date.normalize()
            session_starts = [
                df.index[df.index >= last_session].min()
                for df in data_dict.values()
                if (df.index >= last_session).any()
            ]
            start_date = min(session_starts) if session_starts else last_session
        else:
            start_date = min_avail
    else:
        end_date = min(global_max_date, today_clamp)
        start_date = max(compute_start_date(end_date, active_tf), min_avail)

    # Build Series Payload: FULL history per series (for panning) + visible-window slice (for cards & y-range)
    series_items = []
    missing_metrics = []
    capped_notes = []
    color_idx = 0

    def _window(s):
        return s[(s.index >= start_date) & (s.index <= end_date)]

    for sym in symbols:
        if sym not in data_dict:
            continue
        df_full = data_dict[sym]
        df_full = df_full[df_full.index <= end_date]

        for metric in metrics:
            cap_limit = VALUATION_MULTIPLE_CAPS.get(metric) if st.session_state.chart_cap_multiples else None
            was_capped = False

            if metric in ("Price Return (%)", "Total Return (%)"):
                # Returns are rebased to the first visible bar so the card % and chart agree; the full
                # series is rebased to the same base so panning left shows the return path before the window.
                if metric == "Total Return (%)" and "Adj Close" in df_full.columns and df_full["Adj Close"].notna().any():
                    raw_col = "Adj Close"
                else:
                    raw_col = "Close" if "Close" in df_full.columns else "Price"
                if raw_col not in df_full.columns:
                    missing_metrics.append(f"{sym}: {metric}")
                    continue
                raw_full = pd.to_numeric(df_full[raw_col], errors="coerce").dropna()
                raw_vis = _window(raw_full)
                if raw_vis.empty:
                    raw_vis = raw_full.tail(2)
                if raw_vis.empty or float(raw_vis.iloc[0]) == 0:
                    missing_metrics.append(f"{sym}: {metric}")
                    continue
                base_v = float(raw_vis.iloc[0])
                plot_full = ((raw_full / base_v) - 1.0) * 100.0
                true_full = plot_full
                latest_abs = float(plot_full.loc[raw_vis.index[-1]])
                period_pct = latest_abs
                unit_group = "pct"
                plot_is_pct = True
            else:
                if metric not in df_full.columns:
                    missing_metrics.append(f"{sym}: {metric}")
                    continue
                raw_full = pd.to_numeric(df_full[metric], errors="coerce").dropna()
                raw_vis = _window(raw_full)
                if raw_vis.empty:
                    missing_metrics.append(f"{sym}: {metric}")
                    continue
                first_v = float(raw_vis.iloc[0])
                latest_abs = float(raw_vis.iloc[-1])
                period_pct = ((latest_abs - first_v) / abs(first_v)) * 100.0 if first_v != 0 else None

                if is_pct_mode:
                    plot_full = ((raw_full - first_v) / abs(first_v)) * 100.0 if first_v != 0 else raw_full * 0.0
                    true_full = plot_full
                    unit_group = "pct"
                    plot_is_pct = True
                else:
                    true_full = raw_full
                    if cap_limit is not None:
                        exceeded_any = (raw_full > cap_limit) | (raw_full < 0)
                        exceeded_vis = (raw_vis > cap_limit) | (raw_vis < 0)
                        if exceeded_any.any():
                            was_capped = True
                        if exceeded_vis.any():
                            capped_notes.append(f"{sym} {metric} (capped at {cap_limit:.0f}x)")
                        plot_full = raw_full.clip(lower=0.0, upper=cap_limit)
                    else:
                        plot_full = raw_full
                    unit_group = get_metric_unit_group(metric)
                    plot_is_pct = False

            vis_plot = _window(plot_full)
            if vis_plot.empty:
                vis_plot = plot_full.tail(2)

            series_items.append(
                {
                    "symbol": sym,
                    "metric": metric,
                    "color": SERIES_COLORS[color_idx % len(SERIES_COLORS)],
                    "series": plot_full,
                    "true_series": true_full,
                    "visible_series": vis_plot,
                    "cap_limit": cap_limit if was_capped else None,
                    "latest_abs": latest_abs,
                    "latest_plot": float(vis_plot.iloc[-1]),
                    "period_pct": period_pct,
                    "unit_group": unit_group,
                    "plot_is_pct": plot_is_pct,
                }
            )
            color_idx += 1

    if missing_metrics:
        st.caption(f"ℹ️ Unavailable for selected timeframe: {', '.join(missing_metrics)}")

    if not series_items:
        st.warning("No plottable data points were found for the chosen symbol(s) and metric(s) in this timeframe.")
        return

    # ==========================================
    # Interactive Horizontal Series Summary Cards
    # ==========================================
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    cards_per_row = min(len(series_items), 3)
    for row_start in range(0, len(series_items), cards_per_row):
        row_items = series_items[row_start : row_start + cards_per_row]
        card_cols = st.columns(cards_per_row)
        for j, item in enumerate(row_items):
            with card_cols[j]:
                with st.container(border=True):
                    # Top accent bar
                    st.markdown(
                        f"<div style='height:3px;background:{item['color']};border-radius:2px;margin:-6px -6px 8px -6px;'></div>",
                        unsafe_allow_html=True,
                    )
                    c_hdr, c_rm = st.columns([5.5, 1], vertical_alignment="center")
                    title_text = f"{item['symbol']} · {item['metric']}"
                    c_hdr.markdown(
                        f"<div class='sa-card-title' title='{title_text}'>"
                        f"<span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:{item['color']};margin-right:6px;'></span>"
                        f"{title_text}</div>",
                        unsafe_allow_html=True,
                    )

                    can_remove = len(series_items) > 1
                    rm_key = f"card_rm_{item['symbol']}_{item['metric']}_{row_start}_{j}"
                    if c_rm.button(
                        "×",
                        key=rm_key,
                        type="tertiary",
                        disabled=not can_remove,
                        help="Remove series from chart",
                    ):
                        if len(symbols) > 1:
                            new_syms = [s for s in symbols if s != item["symbol"]]
                            _apply_symbols_commit(new_syms, primary_ticker)
                        elif len(metrics) > 1:
                            new_mets = [m for m in metrics if m != item["metric"]]
                            _apply_metrics_commit(new_mets)
                        st.rerun()

                    # Primary value & Period % Return
                    if is_pct_mode and item["period_pct"] is not None:
                        main_val_str = f"{item['period_pct']:+.2f}%"
                        sub_str = f"Latest: {format_metric_value(item['latest_abs'], item['metric'], is_pct_normalized=False)}"
                        delta_cls = "sa-card-delta-pos" if item["period_pct"] > 0 else ("sa-card-delta-neg" if item["period_pct"] < 0 else "sa-card-delta-flat")
                        st.markdown(
                            f"<div class='sa-card-val'>{main_val_str}</div>"
                            f"<div class='{delta_cls}'>{sub_str}</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        main_val_str = format_metric_value(item["latest_abs"], item["metric"], is_pct_normalized=False)
                        pct = item["period_pct"]
                        if pct is None or pd.isna(pct):
                            delta_html = f"<div class='sa-card-delta-flat'>{active_tf}: —</div>"
                        elif pct > 0:
                            delta_html = f"<div class='sa-card-delta-pos'>▲ {pct:+.2f}% ({active_tf})</div>"
                        elif pct < 0:
                            delta_html = f"<div class='sa-card-delta-neg'>▼ {pct:+.2f}% ({active_tf})</div>"
                        else:
                            delta_html = f"<div class='sa-card-delta-flat'>0.00% ({active_tf})</div>"
                        st.markdown(
                            f"<div class='sa-card-val'>{main_val_str}</div>{delta_html}",
                            unsafe_allow_html=True,
                        )

    # ==========================================
    # Plotly Multi-Series Chart with Dual-Axis Support
    # ==========================================
    distinct_units = []
    for item in series_items:
        if item["unit_group"] not in distinct_units:
            distinct_units.append(item["unit_group"])

    use_secondary_y = (not is_pct_mode) and (len(distinct_units) == 2)
    if (not is_pct_mode) and len(distinct_units) > 2:
        st.caption(
            "💡 Tip: You are plotting metrics with 3+ different units in Absolute mode. "
            "Switch to **% Change** above to compare their trajectories on a unified scale."
        )

    if capped_notes:
        st.caption(
            f"ℹ️ Outlier cap active for visual scale: {', '.join(capped_notes)} — "
            "hover over any point to inspect the true uncapped value, or uncheck **Cap Extreme Multiples**."
        )

    fig = make_subplots(specs=[[{"secondary_y": use_secondary_y}]])

    for item in series_items:
        s = item["series"]
        ts = item["true_series"]
        cap_lim = item.get("cap_limit")
        trace_label = f"{item['symbol']} ({item['metric']})"
        if is_pct_mode and item["metric"] not in ("Price Return (%)", "Total Return (%)"):
            trace_label = f"{item['symbol']} ({item['metric']} % Chg)"

        custom_hover = []
        for plotted_v, true_v in zip(s.values, ts.values):
            txt = format_metric_value(true_v, item["metric"], is_pct_normalized=item["plot_is_pct"])
            if cap_lim is not None and pd.notna(true_v) and float(true_v) > cap_lim:
                txt = f"{txt} (capped at {cap_lim:.0f}x)"
            custom_hover.append(txt)

        on_secondary = use_secondary_y and (item["unit_group"] == distinct_units[1])

        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s.values,
                mode="lines",
                name=trace_label,
                line=dict(color=item["color"], width=2.2),
                customdata=custom_hover,
                hovertemplate=f"<b>{trace_label}</b>: %{{customdata}}<extra></extra>",
                connectgaps=True,
            ),
            secondary_y=on_secondary,
        )

    # Zero reference line when plotting % Change or Return
    if is_pct_mode or all(it["metric"] in ("Price Return (%)", "Total Return (%)") for it in series_items):
        fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.28)", line_width=1)

    # Axis Formatting — initial Y viewport framed strictly on values inside [start_date, end_date]
    # (full history is still loaded so the user can pan; fixedrange=False keeps manual vertical zoom)
    if is_pct_mode:
        y1_title = "% Change"
        y1_tickprefix, y1_ticksuffix = "", "%"
    elif len(distinct_units) > 2:
        y1_title = "Mixed Units (Switch to % Change)"
        y1_tickprefix, y1_ticksuffix = "", ""
    else:
        primary_unit = distinct_units[0]
        y1_title = get_axis_title(primary_unit, is_pct_normalized=False)
        y1_ticksuffix = "%" if primary_unit == "pct" else ("x" if primary_unit == "ratio" else "")
        y1_tickprefix = "$" if primary_unit in ("per_share", "currency_large") else ""

    def _on_secondary(it):
        return use_secondary_y and it["unit_group"] == distinct_units[1]

    y1_kwargs = dict(
        title_text=y1_title,
        tickprefix=y1_tickprefix,
        ticksuffix=y1_ticksuffix,
        fixedrange=False,
        gridcolor="rgba(255,255,255,0.08)",
        zerolinecolor="rgba(255,255,255,0.18)",
    )
    y1_range = visible_y_range([it["visible_series"] for it in series_items if not _on_secondary(it)])
    if y1_range:
        y1_kwargs["range"] = y1_range
    else:
        y1_kwargs["autorange"] = True
    fig.update_yaxes(secondary_y=False, **y1_kwargs)

    if use_secondary_y:
        sec_unit = distinct_units[1]
        y2_kwargs = dict(
            title_text=get_axis_title(sec_unit, is_pct_normalized=False),
            tickprefix="$" if sec_unit in ("per_share", "currency_large") else "",
            ticksuffix="%" if sec_unit == "pct" else ("x" if sec_unit == "ratio" else ""),
            fixedrange=False,
            showgrid=False,
        )
        y2_range = visible_y_range([it["visible_series"] for it in series_items if _on_secondary(it)])
        if y2_range:
            y2_kwargs["range"] = y2_range
        else:
            y2_kwargs["autorange"] = True
        fig.update_yaxes(secondary_y=True, **y2_kwargs)

    # Initial X viewport = selected timeframe (never beyond the latest data point -> no 2027/2028 padding).
    # The full deep history is in the figure, so dragging left pans into older data with no rerun / re-fetch.
    if intraday_compatible:
        x_range = [start_date, end_date]
        rangebreaks = [dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")]
    else:
        x_range = [start_date - pd.Timedelta(hours=12), end_date + pd.Timedelta(hours=12)]
        rangebreaks = [dict(bounds=["sat", "mon"])]

    xaxis_cfg = dict(
        range=x_range,
        showgrid=True,
        gridcolor="rgba(255,255,255,0.05)",
        rangeslider=dict(visible=False),
        rangebreaks=rangebreaks,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,22,30,0.45)",
        height=580,
        hovermode="x unified",
        dragmode="pan",
        showlegend=False,
        xaxis=xaxis_cfg,
        margin=dict(l=16, r=16, t=18, b=16),
        # Reset the viewport only when the selection changes; keep the user's pan/zoom across unrelated reruns
        uirevision=(
            f"fund-{'|'.join(symbols)}-{'|'.join(metrics)}-{active_tf}-"
            f"{st.session_state.chart_scale_mode}-{st.session_state.chart_cap_multiples}"
        ),
    )

    st.caption("🖱️ Drag to pan into older history · scroll to zoom · double-click to reset the view.")
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
