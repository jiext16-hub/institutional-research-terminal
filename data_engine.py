import streamlit as st
import yfinance as yf
import pandas as pd
import requests
import numpy as np

# Valid SEC EDGAR User-Agent in "AppName ContactEmail" format
SEC_HEADERS = {
    "User-Agent": "InstitutionalResearchTerminal analytics@researchterminal.edu",
    "Accept-Encoding": "gzip, deflate",
}

ALLOWED_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A", "6-K"}

# Curated peer mapping for instant Seeking Alpha-style related ticker suggestions
PEER_MAP = {
    "GOOGL": ["MSFT", "META", "AMZN", "AAPL", "NVDA", "NFLX", "ORCL"],
    "GOOG": ["MSFT", "META", "AMZN", "AAPL", "NVDA", "NFLX", "ORCL"],
    "MSFT": ["GOOGL", "AAPL", "AMZN", "ORCL", "CRM", "NVDA", "META"],
    "AAPL": ["MSFT", "GOOGL", "AMZN", "META", "NVDA", "QCOM", "AVGO"],
    "AMZN": ["MSFT", "GOOGL", "WMT", "BABA", "SHOP", "META", "AAPL"],
    "META": ["GOOGL", "SNAP", "PINS", "AMZN", "MSFT", "NFLX", "AAPL"],
    "NVDA": ["AMD", "INTC", "AVGO", "QCOM", "TSM", "MSFT", "GOOGL"],
    "TSLA": ["F", "GM", "TM", "RIVN", "NVDA", "AAPL", "AMZN"],
    "NFLX": ["DIS", "WBD", "PARA", "GOOGL", "AMZN", "META", "ROKU"],
    "AMD": ["NVDA", "INTC", "AVGO", "QCOM", "TSM", "TXN", "MU"],
    "JPM": ["BAC", "WFC", "C", "GS", "MS", "USB", "BLK"],
    "V": ["MA", "PYPL", "AXP", "FIS", "SQ", "COF", "DFS"],
    "MA": ["V", "PYPL", "AXP", "FIS", "SQ", "COF", "DFS"],
    "JNJ": ["PFE", "MRK", "ABBV", "LLY", "UNH", "TMO", "ABT"],
    "WMT": ["COST", "TGT", "AMZN", "KR", "HD", "LOW", "DG"],
    "XOM": ["CVX", "COP", "SLB", "EOG", "BP", "SHEL", "OXY"],
}


def get_first_valid(dfs, row_names):
    """Return the first non-null numeric value found across DataFrames and candidate row labels."""
    for df in dfs:
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            continue
        for name in row_names:
            if name in df.index:
                series = pd.to_numeric(df.loc[name], errors="coerce").dropna()
                if not series.empty:
                    val = float(series.iloc[0])
                    if not np.isnan(val):
                        return val
    return 0.0


def get_peer_suggestions(ticker):
    """Return related peer symbols for a ticker."""
    sym = (ticker or "GOOGL").strip().upper()
    if sym in PEER_MAP:
        return PEER_MAP[sym]
    return [t for t in ["MSFT", "AAPL", "GOOGL", "AMZN", "META", "NVDA", "BRK-B"] if t != sym][:7]


# ==========================================
# Caching SEC CIK Mapping
# ==========================================
@st.cache_data(ttl=86400)
def get_sec_cik_mapping():
    try:
        res = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=SEC_HEADERS,
            timeout=12,
        )
        if res.status_code != 200:
            return {}
        data = res.json()
        mapping = {}
        for item in data.values():
            t = str(item.get("ticker", "")).strip().upper()
            cik = str(item.get("cik_str", "")).strip().zfill(10)
            if t:
                mapping[t] = cik
                # Also map dot/dash variants (e.g. BRK-B <-> BRK.B)
                if "-" in t:
                    mapping[t.replace("-", ".")] = cik
                elif "." in t:
                    mapping[t.replace(".", "-")] = cik
        return mapping
    except Exception:
        return {}


@st.cache_data(ttl=86400)
def get_sec_company_facts(ticker):
    """Fetch and cache the full SEC EDGAR companyfacts JSON for a US ticker."""
    ciks = get_sec_cik_mapping()
    sym = ticker.strip().upper()
    cik = ciks.get(sym) or ciks.get(sym.replace("-", ".")) or ciks.get(sym.replace(".", "-"))
    if not cik:
        return None

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        res = requests.get(url, headers=SEC_HEADERS, timeout=15)
        if res.status_code != 200:
            return None
        return res.json()
    except Exception:
        return None


# ==========================================
# Robust SEC EDGAR XBRL Extraction Engine
# ==========================================
def _collect_tag_rows(facts_ns, tags, preferred_units=None):
    """Collect rows across candidate XBRL tags with priority ordering (handles ASC 606 transitions)."""
    all_rows = []
    for priority, tag in enumerate(tags):
        if tag not in facts_ns:
            continue
        units_dict = facts_ns[tag].get("units", {})
        if not units_dict:
            continue

        selected_unit = None
        if preferred_units:
            for u in preferred_units:
                if u in units_dict:
                    selected_unit = u
                    break
        if selected_unit is None:
            selected_unit = list(units_dict.keys())[0]

        for row in units_dict[selected_unit]:
            form = str(row.get("form", ""))
            if form and form not in ALLOWED_FORMS:
                continue
            val = row.get("val")
            end = row.get("end")
            if val is None or end is None:
                continue
            all_rows.append(
                {
                    "start": row.get("start"),
                    "end": end,
                    "val": float(val),
                    "filed": row.get("filed", "1900-01-01"),
                    "form": form,
                    "priority": priority,
                }
            )
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df = df.dropna(subset=["end", "val"])
    return df


def extract_sec_instant(facts_ns, tags, col_name, preferred_units=None, split_dates=None):
    """Extract point-in-time (Balance Sheet / Shares) quarterly series from SEC EDGAR."""
    df = _collect_tag_rows(facts_ns, tags, preferred_units=preferred_units)
    if df.empty:
        return pd.Series(dtype=float, name=col_name)

    # Instant facts have no start date (or start == end)
    if "start" in df.columns:
        df = df[df["start"].isna() | (df["start"] == df["end"].dt.strftime("%Y-%m-%d"))]
    if df.empty:
        return pd.Series(dtype=float, name=col_name)

    # Optional split adjustment based on filing date for share counts
    if split_dates:
        adj_vals = df["val"].to_numpy(dtype=float)
        filed_ts = df["filed"].to_numpy()
        for s_date, s_ratio in split_dates:
            if s_ratio and s_ratio != 1.0:
                mask = filed_ts < np.datetime64(s_date)
                adj_vals[mask] = adj_vals[mask] * s_ratio
        df = df.copy()
        df["val"] = adj_vals

    # Prefer higher-priority tag (lower priority index), then latest filing date
    df = df.sort_values(["end", "priority", "filed"], ascending=[True, False, True])
    # For same end date, keep lowest priority tag if available at same/newer filing; simplest & cleanest:
    # keep latest filed, breaking ties by tag priority
    df = df.sort_values(["end", "filed", "priority"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["end"], keep="last")
    s = df.set_index("end")["val"].sort_index()
    s.index = pd.to_datetime(s.index).tz_localize(None).astype("datetime64[ns]")
    s.name = col_name
    return s


def extract_sec_flow(facts_ns, tags, col_name, preferred_units=None):
    """
    Extract exact single-quarter and TTM flow series (Income Statement & Cash Flow).
    Handles Q1-Q3 standalone quarters, YTD 6M/9M differencing (Cash Flow), and Q4 = FY - 9M.
    """
    df = _collect_tag_rows(facts_ns, tags, preferred_units=preferred_units)
    if df.empty or "start" not in df.columns:
        return pd.Series(dtype=float, name=col_name), pd.Series(dtype=float, name=f"{col_name} (TTM)")

    df = df.dropna(subset=["start"]).copy()
    if df.empty:
        return pd.Series(dtype=float, name=col_name), pd.Series(dtype=float, name=f"{col_name} (TTM)")

    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df = df.dropna(subset=["start"])
    df["days"] = (df["end"] - df["start"]).dt.days

    # Deduplicate each (start, end) period: latest filed wins, tie-break by tag priority
    df = df.sort_values(["start", "end", "filed", "priority"], ascending=[True, True, True, False])
    df = df.drop_duplicates(subset=["start", "end"], keep="last")

    # Classify durations
    q_df = df[(df["days"] >= 60) & (df["days"] <= 115)].copy()
    y6_df = df[(df["days"] >= 150) & (df["days"] <= 205)].copy()
    y9_df = df[(df["days"] >= 240) & (df["days"] <= 295)].copy()
    fy_df = df[(df["days"] >= 330) & (df["days"] <= 395)].copy()

    # Store quarters keyed by end_date -> (start_date, val)
    quarters = {}
    for _, r in q_df.iterrows():
        quarters[r["end"]] = (r["start"], r["val"])

    def find_by_same_start(frame_df, target_start, max_end):
        if frame_df.empty:
            return None
        diff = (frame_df["start"] - target_start).abs().dt.days
        cand = frame_df[(diff <= 7) & (frame_df["end"] < max_end)]
        if cand.empty:
            return None
        return cand.sort_values("end").iloc[-1]

    # 1. Derive Q2 from 6M YTD - Q1 (essential for Cash Flow statements)
    for _, r in y6_df.iterrows():
        if r["end"] in quarters:
            continue
        q1 = find_by_same_start(q_df, r["start"], r["end"])
        if q1 is not None:
            quarters[r["end"]] = (q1["end"] + pd.Timedelta(days=1), r["val"] - q1["val"])

    # 2. Derive Q3 from 9M YTD - 6M YTD (or 9M - Q1 - Q2)
    for _, r in y9_df.iterrows():
        if r["end"] in quarters:
            continue
        y6 = find_by_same_start(y6_df, r["start"], r["end"])
        if y6 is not None:
            quarters[r["end"]] = (y6["end"] + pd.Timedelta(days=1), r["val"] - y6["val"])
        else:
            # Try subtracting two quarters inside [start, end)
            sub_q = [
                (e, v) for e, (s, v) in quarters.items()
                if s >= r["start"] - pd.Timedelta(days=7) and e < r["end"] - pd.Timedelta(days=20)
            ]
            if len(sub_q) == 2:
                quarters[r["end"]] = (max(x[0] for x in sub_q) + pd.Timedelta(days=1), r["val"] - sum(x[1] for x in sub_q))

    # 3. Derive Q4 from FY - 9M YTD (or FY - Q1 - Q2 - Q3)
    fy_series = pd.Series(dtype=float)
    if not fy_df.empty:
        fy_clean = fy_df.sort_values(["end", "filed"]).drop_duplicates(subset=["end"], keep="last")
        fy_series = fy_clean.set_index("end")["val"].sort_index()
        fy_series.index = pd.to_datetime(fy_series.index).tz_localize(None).astype("datetime64[ns]")

        for _, r in fy_clean.iterrows():
            if r["end"] in quarters:
                continue
            y9 = find_by_same_start(y9_df, r["start"], r["end"])
            if y9 is not None:
                quarters[r["end"]] = (y9["end"] + pd.Timedelta(days=1), r["val"] - y9["val"])
            else:
                sub_q = [
                    (e, v) for e, (s, v) in quarters.items()
                    if s >= r["start"] - pd.Timedelta(days=7) and e < r["end"] - pd.Timedelta(days=20)
                ]
                if len(sub_q) == 3:
                    quarters[r["end"]] = (max(x[0] for x in sub_q) + pd.Timedelta(days=1), r["val"] - sum(x[1] for x in sub_q))

    # Build quarterly Series
    if quarters:
        s_q = pd.Series({k: v[1] for k, v in quarters.items()}, name=col_name).sort_index()
        s_q.index = pd.to_datetime(s_q.index).tz_localize(None).astype("datetime64[ns]")
        # Collapse near-duplicate quarter-end dates within 10 days (52/53-week fiscal calendars)
        if len(s_q) > 1:
            keep_mask = [True]
            dates = s_q.index.to_list()
            for i in range(1, len(dates)):
                if (dates[i] - dates[i - 1]).days < 25:
                    keep_mask[-1] = False
                keep_mask.append(True)
            s_q = s_q[keep_mask]
    else:
        s_q = pd.Series(dtype=float, name=col_name)

    # Compute exact Rolling TTM from 4 consecutive quarters (spanning ~300-420 days)
    ttm_dict = {}
    if len(s_q) >= 4:
        q_dates = s_q.index.to_list()
        q_vals = s_q.to_numpy(dtype=float)
        for i in range(3, len(q_dates)):
            span = (q_dates[i] - q_dates[i - 3]).days
            # 4 quarters from Q1 end to Q4 end spans ~270 days (3 intervals of ~90d)
            if 230 <= span <= 330:
                ttm_dict[q_dates[i]] = float(np.sum(q_vals[i - 3 : i + 1]))

    # Anchor/supplement TTM with exact FY values where available
    if not fy_series.empty:
        for dt, val in fy_series.items():
            # Only overwrite/add if no close TTM point or to anchor fiscal year-end exactly
            ttm_dict[dt] = float(val)

    if ttm_dict:
        s_ttm = pd.Series(ttm_dict, name=f"{col_name} (TTM)").sort_index()
        s_ttm.index = pd.to_datetime(s_ttm.index).tz_localize(None).astype("datetime64[ns]")
    else:
        s_ttm = pd.Series(dtype=float, name=f"{col_name} (TTM)")

    return s_q, s_ttm


def fetch_sec_edgar_fundamentals(ticker, split_dates=None):
    """Fetch comprehensive 10Y+ quarterly & TTM fundamentals from SEC EDGAR."""
    raw = get_sec_company_facts(ticker)
    if not raw:
        return None

    usg = raw.get("facts", {}).get("us-gaap", {})
    dei = raw.get("facts", {}).get("dei", {})
    if not usg:
        return None

    series_list = []

    # --- Flow Metrics (Quarterly + TTM) ---
    flow_specs = [
        (
            "Total Revenue",
            [
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
                "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax",
                "SalesRevenueGoodsNet",
            ],
        ),
        (
            "Cost of Revenue",
            [
                "CostOfRevenue",
                "CostOfGoodsAndServicesSold",
                "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
                "CostOfGoodsSold",
            ],
        ),
        ("Gross Profit", ["GrossProfit"]),
        ("Operating Income", ["OperatingIncomeLoss"]),
        ("Net Income", ["NetIncomeLoss", "ProfitLoss"]),
        (
            "R&D Expense",
            [
                "ResearchAndDevelopmentExpense",
                "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
            ],
        ),
        (
            "D&A",
            [
                "DepreciationDepletionAndAmortization",
                "DepreciationAndAmortization",
                "Depreciation",
            ],
        ),
        (
            "Operating Cash Flow",
            [
                "NetCashProvidedByUsedInOperatingActivities",
                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
                "NetCashProvidedByOperatingActivities",
            ],
        ),
        (
            "Capital Expenditure",
            [
                "PaymentsToAcquirePropertyPlantAndEquipment",
                "PaymentsForPropertyPlantAndEquipment",
                "PaymentsToAcquireProductiveAssets",
                "CapitalExpendituresIncurredButNotYetPaid",
            ],
        ),
        (
            "Dividends Paid",
            [
                "PaymentsOfDividendsCommonStock",
                "PaymentsOfDividends",
                "PaymentsOfOrdinaryDividends",
            ],
        ),
        (
            "Share Buybacks",
            [
                "PaymentsForRepurchaseOfCommonStock",
                "PaymentsForRepurchaseOfEquity",
            ],
        ),
    ]

    extracted_q = {}
    extracted_ttm = {}
    for name, tags in flow_specs:
        s_q, s_ttm = extract_sec_flow(usg, tags, name, preferred_units=["USD"])
        if not s_q.empty:
            extracted_q[name] = s_q
            series_list.append(s_q)
        if not s_ttm.empty:
            extracted_ttm[name] = s_ttm
            series_list.append(s_ttm)

    # Derive Gross Profit = Total Revenue - Cost of Revenue when GrossProfit is not tagged (e.g., GOOGL)
    if "Gross Profit" not in extracted_ttm and "Total Revenue" in extracted_ttm and "Cost of Revenue" in extracted_ttm:
        gp_ttm = (extracted_ttm["Total Revenue"] - extracted_ttm["Cost of Revenue"]).dropna()
        gp_ttm.name = "Gross Profit (TTM)"
        if not gp_ttm.empty:
            extracted_ttm["Gross Profit"] = gp_ttm
            series_list.append(gp_ttm)
    if "Gross Profit" not in extracted_q and "Total Revenue" in extracted_q and "Cost of Revenue" in extracted_q:
        gp_q = (extracted_q["Total Revenue"] - extracted_q["Cost of Revenue"]).dropna()
        gp_q.name = "Gross Profit"
        if not gp_q.empty:
            extracted_q["Gross Profit"] = gp_q
            series_list.append(gp_q)

    # Derive EBITDA = Operating Income + D&A
    if "Operating Income" in extracted_ttm:
        if "D&A" in extracted_ttm:
            da_aligned = extracted_ttm["D&A"].reindex(extracted_ttm["Operating Income"].index, method="ffill")
            ebitda_ttm = (extracted_ttm["Operating Income"] + da_aligned.fillna(0)).dropna()
        else:
            ebitda_ttm = extracted_ttm["Operating Income"].copy()
        ebitda_ttm.name = "EBITDA (TTM)"
        if not ebitda_ttm.empty:
            extracted_ttm["EBITDA"] = ebitda_ttm
            series_list.append(ebitda_ttm)

    # Derive Free Cash Flow = Operating Cash Flow - |CapEx|
    if "Operating Cash Flow" in extracted_ttm and "Capital Expenditure" in extracted_ttm:
        capex_aligned = extracted_ttm["Capital Expenditure"].reindex(
            extracted_ttm["Operating Cash Flow"].index, method="nearest", tolerance=pd.Timedelta(days=15)
        )
        fcf_ttm = (extracted_ttm["Operating Cash Flow"] - capex_aligned.abs()).dropna()
        fcf_ttm.name = "Free Cash Flow (TTM)"
        if not fcf_ttm.empty:
            extracted_ttm["Free Cash Flow"] = fcf_ttm
            series_list.append(fcf_ttm)

    if "Operating Cash Flow" in extracted_q and "Capital Expenditure" in extracted_q:
        capex_q_aligned = extracted_q["Capital Expenditure"].reindex(
            extracted_q["Operating Cash Flow"].index, method="nearest", tolerance=pd.Timedelta(days=15)
        )
        fcf_q = (extracted_q["Operating Cash Flow"] - capex_q_aligned.abs()).dropna()
        fcf_q.name = "Free Cash Flow"
        if not fcf_q.empty:
            extracted_q["Free Cash Flow"] = fcf_q
            series_list.append(fcf_q)

    # --- Instant / Balance Sheet Metrics ---
    instant_specs = [
        ("Total Assets", ["Assets"]),
        ("Current Assets", ["AssetsCurrent"]),
        ("Total Liabilities", ["Liabilities"]),
        ("Current Liabilities", ["LiabilitiesCurrent"]),
        (
            "Stockholders Equity",
            [
                "StockholdersEquity",
                "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            ],
        ),
        (
            "Long Term Debt",
            [
                "LongTermDebtNoncurrent",
                "LongTermDebt",
                "LongTermDebtAndCapitalLeaseObligations",
                "LongTermNotesPayable",
            ],
        ),
        (
            "Short Term Debt",
            [
                "ShortTermBorrowings",
                "LongTermDebtCurrent",
                "DebtCurrent",
                "CommercialPaper",
            ],
        ),
        (
            "Cash & Short-Term Investments",
            [
                "CashCashEquivalentsAndShortTermInvestments",
                "CashAndCashEquivalentsAtCarryingValue",
                "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
            ],
        ),
        (
            "Cash & Equivalents",
            [
                "CashAndCashEquivalentsAtCarryingValue",
                "CashCashEquivalentsAndShortTermInvestments",
            ],
        ),
    ]

    extracted_inst = {}
    for name, tags in instant_specs:
        s_inst = extract_sec_instant(usg, tags, name, preferred_units=["USD"])
        if not s_inst.empty:
            extracted_inst[name] = s_inst
            series_list.append(s_inst)

    # Compute Total Debt = Long Term Debt + Short Term Debt (fallback cleanly)
    if "Long Term Debt" in extracted_inst or "Short Term Debt" in extracted_inst:
        idx_debt = (
            extracted_inst.get("Long Term Debt", pd.Series(dtype=float)).index
            .union(extracted_inst.get("Short Term Debt", pd.Series(dtype=float)).index)
        )
        lt = extracted_inst["Long Term Debt"].reindex(idx_debt).ffill().fillna(0) if "Long Term Debt" in extracted_inst else 0
        st_d = extracted_inst["Short Term Debt"].reindex(idx_debt).ffill().fillna(0) if "Short Term Debt" in extracted_inst else 0
        total_debt = (lt + st_d).rename("Total Debt")
        if not total_debt.empty:
            series_list.append(total_debt)

    # Extract split-adjusted Consolidated Diluted Shares Outstanding (handles multi-class stocks like GOOGL/META)
    def _extract_diluted_shares():
        df_sh = _collect_tag_rows(
            usg,
            ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"],
            preferred_units=["shares"],
        )
        if not df_sh.empty:
            if split_dates:
                adj = df_sh["val"].to_numpy(dtype=float)
                filed_ts = df_sh["filed"].to_numpy()
                for s_date, s_ratio in split_dates:
                    if s_ratio and s_ratio != 1.0:
                        mask = filed_ts < np.datetime64(s_date)
                        adj[mask] = adj[mask] * s_ratio
                df_sh = df_sh.copy()
                df_sh["val"] = adj
            df_sh = df_sh.sort_values(["end", "filed", "priority"], ascending=[True, True, False])
            df_sh = df_sh.drop_duplicates(subset=["end"], keep="last")
            s = df_sh.set_index("end")["val"].sort_index()
            s.index = pd.to_datetime(s.index).tz_localize(None).astype("datetime64[ns]")
            s.name = "SEC Shares"
            return s
        return pd.Series(dtype=float, name="SEC Shares")

    shares_s = _extract_diluted_shares()
    if shares_s.empty:
        shares_s = extract_sec_instant(
            dei,
            ["EntityCommonStockSharesOutstanding"],
            "SEC Shares",
            preferred_units=["shares"],
            split_dates=split_dates,
        )
    if shares_s.empty:
        shares_s = extract_sec_instant(
            usg,
            ["CommonStockSharesOutstanding"],
            "SEC Shares",
            preferred_units=["shares"],
            split_dates=split_dates,
        )
    if not shares_s.empty:
        series_list.append(shares_s)

    if not series_list:
        return None

    df_q = pd.concat(series_list, axis=1).sort_index()
    df_q = df_q.loc[:, ~df_q.columns.duplicated()]
    df_q.index = pd.to_datetime(df_q.index).tz_localize(None).astype("datetime64[ns]")

    # Forward fill sparsely aligned quarter dates (e.g., DEI shares reported a few weeks after quarter-end)
    df_q = df_q.ffill()

    # Compute YoY Growth Rates (%) on clean quarterly/TTM snapshots (shift by ~365 days via merge_asof)
    growth_targets = [
        ("Total Revenue (TTM)", "Revenue Growth YoY (%)"),
        ("Gross Profit (TTM)", "Gross Profit Growth YoY (%)"),
        ("Operating Income (TTM)", "Operating Income Growth YoY (%)"),
        ("Net Income (TTM)", "Net Income Growth YoY (%)"),
        ("Free Cash Flow (TTM)", "FCF Growth YoY (%)"),
    ]
    for src_col, dst_col in growth_targets:
        if src_col in df_q.columns:
            s = df_q[src_col].dropna()
            if len(s) >= 2:
                s_df = s.reset_index()
                s_df.columns = ["date", "val"]
                prior_df = s_df.copy()
                prior_df["date"] = prior_df["date"] + pd.DateOffset(years=1)
                prior_df.columns = ["date", "prior_val"]
                merged = pd.merge_asof(
                    s_df.sort_values("date"),
                    prior_df.sort_values("date"),
                    on="date",
                    direction="nearest",
                    tolerance=pd.Timedelta(days=45),
                )
                valid_prior = merged["prior_val"].where(merged["prior_val"].abs() > 0)
                growth = ((merged["val"] - valid_prior) / valid_prior.abs()) * 100.0
                g_series = pd.Series(growth.values, index=merged["date"], name=dst_col).dropna()
                df_q[dst_col] = g_series.reindex(df_q.index).ffill()

    return df_q


# ==========================================
# Charting Data Compilers
# ==========================================
@st.cache_data(ttl=3600)
def get_technical_chart_data(ticker):
    df = yf.Ticker(ticker).history(period="10y", interval="1d", auto_adjust=False)
    if df.empty:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize().astype("datetime64[ns]")
    df = df[df.index <= pd.Timestamp.today().normalize()]
    df.dropna(subset=["Close"], inplace=True)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]

    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    std_20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["SMA_20"] + 2 * std_20
    df["BB_Lower"] = df["SMA_20"] - 2 * std_20

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["Signal"]
    return df


@st.cache_data(ttl=300)
def get_intraday_price_data(ticker, timeframe="1D"):
    """Fetch intraday price bars for 1D (5m) and 5D (15m) timeframes."""
    sym = ticker.strip().upper()
    try:
        stock = yf.Ticker(sym)
        if timeframe == "1D":
            df = stock.history(period="5d", interval="5m", auto_adjust=False)
            if df.empty:
                return None
            df.index = pd.to_datetime(df.index).tz_localize(None)
            last_day = df.index.normalize().max()
            df = df[df.index.normalize() == last_day].copy()
        else:
            df = stock.history(period="5d", interval="15m", auto_adjust=False)
            if df.empty:
                return None
            df.index = pd.to_datetime(df.index).tz_localize(None)
        if df.empty:
            return None
        df = df.dropna(subset=["Close"]).sort_index()
        df["Price"] = df["Close"]
        df["Price Return (%)"] = (df["Close"] / df["Close"].iloc[0] - 1.0) * 100.0
        df["Total Return (%)"] = df["Price Return (%)"]
        return df
    except Exception:
        return None


@st.cache_data(ttl=3600)
def get_fundamental_chart_data(ticker):
    """
    Build a daily 10Y time-series DataFrame combining Yahoo Finance market history
    and SEC EDGAR 10Y fundamental history (with yfinance quarterly fallback).
    """
    sym = ticker.strip().upper()
    stock = yf.Ticker(sym)
    df_price = stock.history(period="10y", interval="1d", auto_adjust=False)
    if df_price.empty:
        return None

    df_price.index = pd.to_datetime(df_price.index).tz_localize(None).normalize().astype("datetime64[ns]")
    df_price = df_price[df_price.index <= pd.Timestamp.today().normalize()]
    df_price = df_price.dropna(subset=["Close"]).sort_index()
    df_price = df_price.loc[~df_price.index.duplicated(keep="last")].copy()

    # Extract split dates for SEC share-count adjustment
    split_dates = []
    if "Stock Splits" in df_price.columns:
        sp = df_price[df_price["Stock Splits"] > 0]["Stock Splits"]
        split_dates = [(dt, float(ratio)) for dt, ratio in sp.items()]

    # Always populate market / performance / dividend series first
    df_price["Price"] = df_price["Close"]
    df_price["Price Return (%)"] = (df_price["Close"] / df_price["Close"].iloc[0] - 1.0) * 100.0
    if "Adj Close" in df_price.columns and df_price["Adj Close"].notna().any():
        adj_base = df_price["Adj Close"].dropna().iloc[0]
        df_price["Total Return (%)"] = (df_price["Adj Close"] / adj_base - 1.0) * 100.0
    else:
        df_price["Total Return (%)"] = df_price["Price Return (%)"]

    df_price["50-Day SMA"] = df_price["Close"].rolling(50, min_periods=10).mean()
    df_price["200-Day SMA"] = df_price["Close"].rolling(200, min_periods=20).mean()

    if "Dividends" in df_price.columns:
        div_ttm = df_price["Dividends"].fillna(0.0).rolling("365D").sum()
        df_price["Annual Dividend Per Share (TTM)"] = div_ttm
        df_price["Dividend Yield (TTM %)"] = (div_ttm / df_price["Close"].replace(0, np.nan)) * 100.0
    else:
        df_price["Annual Dividend Per Share (TTM)"] = 0.0
        df_price["Dividend Yield (TTM %)"] = 0.0

    # Safe info fetch
    try:
        info = stock.info or {}
    except Exception:
        info = {}

    last_close = float(df_price["Close"].iloc[-1])
    mcap_info = float(info.get("marketCap") or 0)
    implied_sh = float(info.get("impliedSharesOutstanding") or 0)
    if implied_sh > 0:
        current_shares = implied_sh
    elif mcap_info > 0 and last_close > 0:
        current_shares = mcap_info / last_close
    else:
        current_shares = float(info.get("sharesOutstanding") or 1.0)
    if current_shares <= 0:
        current_shares = 1.0

    # 1. Primary Source: SEC EDGAR 10Y+ Fundamentals
    df_q = fetch_sec_edgar_fundamentals(sym, split_dates=split_dates)

    # 2. Fallback to yfinance quarterly statements if SEC fails or Non-US ticker
    if df_q is None or df_q.empty:
        try:
            q_fin = stock.quarterly_financials.T if stock.quarterly_financials is not None else pd.DataFrame()
            q_bs = stock.quarterly_balance_sheet.T if stock.quarterly_balance_sheet is not None else pd.DataFrame()
            q_cf = stock.quarterly_cashflow.T if stock.quarterly_cashflow is not None else pd.DataFrame()
            df_q = pd.concat([q_fin, q_bs, q_cf], axis=1)
            if not df_q.empty:
                df_q.index = pd.to_datetime(df_q.index).tz_localize(None).astype("datetime64[ns]")
                df_q = df_q.sort_index().loc[:, ~df_q.columns.duplicated()]
                rename_map = {
                    "Stockholders Equity": "Stockholders Equity",
                    "Common Stock Equity": "Stockholders Equity",
                    "Cash Cash Equivalents And Short Term Investments": "Cash & Short-Term Investments",
                    "Cash And Cash Equivalents": "Cash & Equivalents",
                }
                df_q.rename(columns={k: v for k, v in rename_map.items() if k in df_q.columns}, inplace=True)
                for col in [
                    "Total Revenue",
                    "Gross Profit",
                    "Operating Income",
                    "EBITDA",
                    "Net Income",
                    "Operating Cash Flow",
                    "Capital Expenditure",
                ]:
                    if col in df_q.columns:
                        df_q[f"{col} (TTM)"] = pd.to_numeric(df_q[col], errors="coerce").rolling(4, min_periods=4).sum()
                if "Operating Cash Flow (TTM)" in df_q.columns and "Capital Expenditure (TTM)" in df_q.columns:
                    df_q["Free Cash Flow (TTM)"] = df_q["Operating Cash Flow (TTM)"] - df_q["Capital Expenditure (TTM)"].abs()
        except Exception:
            df_q = None

    if df_q is not None and not df_q.empty:
        df_q = df_q.sort_index()
        df_q = df_q.loc[:, ~df_q.columns.duplicated()]
        df_q.index = pd.to_datetime(df_q.index).tz_localize(None).astype("datetime64[ns]")
        df_q = df_q.dropna(how="all")

        # Ensure clean merge_asof with identical datetime64[ns] index dtype
        df_price = pd.merge_asof(
            df_price.sort_index(),
            df_q.sort_index(),
            left_index=True,
            right_index=True,
            direction="backward",
        )
        fundamental_cols = [c for c in df_q.columns if c in df_price.columns]
        df_price[fundamental_cols] = df_price[fundamental_cols].ffill()

    # Build clean split-adjusted Shares Outstanding series
    # Use current_shares anchored cleanly; if SEC Shares is close in magnitude (within 0.3x - 3x of current_shares),
    # use historical SEC Shares to capture share buybacks/dilution accurately (e.g., MSFT/AAPL),
    # otherwise fall back to current_shares (e.g., multi-class shares like GOOGL where DEI only reports Class A+B+C inconsistently).
    use_sec_shares = False
    if "SEC Shares" in df_price.columns and df_price["SEC Shares"].notna().any():
        last_sec_sh = float(df_price["SEC Shares"].dropna().iloc[-1])
        if 0.65 * current_shares <= last_sec_sh <= 1.5 * current_shares:
            use_sec_shares = True

    if use_sec_shares:
        # Scale smoothly so latest value aligns closely and drop outliers
        shares_series = df_price["SEC Shares"].ffill().bfill()
        median_sh = shares_series.median()
        shares_series = shares_series.where((shares_series > 0.25 * median_sh) & (shares_series < 4.0 * median_sh)).ffill().bfill()
        df_price["Diluted Shares Outstanding"] = shares_series.fillna(current_shares)
    else:
        df_price["Diluted Shares Outstanding"] = current_shares

    # Net Share Count Change YoY (%)
    sh_prev = df_price["Diluted Shares Outstanding"].shift(252)
    df_price["Net Share Count Change YoY (%)"] = (
        (df_price["Diluted Shares Outstanding"] - sh_prev) / sh_prev.replace(0, np.nan)
    ) * 100.0

    # Valuation Core
    df_price["Market Cap"] = df_price["Close"] * df_price["Diluted Shares Outstanding"]

    cash_col = (
        "Cash & Short-Term Investments"
        if "Cash & Short-Term Investments" in df_price.columns
        else ("Cash & Equivalents" if "Cash & Equivalents" in df_price.columns else None)
    )
    if "Total Debt" in df_price.columns and cash_col:
        df_price["Net Debt"] = df_price["Total Debt"].fillna(0) - df_price[cash_col].fillna(0)
        df_price["Enterprise Value"] = df_price["Market Cap"] + df_price["Net Debt"]
    elif "Total Debt" in df_price.columns:
        df_price["Net Debt"] = df_price["Total Debt"]
        df_price["Enterprise Value"] = df_price["Market Cap"] + df_price["Total Debt"].fillna(0)
    else:
        df_price["Enterprise Value"] = df_price["Market Cap"]

    # Quarterly alias columns for UI clarity
    if "Total Revenue" in df_price.columns:
        df_price["Total Revenue (Quarterly)"] = df_price["Total Revenue"]
    if "Operating Cash Flow" in df_price.columns:
        df_price["Operating Cash Flow (Quarterly)"] = df_price["Operating Cash Flow"]
    if "Free Cash Flow" in df_price.columns:
        df_price["Free Cash Flow (Quarterly)"] = df_price["Free Cash Flow"]
    if "Capital Expenditure (TTM)" in df_price.columns:
        df_price["Capital Expenditure (TTM)"] = df_price["Capital Expenditure (TTM)"].abs()

    # Per-Share & Earnings Metrics
    shares_safe = df_price["Diluted Shares Outstanding"].replace(0, np.nan)
    if "Net Income (TTM)" in df_price.columns:
        df_price["EPS Diluted (TTM)"] = df_price["Net Income (TTM)"] / shares_safe
        eps_prev = df_price["EPS Diluted (TTM)"].shift(252)
        df_price["EPS Growth YoY (%)"] = (
            (df_price["EPS Diluted (TTM)"] - eps_prev) / eps_prev.abs().replace(0, np.nan)
        ) * 100.0
        df_price.loc[df_price["EPS Growth YoY (%)"].abs() > 500, "EPS Growth YoY (%)"] = np.nan

        df_price["P/E (TTM)"] = df_price["Market Cap"] / df_price["Net Income (TTM)"].replace(0, np.nan)
        df_price.loc[(df_price["P/E (TTM)"] > 500) | (df_price["P/E (TTM)"] < 0), "P/E (TTM)"] = np.nan
        df_price["Earnings Yield (%)"] = (df_price["Net Income (TTM)"] / df_price["Market Cap"].replace(0, np.nan)) * 100.0

    if "Net Income" in df_price.columns:
        df_price["EPS Diluted (Quarterly)"] = df_price["Net Income"] / shares_safe

    if "Total Revenue (TTM)" in df_price.columns:
        rev_safe = df_price["Total Revenue (TTM)"].replace(0, np.nan)
        df_price["Revenue Per Share (TTM)"] = df_price["Total Revenue (TTM)"] / shares_safe
        df_price["P/S (TTM)"] = df_price["Market Cap"] / rev_safe
        df_price.loc[(df_price["P/S (TTM)"] > 200) | (df_price["P/S (TTM)"] < 0), "P/S (TTM)"] = np.nan
        df_price["EV / Revenue (TTM)"] = df_price["Enterprise Value"] / rev_safe
        df_price.loc[(df_price["EV / Revenue (TTM)"] > 200) | (df_price["EV / Revenue (TTM)"] < 0), "EV / Revenue (TTM)"] = np.nan

        if "Gross Profit (TTM)" in df_price.columns:
            df_price["Gross Margin (%)"] = (df_price["Gross Profit (TTM)"] / rev_safe) * 100.0
        if "Operating Income (TTM)" in df_price.columns:
            df_price["Operating Margin (%)"] = (df_price["Operating Income (TTM)"] / rev_safe) * 100.0
        if "EBITDA (TTM)" in df_price.columns:
            df_price["EBITDA Margin (%)"] = (df_price["EBITDA (TTM)"] / rev_safe) * 100.0
        if "Net Income (TTM)" in df_price.columns:
            df_price["Net Margin (%)"] = (df_price["Net Income (TTM)"] / rev_safe) * 100.0
        if "Free Cash Flow (TTM)" in df_price.columns:
            df_price["FCF Margin (%)"] = (df_price["Free Cash Flow (TTM)"] / rev_safe) * 100.0

    if "EBITDA (TTM)" in df_price.columns:
        ebitda_safe = df_price["EBITDA (TTM)"].replace(0, np.nan)
        df_price["EV / EBITDA (TTM)"] = df_price["Enterprise Value"] / ebitda_safe
        df_price.loc[(df_price["EV / EBITDA (TTM)"] > 300) | (df_price["EV / EBITDA (TTM)"] < 0), "EV / EBITDA (TTM)"] = np.nan
        if "Net Debt" in df_price.columns:
            df_price["Net Debt / EBITDA"] = df_price["Net Debt"] / ebitda_safe

    if "Free Cash Flow (TTM)" in df_price.columns:
        fcf_safe = df_price["Free Cash Flow (TTM)"].replace(0, np.nan)
        df_price["FCF Per Share (TTM)"] = df_price["Free Cash Flow (TTM)"] / shares_safe
        df_price["Price / Free Cash Flow"] = df_price["Market Cap"] / fcf_safe
        df_price.loc[(df_price["Price / Free Cash Flow"] > 500) | (df_price["Price / Free Cash Flow"] < 0), "Price / Free Cash Flow"] = np.nan
        df_price["FCF Yield (%)"] = (df_price["Free Cash Flow (TTM)"] / df_price["Market Cap"].replace(0, np.nan)) * 100.0

    if "Stockholders Equity" in df_price.columns:
        eq_safe = df_price["Stockholders Equity"].replace(0, np.nan)
        df_price["Book Value Per Share"] = df_price["Stockholders Equity"] / shares_safe
        df_price["P/B"] = df_price["Market Cap"] / eq_safe
        df_price.loc[(df_price["P/B"] > 200) | (df_price["P/B"] < 0), "P/B"] = np.nan
        if "Net Income (TTM)" in df_price.columns:
            df_price["ROE (%)"] = (df_price["Net Income (TTM)"] / eq_safe) * 100.0
        if "Total Debt" in df_price.columns:
            df_price["Debt to Equity"] = df_price["Total Debt"] / eq_safe
        if "Operating Income (TTM)" in df_price.columns:
            invested_cap = df_price["Stockholders Equity"] + df_price.get("Total Debt", 0) - (df_price[cash_col] if cash_col else 0)
            df_price["ROIC (%)"] = (df_price["Operating Income (TTM)"] * 0.79 / invested_cap.replace(0, np.nan)) * 100.0
            df_price.loc[df_price["ROIC (%)"].abs() > 250, "ROIC (%)"] = np.nan

    if "Total Assets" in df_price.columns:
        assets_safe = df_price["Total Assets"].replace(0, np.nan)
        if "Net Income (TTM)" in df_price.columns:
            df_price["ROA (%)"] = (df_price["Net Income (TTM)"] / assets_safe) * 100.0
        if "Total Debt" in df_price.columns:
            df_price["Debt to Assets (%)"] = (df_price["Total Debt"] / assets_safe) * 100.0

    if cash_col:
        df_price["Cash Per Share"] = df_price[cash_col] / shares_safe

    if "Current Assets" in df_price.columns and "Current Liabilities" in df_price.columns:
        df_price["Current Ratio"] = df_price["Current Assets"] / df_price["Current Liabilities"].replace(0, np.nan)

    # Dividends & Ownership Yields
    if "Dividends Paid (TTM)" in df_price.columns:
        df_price["Dividends Paid (TTM)"] = df_price["Dividends Paid (TTM)"].abs()
        if "Net Income (TTM)" in df_price.columns:
            df_price["Dividend Payout Ratio (%)"] = (
                df_price["Dividends Paid (TTM)"] / df_price["Net Income (TTM)"].replace(0, np.nan)
            ) * 100.0
            df_price.loc[
                (df_price["Dividend Payout Ratio (%)"] < 0) | (df_price["Dividend Payout Ratio (%)"] > 300),
                "Dividend Payout Ratio (%)",
            ] = np.nan
    elif "EPS Diluted (TTM)" in df_price.columns:
        df_price["Dividend Payout Ratio (%)"] = (
            df_price["Annual Dividend Per Share (TTM)"] / df_price["EPS Diluted (TTM)"].replace(0, np.nan)
        ) * 100.0

    if "Share Buybacks (TTM)" in df_price.columns:
        df_price["Share Buybacks (TTM)"] = df_price["Share Buybacks (TTM)"].abs()
        df_price["Buyback Yield (%)"] = (
            df_price["Share Buybacks (TTM)"] / df_price["Market Cap"].replace(0, np.nan)
        ) * 100.0
        div_paid = df_price["Dividends Paid (TTM)"] if "Dividends Paid (TTM)" in df_price.columns else 0.0
        df_price["Shareholder Yield (%)"] = (
            (df_price["Share Buybacks (TTM)"] + div_paid) / df_price["Market Cap"].replace(0, np.nan)
        ) * 100.0

    return df_price


# ==========================================
# Sidebar / Company Summary Data Fetchers
# ==========================================
def fetch_yfinance_fallback(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        bs, qbs = stock.balance_sheet, stock.quarterly_balance_sheet
        fin, qfin = stock.financials, stock.quarterly_financials
        cf, qcf = stock.cashflow, stock.quarterly_cashflow

        price = float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose") or 0.0)
        if price == 0.0:
            hist = stock.history(period="5d")
            if not hist.empty:
                price = float(hist["Close"].iloc[-1])

        mcap_yf = float(info.get("marketCap") or 0.0)
        implied_sh = float(info.get("impliedSharesOutstanding") or 0.0)
        if implied_sh > 0:
            shares = implied_sh
        elif mcap_yf > 0 and price > 0:
            shares = mcap_yf / price
        else:
            shares = float(info.get("sharesOutstanding") or 1.0)
        if shares == 0:
            shares = 1.0

        total_rev = info.get("totalRevenue")
        if not total_rev:
            total_rev = get_first_valid([fin, qfin], ["Total Revenue", "Operating Revenue"])
        total_rev = float(total_rev or 0.0)

        profit_margin = float(info.get("profitMargins") or 0.0)
        net_income = info.get("netIncomeToCommon")
        if net_income is None:
            net_income = total_rev * profit_margin if total_rev > 0 else 0.0
        if not net_income and total_rev > 0:
            net_income = get_first_valid([fin, qfin], ["Net Income"])
        net_income = float(net_income or 0.0)

        fcf = info.get("freeCashflow")
        if fcf is None or pd.isna(fcf) or fcf == 0:
            fcf = get_first_valid([cf, qcf], ["Free Cash Flow"])
        if pd.isna(fcf) or fcf == 0:
            op_cash = get_first_valid([cf, qcf], ["Operating Cash Flow", "Total Cash From Operating Activities"])
            cap_ex = get_first_valid([cf, qcf], ["Capital Expenditure"])
            fcf = op_cash - abs(cap_ex) if op_cash != 0 else 0.0
        fcf = float(fcf or 0.0)

        total_debt = float(info.get("totalDebt") or get_first_valid([bs, qbs], ["Total Debt"]) or 0.0)
        total_cash = float(info.get("totalCash") or get_first_valid([bs, qbs], ["Cash And Cash Equivalents", "Total Cash"]) or 0.0)

        return {
            "Status": "✅ SEC EDGAR + yfinance",
            "Ticker": ticker,
            "Company_Name": info.get("shortName") or info.get("longName") or ticker,
            "Price": price,
            "52W_High": float(info.get("fiftyTwoWeekHigh") or price),
            "52W_Low": float(info.get("fiftyTwoWeekLow") or price),
            "Shares": shares,
            "Market_Cap": float(info.get("marketCap") or price * shares),
            "Enterprise_Value": float(info.get("enterpriseValue") or info.get("marketCap") or 0.0),
            "Beta": float(info.get("beta") or 1.0),
            "Trailing_PE": float(info.get("trailingPE") or 0.0),
            "Forward_PE": float(info.get("forwardPE") or 0.0),
            "PB": float(info.get("priceToBook") or 0.0),
            "Book_Value_Per_Share": float(info.get("bookValue") or 0.0),
            "Forward_EPS": float(info.get("forwardEps") or info.get("trailingEps") or 0.0),
            "Total_Revenue": total_rev,
            "Net_Income": net_income,
            "EBITDA": float(info.get("ebitda") or get_first_valid([fin, qfin], ["EBITDA", "Normalized EBITDA"]) or 0.0),
            "FCF": fcf,
            "Total_Assets": get_first_valid([bs, qbs], ["Total Assets"]),
            "Total_Liabilities": get_first_valid([bs, qbs], ["Total Liabilities Net Minority Interest", "Total Liabilities"]),
            "Cash": total_cash,
            "Net_Debt": total_debt - total_cash,
            "Dividend_Rate": float(info.get("dividendRate") or info.get("trailingAnnualDividendRate") or 0.0),
            "Payout_Ratio": float(info.get("payoutRatio") or 0.0),
            "Target_Mean": float(info.get("targetMeanPrice") or 0.0),
            "Target_Low": float(info.get("targetLowPrice") or 0.0),
            "Target_High": float(info.get("targetHighPrice") or 0.0),
        }
    except Exception as e:
        return {"Status": f"❌ Data Error: {str(e)}", "Ticker": ticker, "Price": 0.0, "Market_Cap": 0.0}


def fetch_fmp_data(ticker, api_key):
    try:
        prof = requests.get(f"https://financialmodelingprep.com/api/v3/profile/{ticker}?apikey={api_key}", timeout=10).json()
        quote = requests.get(f"https://financialmodelingprep.com/api/v3/quote/{ticker}?apikey={api_key}", timeout=10).json()
        inc = requests.get(f"https://financialmodelingprep.com/api/v3/income-statement/{ticker}?limit=1&apikey={api_key}", timeout=10).json()
        bs = requests.get(f"https://financialmodelingprep.com/api/v3/balance-sheet-statement/{ticker}?limit=1&apikey={api_key}", timeout=10).json()
        cf = requests.get(f"https://financialmodelingprep.com/api/v3/cash-flow-statement/{ticker}?limit=1&apikey={api_key}", timeout=10).json()

        if all(isinstance(x, list) and len(x) > 0 for x in [prof, quote, inc, bs, cf]):
            p, q, i, b, c = prof[0], quote[0], inc[0], bs[0], cf[0]
            price = p.get("price", 0.0)
            shares = q.get("sharesOutstanding", 1.0)
            if shares == 0:
                shares = 1.0

            return {
                "Status": "✅ FMP API",
                "Ticker": ticker,
                "Company_Name": p.get("companyName", ticker),
                "Price": price,
                "52W_High": q.get("yearHigh", price),
                "52W_Low": q.get("yearLow", price),
                "Shares": shares,
                "Market_Cap": p.get("mktCap", price * shares),
                "Enterprise_Value": p.get("mktCap", 0) + b.get("totalDebt", 0) - b.get("cashAndCashEquivalents", 0),
                "Beta": p.get("beta", 1.0),
                "Trailing_PE": q.get("pe", 0.0),
                "Forward_PE": price / i.get("eps", 1.0) if i.get("eps", 0) > 0 else 0,
                "PB": price / (b.get("totalStockholdersEquity", 1) / shares) if b.get("totalStockholdersEquity", 0) > 0 else 0,
                "Book_Value_Per_Share": b.get("totalStockholdersEquity", 0) / shares,
                "Forward_EPS": i.get("eps", 0.0),
                "Total_Revenue": i.get("revenue", 0.0),
                "Net_Income": i.get("netIncome", 0.0),
                "EBITDA": i.get("ebitda", 0.0),
                "FCF": c.get("freeCashFlow", 0.0),
                "Total_Assets": b.get("totalAssets", 0.0),
                "Total_Liabilities": b.get("totalLiabilities", 0.0),
                "Cash": b.get("cashAndCashEquivalents", 0.0),
                "Net_Debt": b.get("netDebt", 0.0),
                "Dividend_Rate": p.get("lastDiv", 0.0),
                "Payout_Ratio": (p.get("lastDiv", 0.0) * shares) / i.get("netIncome", 1) if i.get("netIncome", 0) > 0 else 0,
                "Target_Mean": 0.0,
                "Target_Low": 0.0,
                "Target_High": 0.0,
            }
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600)
def get_company_data(ticker, api_key):
    if not ticker:
        return None
    data = fetch_fmp_data(ticker, api_key) if api_key else fetch_yfinance_fallback(ticker)
    if not data:
        data = fetch_yfinance_fallback(ticker)

    if data and "✅ FMP" in data["Status"] and data.get("Target_Mean", 0) == 0:
        yf_backup = fetch_yfinance_fallback(ticker)
        data["Target_Mean"] = yf_backup.get("Target_Mean", 0)
        data["Target_Low"] = yf_backup.get("Target_Low", 0)
        data["Target_High"] = yf_backup.get("Target_High", 0)
        data["Payout_Ratio"] = yf_backup.get("Payout_Ratio", data.get("Payout_Ratio", 0))
    return data
