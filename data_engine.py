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
# Caching SEC CIK Mapping (Never Cache Failures)
# ==========================================
@st.cache_data(ttl=86400)
def _fetch_sec_cik_mapping_cached():
    last_err = None
    for _ in range(2):
        try:
            res = requests.get(
                "https://www.sec.gov/files/company_tickers.json",
                headers=SEC_HEADERS,
                timeout=20,
            )
            if res.status_code == 200:
                data = res.json()
                mapping = {}
                for item in data.values():
                    t = str(item.get("ticker", "")).strip().upper()
                    cik = str(item.get("cik_str", "")).strip().zfill(10)
                    if t:
                        mapping[t] = cik
                        if "-" in t:
                            mapping[t.replace("-", ".")] = cik
                        elif "." in t:
                            mapping[t.replace(".", "-")] = cik
                if mapping:
                    return mapping
            last_err = RuntimeError(f"SEC CIK HTTP {res.status_code}")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"SEC CIK fetch failed: {last_err}")


def get_sec_cik_mapping():
    try:
        return _fetch_sec_cik_mapping_cached()
    except Exception:
        return {}


@st.cache_data(ttl=86400)
def _fetch_sec_company_facts_cached(cik):
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    last_err = None
    for _ in range(2):
        try:
            res = requests.get(url, headers=SEC_HEADERS, timeout=25)
            if res.status_code == 200:
                payload = res.json()
                if payload and payload.get("facts"):
                    return payload
            last_err = RuntimeError(f"SEC facts HTTP {res.status_code}")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"SEC companyfacts fetch failed for CIK {cik}: {last_err}")


def get_sec_company_facts(ticker):
    """Fetch and cache the full SEC EDGAR companyfacts JSON for a US ticker without caching transient failures."""
    ciks = get_sec_cik_mapping()
    sym = ticker.strip().upper()
    cik = ciks.get(sym) or ciks.get(sym.replace("-", ".")) or ciks.get(sym.replace(".", "-"))
    if not cik:
        return None
    try:
        return _fetch_sec_company_facts_cached(cik)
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
    df["val"] = pd.to_numeric(df["val"], errors="coerce").astype("float64")
    df = df.dropna(subset=["end", "val"]).copy()
    return df


def _apply_split_adjustments(df, split_dates):
    """Apply stock split ratios safely to pre-split SEC share rows (pandas 2.x & 3.x CoW-safe)."""
    if df.empty or not split_dates:
        return df
    df = df.copy()
    adj = pd.to_numeric(df["val"], errors="coerce").astype("float64").copy()
    filed = pd.to_datetime(df["filed"], errors="coerce").dt.tz_localize(None).astype("datetime64[ns]")
    for s_date, s_ratio in split_dates:
        ratio = float(s_ratio) if s_ratio is not None else 1.0
        if ratio > 0 and ratio != 1.0:
            s_ts = pd.Timestamp(s_date)
            if s_ts.tzinfo is not None:
                s_ts = s_ts.tz_localize(None)
            mask = (filed.notna() & (filed < s_ts)).reindex(adj.index, fill_value=False)
            if mask.any():
                adj.loc[mask] = adj.loc[mask] * ratio
    df["val"] = adj.astype("float64")
    return df


def extract_sec_instant(facts_ns, tags, col_name, preferred_units=None, split_dates=None):
    """Extract point-in-time (Balance Sheet / Shares) quarterly series from SEC EDGAR."""
    df = _collect_tag_rows(facts_ns, tags, preferred_units=preferred_units)
    if df.empty:
        return pd.Series(dtype="float64", name=col_name)

    # Instant facts have no start date (or start == end)
    if "start" in df.columns:
        df = df[df["start"].isna() | (df["start"] == df["end"].dt.strftime("%Y-%m-%d"))].copy()
    if df.empty:
        return pd.Series(dtype="float64", name=col_name)

    # Optional split adjustment based on filing date for share counts
    df = _apply_split_adjustments(df, split_dates)

    # Keep latest filed per end date, breaking ties by tag priority
    df = df.sort_values(["end", "filed", "priority"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["end"], keep="last")
    s = df.set_index("end")["val"].astype("float64").sort_index()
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
        s_q = pd.Series({k: float(v[1]) for k, v in quarters.items()}, dtype="float64", name=col_name).sort_index()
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
        s_q = pd.Series(dtype="float64", name=col_name)

    # Compute exact Rolling TTM from 4 consecutive quarters (spanning ~300-420 days)
    ttm_dict = {}
    if len(s_q) >= 4:
        q_dates = s_q.index.to_list()
        q_vals = s_q.to_numpy(dtype="float64", copy=True)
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
        s_ttm = pd.Series(ttm_dict, dtype="float64", name=f"{col_name} (TTM)").sort_index()
        s_ttm.index = pd.to_datetime(s_ttm.index).tz_localize(None).astype("datetime64[ns]")
    else:
        s_ttm = pd.Series(dtype="float64", name=f"{col_name} (TTM)")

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
            df_sh = df_sh[df_sh["val"] > 100_000].copy()
            if df_sh.empty:
                return pd.Series(dtype="float64", name="SEC Shares")
            df_sh = _apply_split_adjustments(df_sh, split_dates)
            df_sh = df_sh.sort_values(["end", "filed", "priority"], ascending=[True, True, False])
            df_sh = df_sh.drop_duplicates(subset=["end"], keep="last")
            s = df_sh.set_index("end")["val"].astype("float64").sort_index()
            s.index = pd.to_datetime(s.index).tz_localize(None).astype("datetime64[ns]")
            s.name = "SEC Shares"
            return s
        return pd.Series(dtype="float64", name="SEC Shares")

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
    # Last-resort SEC diluted shares: |Net Income (TTM) / EPS Diluted (TTM)|
    if shares_s.empty and "Net Income" in extracted_ttm:
        _, eps_ttm = extract_sec_flow(
            usg,
            ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
            "SEC EPS",
            preferred_units=["USD/shares"],
        )
        if not eps_ttm.empty:
            ni_aligned = extracted_ttm["Net Income"].reindex(eps_ttm.index, method="nearest", tolerance=pd.Timedelta(days=15))
            implied = (ni_aligned.abs() / eps_ttm.abs().replace(0, np.nan)).dropna()
            implied = implied[implied > 100_000]
            if not implied.empty:
                shares_s = implied.astype("float64").rename("SEC Shares")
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
            s = pd.to_numeric(df_q[src_col], errors="coerce").astype("float64").dropna()
            if len(s) >= 2:
                s_df = s.reset_index()
                s_df.columns = ["date", "val"]
                s_df["date"] = pd.to_datetime(s_df["date"]).astype("datetime64[ns]")
                prior_df = s_df.copy()
                prior_df["date"] = pd.to_datetime(prior_df["date"] + pd.DateOffset(years=1)).astype("datetime64[ns]")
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
                g_series = pd.Series(growth.to_numpy(dtype="float64"), index=merged["date"], name=dst_col).dropna()
                df_q[dst_col] = g_series.reindex(df_q.index).ffill()

    return df_q


# ==========================================
# Charting Data Compilers
# ==========================================
# Deep history = 10Y max viewport + ~1Y indicator lookback so SMA 200 / MACD / RSI / YoY / TTM
# metrics have zero warm-up NaN gaps even at the far-left edge of the 10Y view.
DEEP_HISTORY_YEARS = 11


@st.cache_data(ttl=3600, show_spinner=False)
def get_deep_daily_history(ticker):
    """
    Single deep daily OHLCV fetch per ticker (cache keyed by ticker ONLY, never by timeframe).
    Shared by the Technical Chart and the Fundamental Chart so switching 1M / 6M / YTD / 1Y / 5Y / 10Y
    (or switching tabs) never triggers a redundant API call.
    """
    sym = (ticker or "").strip().upper()
    if not sym:
        return None
    stock = yf.Ticker(sym)
    start = (pd.Timestamp.today().normalize() - pd.DateOffset(years=DEEP_HISTORY_YEARS)).strftime("%Y-%m-%d")
    df = pd.DataFrame()
    for kwargs in ({"start": start}, {"period": "max"}, {"period": "10y"}):
        try:
            df = stock.history(interval="1d", auto_adjust=False, **kwargs)
        except Exception:
            df = pd.DataFrame()
        if df is not None and not df.empty:
            break
    if df is None or df.empty:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize().astype("datetime64[ns]")
    df = df[df.index <= pd.Timestamp.today().normalize()]
    df = df.dropna(subset=["Close"]).sort_index()
    df = df[~df.index.duplicated(keep="last")].copy()
    # Bound payload if the 'max' fallback was used
    cutoff = pd.Timestamp.today().normalize() - pd.DateOffset(years=DEEP_HISTORY_YEARS)
    df = df[df.index >= cutoff].copy()
    return df if not df.empty else None


@st.cache_data(ttl=3600, show_spinner=False)
def get_technical_chart_data(ticker):
    """Full deep-history OHLCV + indicators (computed on the full series BEFORE any viewport filtering)."""
    df = get_deep_daily_history(ticker)
    if df is None or df.empty:
        return None
    df = df.copy()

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


@st.cache_data(ttl=300, show_spinner=False)
def get_intraday_history(ticker):
    """
    Single 5-session 5-minute intraday fetch per ticker (cache keyed by ticker ONLY).
    Serves both 1D and 5D: the chart sets the initial viewport and the user can pan across all 5 sessions.
    """
    sym = (ticker or "").strip().upper()
    if not sym:
        return None
    try:
        df = yf.Ticker(sym).history(period="5d", interval="5m", auto_adjust=False)
        if df is None or df.empty:
            return None
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.dropna(subset=["Close"]).sort_index()
        df = df[~df.index.duplicated(keep="last")].copy()
        if df.empty:
            return None
        df["Price"] = df["Close"]
        df["Price Return (%)"] = (df["Close"] / df["Close"].iloc[0] - 1.0) * 100.0
        df["Total Return (%)"] = df["Price Return (%)"]
        return df
    except Exception:
        return None


def get_intraday_price_data(ticker, timeframe="1D"):
    """Backward-compatible wrapper: returns the cached 5-session intraday history (sliced to last session for 1D)."""
    df = get_intraday_history(ticker)
    if df is None or df.empty:
        return None
    if timeframe == "1D":
        last_day = df.index.normalize().max()
        df = df[df.index.normalize() == last_day].copy()
    return df if not df.empty else None


@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_chart_data(ticker):
    """
    Build a deep daily time-series DataFrame (10Y viewport + 1Y lookback) combining Yahoo Finance market
    history and SEC EDGAR fundamental history (with yfinance quarterly fallback). Cache keyed by ticker only.
    """
    sym = ticker.strip().upper()
    stock = yf.Ticker(sym)
    df_price = get_deep_daily_history(sym)
    if df_price is None or df_price.empty:
        return None
    df_price = df_price.copy()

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

    # Safe info + fast_info fetch (yfinance ticker.info may be rate-limited on cloud IPs)
    try:
        info = stock.info or {}
        if not isinstance(info, dict):
            info = {}
    except Exception:
        info = {}

    last_close = float(df_price["Close"].iloc[-1])
    current_shares = get_reliable_shares_outstanding(
        sym,
        stock=stock,
        info=info,
        price=last_close,
        split_dates=split_dates,
        allow_sec=False,
    )
    has_yf_shares = current_shares > 100_000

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
    # When yfinance info is rate-limited (has_yf_shares=False), always trust SEC EDGAR shares.
    # Otherwise, use historical SEC Shares when consistent with yfinance consolidated shares.
    use_sec_shares = False
    if "SEC Shares" in df_price.columns and df_price["SEC Shares"].notna().any():
        last_sec_sh = float(df_price["SEC Shares"].dropna().iloc[-1])
        if last_sec_sh > 1000 and (
            (not has_yf_shares) or (0.65 * current_shares <= last_sec_sh <= 1.5 * current_shares)
        ):
            use_sec_shares = True

    if use_sec_shares:
        shares_series = pd.to_numeric(df_price["SEC Shares"], errors="coerce").astype("float64").ffill().bfill()
        median_sh = shares_series.median()
        if pd.notna(median_sh) and median_sh > 0:
            shares_series = shares_series.where(
                (shares_series > 0.25 * median_sh) & (shares_series < 4.0 * median_sh)
            ).ffill().bfill()
        fallback_sh = current_shares if has_yf_shares else float(shares_series.dropna().iloc[-1])
        df_price["Diluted Shares Outstanding"] = shares_series.fillna(fallback_sh)
    else:
        df_price["Diluted Shares Outstanding"] = float(current_shares if current_shares > 0 else 1.0)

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
def _safe_float(val, default=0.0):
    try:
        if val is None or pd.isna(val):
            return default
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _sec_latest_value(df_sec, col_names):
    """Return latest finite non-null float64 value across candidate columns in SEC EDGAR DataFrame."""
    if df_sec is None or df_sec.empty:
        return 0.0
    for col in col_names:
        if col in df_sec.columns:
            s = pd.to_numeric(df_sec[col], errors="coerce").dropna()
            if not s.empty:
                val = float(s.iloc[-1])
                if np.isfinite(val):
                    return val
    return 0.0


def _read_fast_info(stock):
    """Safely extract key metrics from yfinance fast_info across yfinance 0.2.x & 1.x key names."""
    out = {}
    try:
        fi = stock.fast_info
        if fi is None:
            return out
        key_aliases = {
            "lastPrice": ("last_price", "lastPrice", "regularMarketPrice"),
            "marketCap": ("market_cap", "marketCap"),
            "shares": ("shares",),
            "yearHigh": ("year_high", "yearHigh"),
            "yearLow": ("year_low", "yearLow"),
        }
        for canonical, aliases in key_aliases.items():
            for alias in aliases:
                try:
                    val = fi.get(alias) if hasattr(fi, "get") else getattr(fi, alias, None)
                except Exception:
                    try:
                        val = fi[alias]
                    except Exception:
                        val = None
                fval = _safe_float(val)
                if fval > 0:
                    out[canonical] = fval
                    break
    except Exception:
        pass
    return out


def get_reliable_shares_outstanding(
    ticker,
    stock=None,
    info=None,
    fast=None,
    fin_dfs=None,
    bs_dfs=None,
    df_sec=None,
    price=0.0,
    split_dates=None,
    allow_sec=True,
):
    """
    Single rock-solid helper to resolve actual raw Shares Outstanding (> 100,000, never in millions/thousands,
    never silently 0 or 1 when yfinance.info is rate-limited on cloud IPs).
    Order:
      1. yfinance info (impliedSharesOutstanding -> marketCap/price -> sharesOutstanding)
      2. yfinance fast_info (shares -> marketCap/price)
      3. yfinance financial statements (Diluted Average Shares / Ordinary Shares Number / Share Issued)
      4. SEC EDGAR latest split-adjusted diluted/common shares (actual raw shares)
    """
    sym = (ticker or "").strip().upper()
    if not sym:
        return 0.0

    # 1. yfinance info
    if info is None and stock is not None:
        try:
            info = stock.info or {}
        except Exception:
            info = {}
    if isinstance(info, dict) and info:
        imp_sh = _safe_float(info.get("impliedSharesOutstanding"))
        if imp_sh > 100_000:
            return imp_sh
        mcap_i = _safe_float(info.get("marketCap"))
        px = _safe_float(price) or _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        if mcap_i > 0 and px > 0 and (mcap_i / px) > 100_000:
            return mcap_i / px
        sh_i = _safe_float(info.get("sharesOutstanding"))
        if sh_i > 100_000:
            return sh_i

    # 2. yfinance fast_info
    if fast is None:
        if stock is None:
            try:
                stock = yf.Ticker(sym)
            except Exception:
                stock = None
        fast = _read_fast_info(stock) if stock is not None else {}
    if isinstance(fast, dict) and fast:
        fi_sh = _safe_float(fast.get("shares"))
        if fi_sh > 100_000:
            return fi_sh
        fi_mcap = _safe_float(fast.get("marketCap"))
        px = _safe_float(price) or _safe_float(fast.get("lastPrice"))
        if fi_mcap > 0 and px > 0 and (fi_mcap / px) > 100_000:
            return fi_mcap / px

    # 3. yfinance financial statements
    stmt_dfs = []
    if fin_dfs:
        stmt_dfs.extend(fin_dfs)
    if bs_dfs:
        stmt_dfs.extend(bs_dfs)
    if stmt_dfs:
        stmt_sh = _safe_float(
            get_first_valid(
                stmt_dfs,
                [
                    "Diluted Average Shares",
                    "Basic Average Shares",
                    "Ordinary Shares Number",
                    "Share Issued",
                ],
            )
        )
        if stmt_sh > 100_000:
            return stmt_sh

    # 4. SEC EDGAR latest consolidated diluted/common shares (actual raw shares)
    if allow_sec:
        if df_sec is None:
            df_sec = fetch_sec_edgar_fundamentals(sym, split_dates=split_dates)
        sec_sh = _sec_latest_value(df_sec, ["SEC Shares"])
        if sec_sh > 100_000:
            return sec_sh

    return 0.0


def fetch_yfinance_fallback(ticker):
    try:
        sym = ticker.strip().upper()
        stock = yf.Ticker(sym)

        # Safely pull yfinance info (frequently rate-limited on shared cloud IPs)
        try:
            info = stock.info or {}
            if not isinstance(info, dict):
                info = {}
        except Exception:
            info = {}

        # Safely pull fast_info as lightweight backup
        fast = _read_fast_info(stock)

        # Safely pull financial statements
        def _safe_attr(obj, attr):
            try:
                return getattr(obj, attr)
            except Exception:
                return pd.DataFrame()

        bs, qbs = _safe_attr(stock, "balance_sheet"), _safe_attr(stock, "quarterly_balance_sheet")
        fin, qfin = _safe_attr(stock, "financials"), _safe_attr(stock, "quarterly_financials")
        cf, qcf = _safe_attr(stock, "cashflow"), _safe_attr(stock, "quarterly_cashflow")

        # Price & 52W Range (fallback to 1Y price history when info is rate-limited)
        price = _safe_float(
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose")
            or fast.get("lastPrice")
        )
        high_52w = _safe_float(info.get("fiftyTwoWeekHigh") or fast.get("yearHigh"))
        low_52w = _safe_float(info.get("fiftyTwoWeekLow") or fast.get("yearLow"))

        hist_1y = pd.DataFrame()
        split_dates_1y = []
        if price <= 0 or high_52w <= 0 or low_52w <= 0:
            try:
                hist_deep = get_deep_daily_history(sym)
                if hist_deep is not None and not hist_deep.empty:
                    cutoff_1y = hist_deep.index.max() - pd.DateOffset(years=1)
                    hist_1y = hist_deep[hist_deep.index >= cutoff_1y]
                    if price <= 0:
                        price = _safe_float(hist_1y["Close"].dropna().iloc[-1])
                    if high_52w <= 0 and "High" in hist_1y.columns:
                        high_52w = _safe_float(hist_1y["High"].max())
                    if low_52w <= 0 and "Low" in hist_1y.columns:
                        low_52w = _safe_float(hist_1y["Low"].min())
                    if "Stock Splits" in hist_deep.columns:
                        sp = hist_deep[hist_deep["Stock Splits"] > 0]["Stock Splits"]
                        split_dates_1y = [(dt, float(ratio)) for dt, ratio in sp.items()]
            except Exception:
                hist_1y = pd.DataFrame()

        if high_52w <= 0:
            high_52w = price
        if low_52w <= 0:
            low_52w = price

        # Initial yfinance values
        mcap = _safe_float(info.get("marketCap") or fast.get("marketCap"))
        ev = _safe_float(info.get("enterpriseValue"))
        trailing_pe = _safe_float(info.get("trailingPE"))
        forward_pe = _safe_float(info.get("forwardPE"))
        pb = _safe_float(info.get("priceToBook"))
        bvps = _safe_float(info.get("bookValue"))
        forward_eps = _safe_float(info.get("forwardEps") or info.get("trailingEps"))

        shares = get_reliable_shares_outstanding(
            sym,
            stock=stock,
            info=info,
            fast=fast,
            fin_dfs=[qfin, fin],
            bs_dfs=[qbs, bs],
            price=price,
            split_dates=split_dates_1y,
            allow_sec=False,
        )

        total_rev = _safe_float(info.get("totalRevenue"))
        if total_rev <= 0:
            total_rev = _safe_float(get_first_valid([fin, qfin], ["Total Revenue", "Operating Revenue"]))

        profit_margin = _safe_float(info.get("profitMargins"))
        net_income = _safe_float(info.get("netIncomeToCommon"))
        if net_income == 0 and total_rev > 0 and profit_margin != 0:
            net_income = total_rev * profit_margin
        if net_income == 0:
            net_income = _safe_float(get_first_valid([fin, qfin], ["Net Income"]))

        ebitda = _safe_float(info.get("ebitda"))
        if ebitda == 0:
            ebitda = _safe_float(get_first_valid([fin, qfin], ["EBITDA", "Normalized EBITDA"]))

        fcf = _safe_float(info.get("freeCashflow"))
        if fcf == 0:
            fcf = _safe_float(get_first_valid([cf, qcf], ["Free Cash Flow"]))
        if fcf == 0:
            op_cash = _safe_float(get_first_valid([cf, qcf], ["Operating Cash Flow", "Total Cash From Operating Activities"]))
            cap_ex = _safe_float(get_first_valid([cf, qcf], ["Capital Expenditure"]))
            if op_cash != 0:
                fcf = op_cash - abs(cap_ex)

        total_assets = _safe_float(get_first_valid([bs, qbs], ["Total Assets"]))
        total_liabilities = _safe_float(
            get_first_valid([bs, qbs], ["Total Liabilities Net Minority Interest", "Total Liabilities"])
        )
        stockholders_equity = _safe_float(
            get_first_valid([bs, qbs], ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
        )
        total_debt = _safe_float(info.get("totalDebt") or get_first_valid([bs, qbs], ["Total Debt"]))
        total_cash = _safe_float(
            info.get("totalCash")
            or get_first_valid(
                [bs, qbs],
                ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Total Cash"],
            )
        )
        div_rate = _safe_float(info.get("dividendRate") or info.get("trailingAnnualDividendRate"))
        payout_ratio = _safe_float(info.get("payoutRatio"))

        # ==============================================================
        # SEC EDGAR Automatic Fallback (handles rate-limited cloud IPs)
        # ==============================================================
        needs_sec_fallback = any(
            v <= 0
            for v in [mcap, ev, trailing_pe, pb, shares, total_rev, ebitda, total_assets, stockholders_equity, bvps, forward_eps]
        ) or (net_income == 0) or (fcf == 0)

        used_sec_valuation = False
        if needs_sec_fallback:
            df_sec = fetch_sec_edgar_fundamentals(sym, split_dates=split_dates_1y)
            if df_sec is not None and not df_sec.empty:
                sec_shares = get_reliable_shares_outstanding(sym, df_sec=df_sec, allow_sec=True)
                sec_rev = _sec_latest_value(df_sec, ["Total Revenue (TTM)"])
                sec_ni = _sec_latest_value(df_sec, ["Net Income (TTM)"])
                sec_ebitda = _sec_latest_value(df_sec, ["EBITDA (TTM)"])
                sec_fcf = _sec_latest_value(df_sec, ["Free Cash Flow (TTM)"])
                sec_assets = _sec_latest_value(df_sec, ["Total Assets"])
                sec_liab = _sec_latest_value(df_sec, ["Total Liabilities"])
                sec_equity = _sec_latest_value(df_sec, ["Stockholders Equity"])
                sec_debt = _sec_latest_value(df_sec, ["Total Debt", "Long Term Debt"])
                sec_cash = _sec_latest_value(df_sec, ["Cash & Short-Term Investments", "Cash & Equivalents"])
                sec_div_paid = abs(_sec_latest_value(df_sec, ["Dividends Paid (TTM)"]))

                if shares <= 100_000 and sec_shares > 100_000:
                    shares = sec_shares
                    used_sec_valuation = True
                if total_rev <= 0 and sec_rev > 0:
                    total_rev = sec_rev
                if net_income == 0 and sec_ni != 0:
                    net_income = sec_ni
                if ebitda == 0 and sec_ebitda != 0:
                    ebitda = sec_ebitda
                if fcf == 0 and sec_fcf != 0:
                    fcf = sec_fcf
                if total_assets <= 0 and sec_assets > 0:
                    total_assets = sec_assets
                if total_liabilities <= 0 and sec_liab > 0:
                    total_liabilities = sec_liab
                if stockholders_equity <= 0 and sec_equity > 0:
                    stockholders_equity = sec_equity
                if total_debt <= 0 and sec_debt > 0:
                    total_debt = sec_debt
                if total_cash <= 0 and sec_cash > 0:
                    total_cash = sec_cash
                if div_rate <= 0 and sec_div_paid > 0 and shares > 100_000:
                    div_rate = sec_div_paid / shares
                if payout_ratio <= 0 and sec_div_paid > 0 and net_income > 0:
                    payout_ratio = sec_div_paid / net_income

        # Final valuation computations whenever yfinance returned 0 / None / N/A
        if mcap <= 0 and price > 0 and shares > 100_000:
            mcap = price * shares
            used_sec_valuation = True

        net_debt = total_debt - total_cash

        if ev <= 0 and mcap > 0:
            ev = mcap + total_debt - total_cash
            used_sec_valuation = True

        if trailing_pe <= 0 and mcap > 0 and net_income > 0:
            trailing_pe = mcap / net_income
            used_sec_valuation = True

        if bvps <= 0 and stockholders_equity > 0 and shares > 100_000:
            bvps = stockholders_equity / shares

        if pb <= 0 and mcap > 0 and stockholders_equity > 0:
            pb = mcap / stockholders_equity
            used_sec_valuation = True

        if forward_eps <= 0 and net_income > 0 and shares > 100_000:
            forward_eps = net_income / shares

        if forward_pe <= 0 and price > 0 and forward_eps > 0:
            forward_pe = price / forward_eps

        if div_rate <= 0 and not hist_1y.empty and "Dividends" in hist_1y.columns:
            div_rate = _safe_float(hist_1y["Dividends"].fillna(0.0).sum())

        status_label = "✅ SEC EDGAR + yfinance" if not used_sec_valuation else "✅ SEC EDGAR Valuation + yfinance Price"

        return {
            "Status": status_label,
            "Ticker": sym,
            "Company_Name": info.get("shortName") or info.get("longName") or sym,
            "Price": price,
            "52W_High": high_52w,
            "52W_Low": low_52w,
            "Shares": shares,
            "Market_Cap": mcap,
            "Enterprise_Value": ev,
            "Beta": _safe_float(info.get("beta"), default=1.0),
            "Trailing_PE": trailing_pe,
            "Forward_PE": forward_pe,
            "PB": pb,
            "Book_Value_Per_Share": bvps,
            "Forward_EPS": forward_eps,
            "Total_Revenue": total_rev,
            "Net_Income": net_income,
            "EBITDA": ebitda,
            "FCF": fcf,
            "Total_Assets": total_assets,
            "Total_Liabilities": total_liabilities,
            "Stockholders_Equity": stockholders_equity,
            "Cash": total_cash,
            "Net_Debt": net_debt,
            "Dividend_Rate": div_rate,
            "Payout_Ratio": payout_ratio,
            "Target_Mean": _safe_float(info.get("targetMeanPrice")),
            "Target_Low": _safe_float(info.get("targetLowPrice")),
            "Target_High": _safe_float(info.get("targetHighPrice")),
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
