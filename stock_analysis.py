import math
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
router = APIRouter()



def _clean(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj

def safe_json(data):
    return JSONResponse(content=_clean(data))


def _ticker(symbol: str) -> yf.Ticker:
    return yf.Ticker(symbol.upper())

def _safe(df, row, col=None):
    try:
        v = df.loc[row, col] if col is not None else df.loc[row].iloc[0]
        return None if pd.isna(v) else float(v)
    except Exception:
        return None

def _find_row(df: pd.DataFrame, candidates: list):
    for c in candidates:
        if c in df.index:
            return c
    return None

def _ratio(num, den):
    if num is None or den is None or den == 0:
        return None
    r = num / den
    return None if (math.isnan(r) or math.isinf(r)) else round(r, 4)

def _pct(val):
    if val is None:
        return None
    return None if (math.isnan(val) or math.isinf(val)) else round(val * 100, 2)

def _safe_div(a, b):
    if a is None or b is None or b == 0:
        return None
    r = a / b
    return None if (math.isnan(r) or math.isinf(r)) else r

def serialize(df: pd.DataFrame) -> dict:
    out = {}
    for col in df.columns:
        label = str(col)[:10]
        out[label] = {}
        for row in df.index:
            val = df.loc[row, col]
            if pd.isna(val):
                out[label][row] = None
            elif isinstance(val, (int, float, np.integer, np.floating)):
                v = float(val)
                out[label][row] = None if (math.isnan(v) or math.isinf(v)) else round(v, 4)
            else:
                out[label][row] = str(val)
    return out

def _statements(symbol: str):
    """Fetch fin/bs/cf with one auto-retry on crumb expiry."""
    for attempt in range(2):
        try:
            t   = _ticker(symbol)
            fin = t.financials
            bs  = t.balancesheet
            cf  = t.cashflow
            if fin is not None and not fin.empty:
                return fin, bs, cf
        except Exception:
            if attempt == 1:
                raise
    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()



@router.get("/info")
def get_stock_info(symbol: str):
    try:
        info = _ticker(symbol).info
        keys = [
            "longName", "sector", "industry", "country",
            "marketCap", "currentPrice", "trailingPE",
            "dividendYield", "beta", "fiftyTwoWeekHigh",
            "fiftyTwoWeekLow", "longBusinessSummary",
        ]
        return safe_json({k: info.get(k) for k in keys})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/financials")
def get_financials(symbol: str):
    try:
        fin, bs, cf = _statements(symbol)
        return safe_json({
            "symbol":           symbol.upper(),
            "income_statement": serialize(fin) if not fin.empty else {},
            "balance_sheet":    serialize(bs)  if not bs.empty  else {},
            "cash_flow":        serialize(cf)  if not cf.empty  else {},
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/buffett-ratios")
def get_buffett_ratios(symbol: str):
    try:
        fin, bs, cf = _statements(symbol)

        if fin is None or fin.empty:
            raise ValueError("Financial statements unavailable — Yahoo may be rate-limiting. Try again.")

        eps_vals = []
        for col in fin.columns:
            try:
                eps_vals.append(_safe(fin, "Basic EPS", col))
            except Exception:
                eps_vals.append(None)

        results = []
        for i, col in enumerate(fin.columns):
            gp   = _safe(fin, _find_row(fin, ["Gross Profit"]) or "Gross Profit", col)
            rev  = _safe(fin, _find_row(fin, ["Total Revenue", "Revenue"]) or "Total Revenue", col)
            sga  = _safe(fin, _find_row(fin, ["Selling General And Administration", "Selling General Administrative"]) or "Selling General And Administration", col)
            rnd  = _safe(fin, _find_row(fin, ["Research And Development", "Research And Development Expenses"]) or "Research And Development", col)
            dep  = _safe(fin, _find_row(fin, ["Reconciled Depreciation", "Depreciation And Amortization"]) or "Reconciled Depreciation", col)
            iexp = _safe(fin, _find_row(fin, ["Interest Expense", "Interest Expense Non Operating"]) or "Interest Expense", col)
            oinc = _safe(fin, _find_row(fin, ["Operating Income"]) or "Operating Income", col)
            tax  = _safe(fin, _find_row(fin, ["Tax Provision"]) or "Tax Provision", col)
            pre  = _safe(fin, _find_row(fin, ["Pretax Income"]) or "Pretax Income", col)
            ni   = _safe(fin, _find_row(fin, ["Net Income"]) or "Net Income", col)

            bs_col         = bs.columns[i] if not bs.empty and i < len(bs.columns) else (bs.columns[0] if not bs.empty else None)
            cash           = _safe(bs, "Cash And Cash Equivalents", bs_col)                                                     if bs_col else None
            curr_debt      = _safe(bs, "Current Debt", bs_col)                                                                  if bs_col else None
            total_debt     = _safe(bs, _find_row(bs, ["Total Debt"]) or "Total Debt", bs_col)                                   if bs_col else None
            total_assets   = _safe(bs, "Total Assets", bs_col)                                                                  if bs_col else None
            pref_stock     = _safe(bs, _find_row(bs, ["Preferred Stock"]) or "Preferred Stock", bs_col)                         if bs_col else None
            treasury_stock = _safe(bs, _find_row(bs, ["Treasury Stock"]) or "Treasury Stock", bs_col)                          if bs_col else None

            cf_col = cf.columns[i] if not cf.empty and i < len(cf.columns) else (cf.columns[0] if not cf.empty else None)
            capex  = _safe(cf, _find_row(cf, ["Capital Expenditure"]) or "Capital Expenditure", cf_col)                         if cf_col else None
            ni_cf  = _safe(cf, _find_row(cf, ["Net Income From Continuing Operations", "Net Income"]) or "Net Income From Continuing Operations", cf_col) if cf_col else None

            eps_growth = None
            if i + 1 < len(eps_vals) and eps_vals[i] and eps_vals[i + 1]:
                eg = eps_vals[i] / eps_vals[i + 1]
                eps_growth = None if (math.isnan(eg) or math.isinf(eg)) else round(eg, 4)

            cash_ratio = None
            if cash and curr_debt:
                cr = cash / curr_debt
                cash_ratio = None if (math.isnan(cr) or math.isinf(cr)) else round(cr, 2)

            results.append({
                "period":                  str(col)[:10],
                "gross_margin":            _pct(_ratio(gp, rev)),
                "sga_margin":              _pct(_ratio(sga, gp)),
                "rnd_margin":              _pct(_ratio(rnd, gp)),
                "depreciation_margin":     _pct(_ratio(dep, gp)),
                "interest_expense_margin": _pct(_ratio(iexp, oinc)),
                "income_tax_rate":         _pct(_ratio(tax, pre)),
                "net_margin":              _pct(_ratio(ni, rev)),
                "eps_growth":              eps_growth,
                "cash_gt_debt":            cash_ratio,
                "adj_debt_to_equity":      _ratio(total_debt, (total_assets - total_debt) if total_assets and total_debt else None),
                "has_preferred_stock":     pref_stock is not None and pref_stock != 0,
                "has_treasury_stock":      treasury_stock is not None and treasury_stock != 0,
                "capex_margin":            _pct(_ratio(-capex if capex else None, ni_cf)),
            })

        info = _ticker(symbol).info
        return safe_json({
            "symbol": symbol.upper(),
            "name":   info.get("longName", symbol.upper()),
            "ratios": results,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/dcf")
def get_dcf(symbol: str):
    try:
        t  = _ticker(symbol)
        fi = t.fast_info

        current_price = float(fi.last_price or 0)
        shares        = float(fi.shares or 0)
        market_cap    = float(fi.market_cap or 0)

        if shares == 0 and market_cap and current_price:
            shares = market_cap / current_price
        if shares == 0:
            raise ValueError("Could not determine shares outstanding")

        hist = yf.download(symbol.upper(), period="5y", interval="1mo",
                           auto_adjust=True, progress=False)
        if hist.empty:
            raise ValueError("No price history available")

        close = hist["Close"].squeeze().dropna()
        if len(close) >= 24:
            cagr = (float(close.iloc[-1]) / float(close.iloc[-24])) ** (1 / 2) - 1
        else:
            cagr = 0.08
        growth_rate = max(min(cagr, 0.30), 0.01)

        try:
            pe = float(t.info.get("trailingPE") or 0)
        except Exception:
            pe = 0.0
        if pe <= 0 or pe > 200:
            pe = 20.0

        fcf = (market_cap / pe) * 0.75
        if fcf <= 0:
            raise ValueError("Could not estimate a positive FCF")

        try:
            beta = float(t.info.get("beta") or 1.0)
        except Exception:
            beta = 1.0
        beta       = max(min(beta, 3.0), 0.3)
        wacc       = 0.045 + beta * 0.055
        terminal_g = 0.025

        pv_fcfs = []
        for yr in range(1, 11):
            pv = fcf * ((1 + growth_rate) ** yr) / ((1 + wacc) ** yr)
            pv_fcfs.append(round(pv, 0))

        fcf_yr10     = fcf * ((1 + growth_rate) ** 10)
        terminal_val = fcf_yr10 * (1 + terminal_g) / (wacc - terminal_g)
        pv_terminal  = terminal_val / ((1 + wacc) ** 10)

        intrinsic_total     = sum(pv_fcfs) + pv_terminal
        intrinsic_per_share = intrinsic_total / shares

        mos = None
        if intrinsic_per_share > 0 and current_price > 0:
            m = (intrinsic_per_share - current_price) / intrinsic_per_share * 100
            mos = None if (math.isnan(m) or math.isinf(m)) else round(m, 1)

        return safe_json({
            "symbol":               symbol.upper(),
            "fcf":                  round(fcf, 0),
            "growth_rate_used":     round(growth_rate * 100, 2),
            "wacc":                 round(wacc * 100, 2),
            "terminal_growth_rate": terminal_g * 100,
            "pv_fcf_by_year":       pv_fcfs,
            "pv_terminal_value":    round(pv_terminal, 0),
            "intrinsic_value_total":round(intrinsic_total, 0),
            "intrinsic_per_share":  round(intrinsic_per_share, 2),
            "current_price":        round(current_price, 2),
            "margin_of_safety_pct": mos,
            "note": "FCF estimated from earnings yield (direct cash flow unavailable)",
            "verdict": (
                "Undervalued"   if mos and mos > 15  else
                "Fairly Valued" if mos and mos > -15 else
                "Overvalued"
            ),
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/altman-z")
def get_altman_z(symbol: str):
    try:
        fin, bs, _ = _statements(symbol)
        info       = _ticker(symbol).info

        if fin.empty or bs.empty:
            raise ValueError("Balance sheet / income data unavailable. Try again shortly.")

        total_assets   = _safe(bs, _find_row(bs, ["Total Assets"]) or "Total Assets")
        total_liab     = _safe(bs, _find_row(bs, ["Total Liabilities Net Minority Interest", "Total Liabilities", "Total Liab"]) or "Total Liabilities Net Minority Interest")
        current_assets = _safe(bs, _find_row(bs, ["Current Assets"]) or "Current Assets")
        current_liab   = _safe(bs, _find_row(bs, ["Current Liabilities"]) or "Current Liabilities")
        retained       = _safe(bs, _find_row(bs, ["Retained Earnings", "Retained Earnings Accumulated Deficit"]) or "Retained Earnings")
        ebit           = _safe(fin, _find_row(fin, ["EBIT", "Operating Income", "Ebit"]) or "EBIT")
        revenue        = _safe(fin, _find_row(fin, ["Total Revenue", "Revenue"]) or "Total Revenue")
        market_cap     = float(info.get("marketCap") or 0)

        missing = [n for n, v in [
            ("total_assets", total_assets), ("total_liab", total_liab),
            ("current_assets", current_assets), ("current_liab", current_liab),
            ("retained_earnings", retained), ("ebit", ebit), ("revenue", revenue),
        ] if v is None]
        if missing:
            raise ValueError(f"Missing fields: {', '.join(missing)}")

        wc = current_assets - current_liab
        X1 = wc         / total_assets
        X2 = retained   / total_assets
        X3 = ebit       / total_assets
        X4 = market_cap / total_liab if total_liab else 0
        X5 = revenue    / total_assets
        Z  = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5

        zone, desc = (
            ("Safe Zone",     "Low bankruptcy risk")             if Z > 2.99 else
            ("Grey Zone",     "Moderate risk — monitor closely") if Z > 1.81 else
            ("Distress Zone", "High bankruptcy risk")
        )
        return safe_json({
            "symbol": symbol.upper(), "z_score": round(Z, 3),
            "zone": zone, "description": desc,
            "components": {
                "X1_working_capital_ratio":     round(X1, 4),
                "X2_retained_earnings_ratio":   round(X2, 4),
                "X3_ebit_ratio":                round(X3, 4),
                "X4_market_cap_to_liabilities": round(X4, 4),
                "X5_asset_turnover":            round(X5, 4),
            },
            "thresholds": {"safe": 2.99, "grey_lower": 1.81},
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/piotroski")
def get_piotroski(symbol: str):
    try:
        fin, bs, cf = _statements(symbol)

        if fin.empty or bs.empty:
            raise ValueError("Financial statements unavailable. Try again shortly.")

        def colidx(df, i):
            return df.columns[i] if not df.empty and i < len(df.columns) else None

        def get(df, row, i):
            c = colidx(df, i)
            return _safe(df, row, c) if c is not None else None

        def get_multi(df, candidates, i):
            for row in candidates:
                v = get(df, row, i)
                if v is not None:
                    return v
            return None

        ta0 = get(bs, "Total Assets", 0) or 1
        ta1 = get(bs, "Total Assets", 1) or 1
        ni0 = get(fin, "Net Income", 0)  or 0
        ni1 = get(fin, "Net Income", 1)  or 0
        cfo = get_multi(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"], 0) or 0

        roa_curr  = ni0 / ta0
        roa_prior = ni1 / ta1
        accruals  = roa_curr - cfo / ta0

        ltd_curr  = get(bs, "Long Term Debt", 0) or 0
        ltd_prior = get(bs, "Long Term Debt", 1) or 0
        lev_curr  = ltd_curr  / ta0
        lev_prior = ltd_prior / ta1

        ca0 = get(bs, "Current Assets", 0)      or 0
        cl0 = get(bs, "Current Liabilities", 0) or 1
        ca1 = get(bs, "Current Assets", 1)      or 0
        cl1 = get(bs, "Current Liabilities", 1) or 1

        sh_c = get(bs, "Ordinary Shares Number", 0) or 0
        sh_p = get(bs, "Ordinary Shares Number", 1) or 0

        rev0 = get_multi(fin, ["Total Revenue", "Revenue"], 0) or 1
        rev1 = get_multi(fin, ["Total Revenue", "Revenue"], 1) or 1
        gp0  = get(fin, "Gross Profit", 0) or 0
        gp1  = get(fin, "Gross Profit", 1) or 0
        gm_c, gm_p = gp0 / rev0, gp1 / rev1
        at_c, at_p = rev0 / ta0, rev1 / ta1

        signals = {
            "F1_positive_roa":           (1 if roa_curr > 0        else 0, "ROA > 0",                 "Profitability"),
            "F2_positive_cfo":           (1 if cfo > 0             else 0, "CFO > 0",                 "Profitability"),
            "F3_roa_improvement":        (1 if roa_curr > roa_prior else 0, "ROA increased YoY",       "Profitability"),
            "F4_accruals":               (1 if accruals < 0         else 0, "CFO/Assets > ROA",        "Profitability"),
            "F5_leverage_decrease":      (1 if lev_curr < lev_prior else 0, "Debt ratio decreased",    "Leverage"),
            "F6_liquidity_increase":     (1 if ca0/cl0 > ca1/cl1    else 0, "Current ratio improved",  "Leverage"),
            "F7_no_dilution":            (1 if sh_c <= sh_p          else 0, "No new shares issued",   "Leverage"),
            "F8_gross_margin_improve":   (1 if gm_c > gm_p          else 0, "Gross margin improved",   "Efficiency"),
            "F9_asset_turnover_improve": (1 if at_c > at_p          else 0, "Asset turnover improved", "Efficiency"),
        }
        total    = sum(v[0] for v in signals.values())
        strength = "Strong" if total >= 8 else "Moderate" if total >= 5 else "Weak"

        return safe_json({
            "symbol":   symbol.upper(),
            "f_score":  total,
            "strength": strength,
            "signals":  {k: {"score": v[0], "label": v[1], "category": v[2]} for k, v in signals.items()},
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



SECTOR_PEERS = {
    "Technology":         ["AAPL","MSFT","GOOGL","META","NVDA","INTC","AMD","CRM","ORCL","ADBE"],
    "Financial Services": ["JPM","BAC","WFC","GS","MS","C","BLK","AXP","USB","PNC"],
    "Healthcare":         ["JNJ","UNH","PFE","ABBV","MRK","TMO","ABT","DHR","BMY","AMGN"],
    "Consumer Defensive": ["KO","PEP","PG","WMT","COST","MCD","PM","MO","CL","KHC"],
    "Consumer Cyclical":  ["AMZN","TSLA","HD","NKE","SBUX","TGT","LOW","GM","F","BKNG"],
    "Energy":             ["XOM","CVX","COP","SLB","EOG","PXD","MPC","VLO","PSX","OXY"],
    "Industrials":        ["BA","CAT","GE","HON","MMM","UPS","RTX","LMT","DE","EMR"],
    "Communication":      ["GOOGL","META","DIS","NFLX","CMCSA","T","VZ","ATVI","EA","TTWO"],
    "Real Estate":        ["AMT","PLD","CCI","EQIX","PSA","DLR","O","SPG","WELL","AVB"],
    "Utilities":          ["NEE","DUK","SO","D","EXC","AEP","XEL","ED","ES","PPL"],
}

def _get_ratio_row(sym: str):
    try:
        fin, bs, cf = _statements(sym)
        if fin.empty or bs.empty:
            return None

        def g(df, *candidates):
            for row in candidates:
                if row in df.index:
                    try:
                        v = float(df.loc[row].iloc[0])
                        return None if (math.isnan(v) or math.isinf(v)) else v
                    except Exception:
                        continue
            return None

        gp  = g(fin, "Gross Profit")
        rev = g(fin, "Total Revenue", "Revenue")
        ni  = g(fin, "Net Income")
        td  = g(bs,  "Total Debt")
        ta  = g(bs,  "Total Assets")
        ocf = g(cf,  "Operating Cash Flow", "Total Cash From Operating Activities")
        cap = g(cf,  "Capital Expenditure") or 0

        if rev is None or ta is None:
            return None

        fi = _ticker(sym).fast_info
        pe = float(getattr(fi, "pe_forward", None) or 0)
        pb = 0.0
        try:
            pb = float(_ticker(sym).info.get("priceToBook") or 0)
        except Exception:
            pass

        equity = (ta - td) if ta and td else ta
        return {
            "symbol":       sym,
            "gross_margin": _safe_div(gp, rev) * 100     if gp  and _safe_div(gp, rev)   else None,
            "net_margin":   _safe_div(ni, rev) * 100     if ni  and _safe_div(ni, rev)   else None,
            "roe":          _safe_div(ni, equity) * 100  if ni  and equity                else None,
            "de_ratio":     _safe_div(td, equity)        if td  and equity                else None,
            "fcf_margin":   _safe_div(ocf + cap, rev) * 100 if ocf and rev               else None,
            "pe_ratio":     pe,
            "pb_ratio":     pb,
        }
    except Exception:
        return None

@router.get("/cluster")
def get_cluster(symbol: str):
    try:
        info   = _ticker(symbol).info
        sector = info.get("sector", "Technology")
        peers  = SECTOR_PEERS.get(sector, SECTOR_PEERS["Technology"])

        all_syms = list(dict.fromkeys([symbol.upper()] + peers))[:12]
        rows     = [r for r in (_get_ratio_row(s) for s in all_syms) if r is not None]

        if len(rows) < 3:
            raise ValueError("Not enough peer data for clustering. Try again in a moment.")

        df       = pd.DataFrame(rows).set_index("symbol")
        features = ["gross_margin","net_margin","roe","de_ratio","fcf_margin","pe_ratio","pb_ratio"]
        df_feat  = df[features].dropna()

        if len(df_feat) < 3:
            raise ValueError("Not enough peers with complete data for clustering")

        scaler = StandardScaler()
        scaled = scaler.fit_transform(df_feat)
        k      = min(3, len(df_feat))
        km     = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)

        df_feat            = df_feat.copy()
        df_feat["cluster"] = labels
        target_cluster     = int(df_feat.loc[symbol.upper(), "cluster"]) if symbol.upper() in df_feat.index else -1
        cluster_members    = {int(c): df_feat[df_feat["cluster"]==c].index.tolist() for c in range(k)}
        cluster_means      = {
            int(c): {f: round(float(df_feat[df_feat["cluster"]==c][f].mean()), 2) for f in features}
            for c in range(k)
        }
        peers_data = df_feat.reset_index().to_dict(orient="records")
        for p in peers_data:
            p["cluster"] = int(p["cluster"])
            for f in features:
                v = p.get(f)
                p[f] = None if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else round(float(v), 2)

        return safe_json({
            "symbol":          symbol.upper(),
            "sector":          sector,
            "target_cluster":  target_cluster,
            "cluster_members": cluster_members,
            "cluster_means":   cluster_means,
            "peers":           peers_data,
            "features_used":   features,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/technical")
def get_technical(symbol: str):
    try:
        hist = yf.download(symbol.upper(), period="1y", interval="1d",
                           auto_adjust=True, progress=False)
        if hist.empty:
            raise ValueError("No price history found")

        close = hist["Close"].squeeze()
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        rsi_s = 100 - 100 / (1 + rs)
        rsi   = float(rsi_s.iloc[-1])
        if math.isnan(rsi) or math.isinf(rsi):
            rsi = 50.0

        ma50  = float(close.rolling(50).mean().iloc[-1])
        ma200 = float(close.rolling(200).mean().iloc[-1])
        price = float(close.iloc[-1])

        ma20  = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        bb_up = float((ma20 + 2 * std20).iloc[-1])
        bb_lo = float((ma20 - 2 * std20).iloc[-1])
        bb_rng = bb_up - bb_lo
        bb_pct = ((price - bb_lo) / bb_rng * 100) if bb_rng != 0 else 50.0
        if math.isnan(bb_pct) or math.isinf(bb_pct):
            bb_pct = 50.0

        recent       = close.tail(90).resample("W").last().dropna()
        price_series = [{"date": str(d.date()), "price": round(float(v), 2)} for d, v in recent.items()]

        return safe_json({
            "symbol":   symbol.upper(),
            "price":    round(price, 2),
            "rsi_14":   round(rsi, 1),
            "rsi_signal": (
                "Overbought (RSI > 70)" if rsi > 70 else
                "Oversold (RSI < 30)"   if rsi < 30 else
                "Neutral"
            ),
            "ma_50":   round(ma50, 2),
            "ma_200":  round(ma200, 2),
            "ma_signal": "Golden Cross (Bullish)" if ma50 > ma200 else "Death Cross (Bearish)",
            "bb_upper": round(bb_up, 2),
            "bb_lower": round(bb_lo, 2),
            "bb_pct":   round(bb_pct, 1),
            "bb_signal": (
                "Near Upper Band (Overbought)" if bb_pct > 80 else
                "Near Lower Band (Oversold)"   if bb_pct < 20 else
                "Within Bands (Neutral)"
            ),
            "high_52w":     round(float(close.max()), 2),
            "low_52w":      round(float(close.min()), 2),
            "price_series": price_series,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/monte-carlo")
def get_monte_carlo(symbol: str, simulations: int = 1000):
    try:
        hist = yf.download(symbol.upper(), period="2y", interval="1d",
                           auto_adjust=True, progress=False)
        if hist.empty:
            raise ValueError("No price data")

        close   = hist["Close"].squeeze()
        returns = np.log(close / close.shift(1)).dropna()
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

        mu    = float(returns.mean())
        sigma = float(returns.std())
        S0    = float(close.iloc[-1])
        T     = 252

        if math.isnan(mu) or math.isnan(sigma) or sigma == 0:
            raise ValueError("Could not compute valid return statistics")

        np.random.seed(42)
        rand  = np.random.standard_normal((simulations, T))
        paths = S0 * np.exp(np.cumsum((mu - 0.5 * sigma**2) + sigma * rand, axis=1))
        paths = np.where(np.isfinite(paths), paths, S0)

        final   = paths[:, -1]
        pct_pos = float((final > S0).mean() * 100)
        pcts    = {str(p): np.percentile(paths, p, axis=0) for p in [10, 25, 50, 75, 90]}

        steps      = list(range(0, T, 5)) + [T - 1]
        chart_data = []
        for d in steps:
            row = {"day": d}
            for p in [10, 25, 50, 75, 90]:
                v = float(pcts[str(p)][d])
                row[f"p{p}"] = None if (math.isnan(v) or math.isinf(v)) else round(v, 2)
            chart_data.append(row)

        return safe_json({
            "symbol":               symbol.upper(),
            "current_price":        round(S0, 2),
            "simulations":          simulations,
            "annual_drift_pct":     round(mu * 252 * 100, 2),
            "annual_vol_pct":       round(sigma * math.sqrt(252) * 100, 2),
            "pct_paths_positive":   round(pct_pos, 1),
            "forecast": {
                "p10": round(float(np.percentile(final, 10)), 2),
                "p25": round(float(np.percentile(final, 25)), 2),
                "p50": round(float(np.percentile(final, 50)), 2),
                "p75": round(float(np.percentile(final, 75)), 2),
                "p90": round(float(np.percentile(final, 90)), 2),
            },
            "chart_data": chart_data,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))