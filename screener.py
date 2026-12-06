"""
Nifty 500 - 20 రోజుల హోల్డ్ స్క్రీనర్ (సింగిల్ ఫైల్ వెర్షన్).

  python screener.py scan [--no-fund] [--max-charts 15]
  python screener.py chart RELIANCE
  python screener.py backtest [--years 3] [--limit 100] [--market-filter]
  python screener.py report            # outputs/ నుంచి site/index.html తయారు చేస్తుంది

ఇది ఆర్థిక సలహా కాదు. గత ఫలితాలు భవిష్యత్తుకు గ్యారెంటీ కాదు.
"""
import argparse
import html
import io
import json
import os
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

# ================= సెట్టింగ్స్ (ఇక్కడ మార్చుకోవచ్చు) =================
class config:
    MIN_ROE = 15  # %
    MAX_DE = 1.0  # Debt to Equity (బ్యాంకులు/NBFC లకు వర్తించదు)
    MIN_GROWTH = 10  # % (3 ఏళ్ల Sales/Profit CAGR)
    MIN_PROMOTER = 40  # % (insider holding ను ప్రమోటర్ హోల్డింగ్‌గా వాడుతున్నాం)
    RSI_MIN = 50
    RSI_MAX = 65
    VOL_MULT = 1.5  # బ్రేకౌట్ రోజు వాల్యూమ్ / 20 రోజుల సగటు
    BREAKOUT_DAYS = 20
    SL_PERCENT = 6  # గరిష్ట స్టాప్‌లాస్ % (swing low దగ్గరగా ఉంటే అదే వాడతాం)
    RR = 2.0  # Risk:Reward = 1:2
    HOLD_DAYS = 20  # గరిష్ట హోల్డ్ రోజులు
    RESULT_WINDOW_DAYS = 20  # ఈ రోజుల్లో Results ఉంటే స్టాక్ తీసేస్తాం
    RISK_PER_TRADE = 0.01  # ఒక్క ట్రేడ్‌లో క్యాపిటల్‌లో 1% రిస్క్ (equity curve కోసం)
    COST_PCT = 0.2  # ఒక ట్రేడ్‌కు మొత్తం ఖర్చులు % (brokerage, STT, slippage అంచనా)
    OUTPUT_DIR = "outputs"

# ---------------- data ----------------
HEADERS = {"User-Agent": "Mozilla/5.0"}
URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]
LOCAL_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "nifty500list.csv")


def get_nifty500():
    """NSE నుంచి Nifty 500 లిస్ట్. ఫెయిల్ అయితే data/nifty500list.csv వాడుతుంది."""
    for u in URLS:
        try:
            r = requests.get(u, headers=HEADERS, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            return [s.strip() + ".NS" for s in df["Symbol"].tolist()]
        except Exception as e:
            print("లిస్ట్ డౌన్‌లోడ్ ఫెయిల్:", u, e)
    if os.path.exists(LOCAL_LIST):
        print("లోకల్ ఫైల్ వాడుతున్నాం:", LOCAL_LIST)
        df = pd.read_csv(LOCAL_LIST)
        return [s.strip() + ".NS" for s in df["Symbol"].tolist()]
    raise SystemExit(
        "Nifty 500 లిస్ట్ దొరకలేదు. niftyindices.com నుంచి ind_nifty500list.csv డౌన్‌లోడ్ చేసి "
        "data/nifty500list.csv గా పెట్టండి."
    )


def download_prices(tickers, period="2y", batch=50):
    """{ticker: OHLCV DataFrame}"""
    prices = {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        try:
            data = yf.download(chunk, period=period, auto_adjust=True,
                               group_by="ticker", threads=True, progress=False)
        except Exception as e:
            print("బ్యాచ్ ఫెయిల్:", e)
            continue
        if not isinstance(data.columns, pd.MultiIndex):
            data = pd.concat({chunk[0]: data}, axis=1)
        for t in chunk:
            try:
                df = data[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df):
                    prices[t] = df
            except Exception:
                pass
        print(f"డౌన్‌లోడ్: {min(i + batch, len(tickers))}/{len(tickers)}")
    return prices


def download_index(period="2y", symbol="^NSEI"):
    df = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

# ---------------- indicators ----------------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def add_indicators(df):
    """ప్రతి రోజుకూ టెక్నికల్ సిగ్నల్ లెక్కిస్తుంది (స్కాన్, బ్యాక్‌టెస్ట్ రెండూ ఇదే వాడతాయి)."""
    d = df.copy()
    d["SMA50"] = d["Close"].rolling(50).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()
    d["RSI"] = rsi(d["Close"])
    d["PrevHigh"] = d["High"].shift(1).rolling(config.BREAKOUT_DAYS).max()
    d["AvgVol20"] = d["Volume"].shift(1).rolling(20).mean()
    d["VolX"] = d["Volume"] / d["AvgVol20"]
    d["SwingLow10"] = d["Low"].rolling(10).min()

    trend = (d["Close"] > d["SMA50"]) & (d["SMA50"] > d["SMA200"])
    rsi_ok = d["RSI"].between(config.RSI_MIN, config.RSI_MAX)
    breakout = d["Close"] > d["PrevHigh"]
    volume = d["VolX"] >= config.VOL_MULT
    d["Signal"] = (trend & rsi_ok & breakout & volume).fillna(False)
    return d


def stop_and_target(ref_price, swing_low):
    sl = max(swing_low, ref_price * (1 - config.SL_PERCENT / 100))
    tgt = ref_price + config.RR * (ref_price - sl)
    return sl, tgt


def market_uptrend(index_df):
    """Nifty 50 > 50 DMA > 200 DMA అయితే True (రోజువారీ సిరీస్)."""
    c = index_df["Close"]
    return ((c > c.rolling(50).mean()) & (c.rolling(50).mean() > c.rolling(200).mean())).fillna(False)

# ---------------- fundamentals ----------------
def _cagr(series):
    s = series.dropna()
    if len(s) < 4:
        return None
    new, old = float(s.iloc[0]), float(s.iloc[3])
    if old <= 0 or new <= 0:
        return None
    return ((new / old) ** (1 / 3) - 1) * 100


def _results_soon(tk):
    try:
        cal = tk.calendar
        dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
        today = pd.Timestamp.today().normalize()
        for d in dates:
            d = pd.Timestamp(d)
            if today <= d <= today + pd.Timedelta(days=config.RESULT_WINDOW_DAYS):
                return True, d.date()
        return False, None
    except Exception:
        return None, None


def fundamental_check(symbol):
    """symbol: 'RELIANCE' (".NS" లేకుండా)"""
    tk = yf.Ticker(symbol + ".NS")
    info = tk.info or {}
    roe = (info.get("returnOnEquity") or 0) * 100
    de = (info.get("debtToEquity") or 0) / 100
    insiders = (info.get("heldPercentInsiders") or 0) * 100
    sector = info.get("sector", "")
    sg = pg = None
    try:
        fin = tk.financials
        sg = _cagr(fin.loc["Total Revenue"])
        pg = _cagr(fin.loc["Net Income"])
    except Exception:
        pass
    is_fin = sector == "Financial Services"
    checks = {
        "ROE": roe > config.MIN_ROE,
        "DE": True if is_fin else de < config.MAX_DE,
        "SalesG": sg is not None and sg > config.MIN_GROWTH,
        "ProfitG": pg is not None and pg > config.MIN_GROWTH,
        "Promoter": insiders > config.MIN_PROMOTER,
    }
    soon, d = _results_soon(tk)
    return {
        "Sector": sector, "ROE%": round(roe, 1), "D/E": round(de, 2),
        "SalesCAGR%": None if sg is None else round(sg, 1),
        "ProfitCAGR%": None if pg is None else round(pg, 1),
        "Insider%": round(insiders, 1),
        "Results_in_20d": "unknown" if soon is None else (f"YES {d}" if soon else "no"),
        "Fund_Pass": all(checks.values()) and soon is not True,
        "Failed": ",".join(k for k, ok in checks.items() if not ok),
    }

# ---------------- scan ----------------
def technical_scan(prices, lookback_days=3):
    """గత `lookback_days` రోజుల్లో సిగ్నల్ వచ్చిన స్టాక్స్."""
    out = []
    for t, df in prices.items():
        try:
            if len(df) < 210:
                continue
            d = add_indicators(df)
            recent = d.iloc[-lookback_days:]
            if not recent["Signal"].any():
                continue
            sig = recent[recent["Signal"]].iloc[-1]
            last = float(d["Close"].iloc[-1])
            sl, tgt = stop_and_target(last, float(d["SwingLow10"].iloc[-1]))
            out.append({
                "Stock": t.replace(".NS", ""),
                "SignalDate": sig.name.date(),
                "Price": round(last, 2),
                "RSI": round(float(sig["RSI"]), 1),
                "VolX": round(float(sig["VolX"]), 2),
                "StopLoss": round(sl, 2),
                "Target": round(tgt, 2),
            })
        except Exception:
            continue
    return pd.DataFrame(out)

# ---------------- backtest ----------------
def run_backtest(prices, nifty_ok=None, hold_days=config.HOLD_DAYS):
    """
    టెక్నికల్ సిగ్నల్స్‌ను చరిత్రపై పరీక్షిస్తుంది.
    - సిగ్నల్ వచ్చిన మరుసటి రోజు Open లో ఎంట్రీ (lookahead లేకుండా)
    - Stop-loss / Target (1:RR) / గరిష్ట `hold_days` రోజులు
    - ఒకే రోజు SL, Target రెండూ తాకితే SL వచ్చినట్టు లెక్క (conservative)
    - ఒక స్టాక్‌లో ఒకసారి ఒక్క ట్రేడ్ మాత్రమే
    """
    rows = []
    for sym, df in prices.items():
        if len(df) < 260:
            continue
        d = add_indicators(df)
        sig = d["Signal"]
        if nifty_ok is not None:
            sig = sig & nifty_ok.reindex(d.index, method="ffill").fillna(False)
        O, H, L, C = (d[c].values for c in ("Open", "High", "Low", "Close"))
        swing = d["SwingLow10"].values
        n = len(d)
        free = 0
        for i in np.flatnonzero(sig.values):
            if i < free or i + 1 >= n:
                continue
            entry = O[i + 1]
            sl = max(swing[i], C[i] * (1 - config.SL_PERCENT / 100))
            if not entry > sl:
                continue  # గ్యాప్ డౌన్: ఎంట్రీ SL కంటే కింద
            tgt = entry + config.RR * (entry - sl)
            last = min(i + hold_days, n - 1)
            exit_px, reason, j_exit = None, None, last
            for j in range(i + 1, last + 1):
                if O[j] <= sl:
                    exit_px, reason, j_exit = O[j], "STOPLOSS", j
                    break
                if L[j] <= sl:
                    exit_px, reason, j_exit = sl, "STOPLOSS", j
                    break
                if H[j] >= tgt:
                    exit_px, reason, j_exit = max(O[j], tgt), "TARGET", j
                    break
            if exit_px is None:
                exit_px = C[last]
                reason = "OPEN" if i + hold_days > n - 1 else "TIME_EXIT"
            gross = (exit_px / entry - 1) * 100
            net = gross - config.COST_PCT
            risk_pct = (entry - sl) / entry * 100
            rows.append({
                "Stock": sym.replace(".NS", ""),
                "SignalDate": d.index[i], "EntryDate": d.index[i + 1],
                "Entry": round(entry, 2), "StopLoss": round(sl, 2), "Target": round(tgt, 2),
                "ExitDate": d.index[j_exit], "Exit": round(exit_px, 2), "Reason": reason,
                "Days": j_exit - i, "ReturnPct": round(net, 2), "R": round(net / risk_pct, 2),
            })
            free = j_exit + 1
    return pd.DataFrame(rows)


def summarize(trades, risk=config.RISK_PER_TRADE):
    """(stats dict, equity Series) తిరిగి ఇస్తుంది. OPEN ట్రేడ్స్ లెక్కలోకి రావు."""
    if trades.empty:
        return {}, pd.Series(dtype=float)
    t = trades[trades["Reason"] != "OPEN"].sort_values("ExitDate")
    if t.empty:
        return {}, pd.Series(dtype=float)
    wins = t[t["ReturnPct"] > 0]
    losses = t[t["ReturnPct"] <= 0]
    gross_loss = -losses["ReturnPct"].sum()
    pf = wins["ReturnPct"].sum() / gross_loss if gross_loss > 0 else float("inf")
    eq = np.cumprod(1 + risk * t["R"].values)
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    stats = {
        "Trades": len(t),
        "Win rate %": round(len(wins) / len(t) * 100, 1),
        "Avg return % (net)": round(t["ReturnPct"].mean(), 2),
        "Avg win %": round(wins["ReturnPct"].mean(), 2) if len(wins) else 0,
        "Avg loss %": round(losses["ReturnPct"].mean(), 2) if len(losses) else 0,
        "Profit factor": round(pf, 2),
        "Expectancy (R)": round(t["R"].mean(), 2),
        "Avg days held": round(t["Days"].mean(), 1),
        "Target hits %": round((t["Reason"] == "TARGET").mean() * 100, 1),
        "Stop-loss hits %": round((t["Reason"] == "STOPLOSS").mean() * 100, 1),
        f"Equity growth % ({risk*100:.0f}% risk/trade)": round((eq[-1] - 1) * 100, 1),
        "Max drawdown %": round(dd, 1),
    }
    equity = pd.Series(eq, index=pd.to_datetime(t["ExitDate"].values))
    return stats, equity

# ---------------- charts ----------------
def _pivots(values, k, kind):
    idx = []
    for i in range(k, len(values) - k):
        w = values[i - k:i + k + 1]
        if (kind == "low" and values[i] == w.min()) or (kind == "high" and values[i] == w.max()):
            idx.append(i)
    return idx


def trend_lines(d, k=5):
    """
    Pivot low లను కలిపి Support (ఆకుపచ్చ), Pivot high లను కలిపి Resistance (ఎరుపు) ట్రెండ్ లైన్స్.
    చివరి 2 pivot లను కలిపి ఇప్పటి తేదీ వరకు పొడిగిస్తాం.
    """
    n = len(d)
    out = []
    for vals, kind, color in ((d["Low"].values, "low", "green"), (d["High"].values, "high", "red")):
        idx = _pivots(vals, k, kind)
        if len(idx) >= 2:
            i1, i2 = idx[-2], idx[-1]
            slope = (vals[i2] - vals[i1]) / (i2 - i1)
            end = vals[i2] + slope * (n - 1 - i2)
            out.append(([(d.index[i1], float(vals[i1])), (d.index[-1], float(end))], color))
    return out


def trend_direction(d, n=60):
    """చివరి n రోజుల regression slope. (దిశ, regression line series) తిరిగి ఇస్తుంది."""
    c = d["Close"].iloc[-n:]
    x = np.arange(len(c))
    slope, intercept = np.polyfit(x, c.values, 1)
    pct_per_day = slope / c.mean() * 100
    label = "UP" if pct_per_day > 0.1 else "DOWN" if pct_per_day < -0.1 else "SIDEWAYS"
    reg = pd.Series(np.nan, index=d.index)
    reg.loc[c.index] = intercept + slope * x
    return label, reg


def plot_stock(symbol, df, out_dir="outputs/charts", bars=150, levels=None, trades=None, filename=None):
    """
    Candlestick చార్ట్ + 50/200 DMA + వాల్యూమ్ + ట్రెండ్ లైన్స్ + (ఉంటే) Stop-loss/Target లైన్స్.
    levels = (stop_loss, target); trades = backtest DataFrame (ఎంట్రీ/ఎగ్జిట్ మార్కర్స్ కోసం)
    """
    os.makedirs(out_dir, exist_ok=True)
    full = add_indicators(df)
    d = full.iloc[-bars:]
    label, reg = trend_direction(d)

    ap = []
    for col, color in (("SMA50", "orange"), ("SMA200", "purple")):
        if d[col].notna().any():
            ap.append(mpf.make_addplot(d[col], color=color, width=1.2))
    ap.append(mpf.make_addplot(reg, color="blue", linestyle="--", width=1.2))

    if trades is not None and len(trades):
        t = trades[trades["Stock"] == symbol.replace(".NS", "")]
        buys = pd.Series(np.nan, index=d.index)
        sells = pd.Series(np.nan, index=d.index)
        for _, r in t.iterrows():
            if r["EntryDate"] in d.index:
                buys.loc[r["EntryDate"]] = d.loc[r["EntryDate"], "Low"] * 0.98
            if r["ExitDate"] in d.index:
                sells.loc[r["ExitDate"]] = d.loc[r["ExitDate"], "High"] * 1.02
        if buys.notna().any():
            ap.append(mpf.make_addplot(buys, type="scatter", marker="^", markersize=80, color="lime"))
        if sells.notna().any():
            ap.append(mpf.make_addplot(sells, type="scatter", marker="v", markersize=80, color="black"))

    kw = {}
    lines = trend_lines(d)
    if lines:
        kw["alines"] = dict(alines=[l for l, _ in lines], colors=[c for _, c in lines], linewidths=1.6)
    if levels:
        kw["hlines"] = dict(hlines=[levels[0], levels[1]], colors=["red", "green"],
                            linestyle="--", linewidths=1)

    title = (f"{symbol.replace('.NS', '')} | trend: {label} | green=support, red=resistance, "
             f"blue=regression, orange/purple=50/200 DMA")
    fig, _ = mpf.plot(d[["Open", "High", "Low", "Close", "Volume"]], type="candle", style="yahoo",
                      volume=True, addplot=ap, returnfig=True, figsize=(13, 7.5), title=title, **kw)
    path = os.path.join(out_dir, filename or (symbol.replace(".NS", "") + ".png"))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_equity(equity, path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(equity.index, (equity.values - 1) * 100, color="blue")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("Backtest equity curve (% growth, risk per trade fixed)")
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path

# ---------------- report ----------------
CSS = """
:root{--bg:#f4f6fb;--card:#fff;--tx:#14181f;--mut:#667085;--bd:#e4e7ee;--ac:#4f46e5;--ac2:#7c3aed;
--ok:#16803c;--okb:#e1f6e8;--no:#b42318;--nob:#fdeceb;--warn:#b54708;--warnb:#fff3e0}
@media (prefers-color-scheme:dark){:root{--bg:#0e1116;--card:#171b22;--tx:#eef1f6;--mut:#9aa4b2;--bd:#262c36;
--ac:#8b93ff;--ac2:#a78bfa;--ok:#4ade80;--okb:#12301d;--no:#f87171;--nob:#3a1a18;--warn:#fbbf24;--warnb:#3a2d10}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans Telugu",sans-serif;line-height:1.55}
.hero{background:linear-gradient(135deg,var(--ac),var(--ac2));color:#fff;padding:34px 20px 70px}
.wrap{max-width:1080px;margin:0 auto;padding:0 16px}
.hero h1{margin:0 0 6px;font-size:1.7rem;letter-spacing:-.3px}
.hero p{margin:0;opacity:.9}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.pill{background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.3);padding:4px 12px;border-radius:99px;font-size:.82rem}
.pill.up{background:#16a34a;border-color:#16a34a}.pill.down{background:#dc2626;border-color:#dc2626}
main{margin-top:-46px;padding-bottom:40px}
.grid{display:grid;gap:14px}
.stats{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}
.card{background:var(--card);border:1px solid var(--bd);border-radius:16px;padding:16px;box-shadow:0 4px 18px rgba(20,24,31,.06)}
.stat .v{font-size:1.65rem;font-weight:700}.stat .l{color:var(--mut);font-size:.82rem}
.good{color:var(--ok)}.bad{color:var(--no)}
h2{font-size:1.15rem;margin:30px 0 12px}
.tw{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.9rem;white-space:nowrap}
th{color:var(--mut);font-weight:600;text-align:right;padding:10px 12px;border-bottom:1px solid var(--bd);font-size:.78rem;text-transform:uppercase;letter-spacing:.4px}
td{text-align:right;padding:11px 12px;border-bottom:1px solid var(--bd)}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:0}
td a{color:var(--ac);font-weight:700;text-decoration:none}
.tag{padding:2px 9px;border-radius:99px;font-size:.75rem;font-weight:600}
.t-ok{background:var(--okb);color:var(--ok)}.t-no{background:var(--nob);color:var(--no)}.t-w{background:var(--warnb);color:var(--warn)}
.charts{grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}
.charts .card{padding:10px}
.charts h3{margin:4px 6px 8px;font-size:.95rem}
.charts img,.eq img{width:100%;border-radius:10px;display:block}
.note{background:var(--warnb);color:var(--warn);border-radius:12px;padding:12px 14px;font-size:.88rem}
.empty{color:var(--mut);text-align:center;padding:26px}
.two{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
ul.chk{margin:6px 0 0;padding-left:20px;color:var(--mut);font-size:.9rem}
footer{color:var(--mut);font-size:.8rem;text-align:center;padding:10px 16px 40px}
.ribbon{background:#f59e0b;color:#1f1300;text-align:center;font-weight:700;padding:6px;font-size:.85rem}
a.dl{color:var(--ac);text-decoration:none;font-size:.85rem;margin-right:14px}
"""


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _e(x):
    return html.escape(str(x))


def _num(v, nd=2):
    try:
        if pd.isna(v):
            return "–"
        return f"{float(v):,.{nd}f}"
    except Exception:
        return _e(v)


def _stat(label, value, cls=""):
    return f'<div class="card stat"><div class="v {cls}">{_e(value)}</div><div class="l">{_e(label)}</div></div>'


def _picks_table(df, has_chart):
    if df.empty:
        return '<div class="card empty">No stock passed all conditions in this run.</div>'
    cols = [("Stock", "Stock"), ("Price", "Price"), ("StopLoss", "Stop-loss"), ("Target", "Target"),
            ("RSI", "RSI"), ("VolX", "Vol ×"), ("ROE%", "ROE %"), ("D/E", "D/E"),
            ("SalesCAGR%", "Sales 3Y %"), ("ProfitCAGR%", "Profit 3Y %"), ("Results_in_20d", "Results ≤20d")]
    cols = [c for c in cols if c[0] in df.columns]
    head = "".join(f"<th>{_e(n)}</th>" for _, n in cols)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for key, _n in cols:
            v = r[key]
            if key == "Stock":
                s = _e(v)
                tds.append(f'<td><a href="#c-{s}">{s}</a></td>' if has_chart(v) else f"<td>{s}</td>")
            elif key == "Results_in_20d":
                t = str(v)
                cls = "t-no" if t.startswith("YES") else "t-w" if t == "unknown" else "t-ok"
                tds.append(f'<td><span class="tag {cls}">{_e(t)}</span></td>')
            elif key == "StopLoss":
                tds.append(f'<td class="bad">{_num(v)}</td>')
            elif key == "Target":
                tds.append(f'<td class="good">{_num(v)}</td>')
            else:
                tds.append(f"<td>{_num(v, 1 if key in ('RSI', 'VolX') or '%' in key else 2)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="card tw"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def build_report(out_dir=None, site_dir="site"):
    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(site_dir, exist_ok=True)
    if os.path.isdir(out_dir):
        shutil.copytree(out_dir, site_dir, dirs_exist_ok=True)

    meta = _read_json(os.path.join(out_dir, "scan_meta.json"))
    bt = _read_json(os.path.join(out_dir, "backtest_summary.json"))
    picks = _read_csv(os.path.join(out_dir, "final_picks.csv"))
    chart_exists = lambda s: os.path.exists(os.path.join(out_dir, "charts", f"{s}.png"))

    date = meta.get("date") or datetime.now().strftime("%d %b %Y, %H:%M")
    up = meta.get("nifty_up")
    pill = ""
    if up is not None:
        pill = f'<span class="pill {"up" if up else "down"}">Nifty 50: {"Uptrend" if up else "Not in uptrend"}</span>'

    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>",
         "<meta name='viewport' content='width=device-width, initial-scale=1'>",
         "<title>Nifty 500 · 20-Day Hold Screener</title><style>" + CSS + "</style></head><body>"]
    if meta.get("sample"):
        h.append('<div class="ribbon">SAMPLE PREVIEW – dummy data, not real market results</div>')
    h.append(f'<div class="hero"><div class="wrap"><h1>Nifty 500 · 20-Day Hold Screener</h1>'
             f'<p>Fundamentals + Technicals scan with trend-line charts and backtest</p>'
             f'<div class="pills"><span class="pill">Updated {_e(date)}</span>{pill}'
             f'<span class="pill">Not financial advice</span></div></div></div>')
    h.append('<main><div class="wrap">')

    # ---- scan summary
    h.append('<div class="grid stats">')
    h.append(_stat("Stocks scanned", meta.get("universe", "–")))
    h.append(_stat("Passed technicals", meta.get("technical_passed", "–")))
    h.append(_stat("Final picks", len(picks), "good" if len(picks) else ""))
    h.append("</div>")

    h.append("<h2>Today's shortlist</h2>")
    h.append(_picks_table(picks, chart_exists))
    h.append('<p style="margin:10px 0 0"><a class="dl" href="final_picks.csv">Download CSV</a>'
             '<a class="dl" href="technical_passed_with_fundamentals.csv">All technical passes (CSV)</a></p>')

    # ---- charts
    if not picks.empty:
        cards = []
        for s in picks["Stock"]:
            if chart_exists(s):
                cards.append(f'<div class="card" id="c-{_e(s)}"><h3>{_e(s)}</h3>'
                             f'<a href="charts/{_e(s)}.png"><img loading="lazy" src="charts/{_e(s)}.png" alt="{_e(s)} chart"></a></div>')
        if cards:
            h.append("<h2>Charts with trend lines</h2>")
            h.append('<p style="color:var(--mut);margin:-4px 0 12px;font-size:.88rem">Green line = support, red line = resistance, '
                     'blue dashed = regression trend, orange/purple = 50/200 DMA, dashed red/green = stop-loss/target.</p>')
            h.append('<div class="grid charts">' + "".join(cards) + "</div>")

    # ---- backtest
    h.append("<h2>Backtest</h2>")
    stats = bt.get("stats")
    if stats:
        eqk = next((k for k in stats if k.startswith("Equity growth")), None)
        h.append(f'<p style="color:var(--mut);margin:-4px 0 12px;font-size:.88rem">Technical rules only · last {bt.get("years", "?")} years · '
                 f'{bt.get("stocks", "?")} stocks · entry next-day open · costs included'
                 f'{" · Nifty-uptrend filter ON" if bt.get("market_filter") else ""}</p>')
        h.append('<div class="grid stats">')
        wr = stats.get("Win rate %", 0)
        h.append(_stat("Trades", stats.get("Trades")))
        h.append(_stat("Win rate", f"{wr}%", "good" if wr >= 50 else "bad"))
        pf = stats.get("Profit factor", 0)
        h.append(_stat("Profit factor", pf, "good" if pf and pf > 1 else "bad"))
        ex = stats.get("Expectancy (R)", 0)
        h.append(_stat("Expectancy (R)", ex, "good" if ex > 0 else "bad"))
        h.append(_stat("Avg return / trade", f"{stats.get('Avg return % (net)')}%",
                       "good" if stats.get("Avg return % (net)", 0) > 0 else "bad"))
        h.append(_stat("Max drawdown", f"{stats.get('Max drawdown %')}%", "bad"))
        if eqk:
            h.append(_stat(eqk, f"{stats[eqk]}%", "good" if stats[eqk] > 0 else "bad"))
        h.append("</div>")
        if os.path.exists(os.path.join(out_dir, "equity_curve.png")):
            h.append('<div class="card eq" style="margin-top:14px"><img src="equity_curve.png" alt="Equity curve"></div>')
        for title, key in (("Best trades", "best"), ("Worst trades", "worst")):
            items = [i for i in bt.get(key, []) if os.path.exists(os.path.join(out_dir, "charts", i["img"]))]
            if items:
                h.append(f"<h2>{title}</h2><div class='grid charts'>")
                for i in items:
                    cls = "good" if i["R"] > 0 else "bad"
                    h.append(f'<div class="card"><h3>{_e(i["Stock"])} <span class="{cls}">{i["R"]:+.2f}R · {i["ReturnPct"]:+.1f}%</span></h3>'
                             f'<a href="charts/{_e(i["img"])}"><img loading="lazy" src="charts/{_e(i["img"])}" alt=""></a></div>')
                h.append("</div>")
        h.append('<p style="margin-top:10px"><a class="dl" href="backtest_trades.csv">All backtest trades (CSV)</a></p>')
    else:
        h.append('<div class="card empty">Backtest not run yet.</div>')

    # ---- manual checks + disclaimer
    h.append('<h2>Before you enter any trade</h2><div class="grid two">'
             '<div class="card"><b>Check manually</b><ul class="chk"><li>Pledged % on Screener.in (not available in this data)</li>'
             '<li>News of the last 1–2 months: SEBI notices, promoter selling, auditor resignation</li>'
             '<li>Quarterly results date within the next 20 days</li><li>Look at the chart yourself once</li></ul></div>'
             '<div class="card"><b>Trade rules used</b><ul class="chk">'
             f'<li>Stop-loss: 10-day swing low or {config.SL_PERCENT}% below, whichever is closer</li>'
             f'<li>Target: 1:{config.RR:g} risk-reward</li><li>Max hold: {config.HOLD_DAYS} trading days</li>'
             f'<li>Risk per trade: {config.RISK_PER_TRADE*100:g}% of capital</li></ul></div></div>')
    h.append('<div class="note" style="margin-top:18px">This is an educational tool, not financial advice. Data comes from yfinance and may be '
             'delayed or incomplete. Backtest covers technical rules only and uses today\'s Nifty 500 list (survivorship bias). '
             'Past results do not guarantee future returns.</div>')
    h.append("</div></main><footer>Generated by nifty500-20day-screener</footer></body></html>")

    path = os.path.join(site_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(h))
    return path

# ---------------- main ----------------
def _save(df, name):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    p = os.path.join(config.OUTPUT_DIR, name)
    df.to_csv(p, index=False)
    return p


def _save_json(obj, name):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(config.OUTPUT_DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def cmd_scan(a):
    tickers = get_nifty500()
    print("మొత్తం స్టాక్స్:", len(tickers))
    prices = download_prices(tickers, "2y")
    nifty = download_index("2y")
    up = bool(market_uptrend(nifty).iloc[-1])
    print("Nifty 50 అప్‌ట్రెండ్:", "అవును" if up else "కాదు (కొత్త ఎంట్రీలు తప్పించడం మంచిది)")

    meta = {"date": datetime.now().strftime("%d %b %Y, %H:%M"), "nifty_up": up,
            "universe": len(prices), "technical_passed": 0, "final": 0}

    tech = technical_scan(prices)
    print("టెక్నికల్స్ పాస్:", len(tech))
    meta["technical_passed"] = len(tech)
    if tech.empty:
        print("ఈరోజు ఏ స్టాక్ షరతులు పాస్ కాలేదు.")
        _save_json(meta, "scan_meta.json")
        return

    if a.no_fund:
        final = tech
    else:
        rows = []
        for _, r in tech.iterrows():
            try:
                f = fundamental_check(r["Stock"])
            except Exception:
                f = {"Fund_Pass": False, "Failed": "no data"}
            rows.append({**r.to_dict(), **f})
            time.sleep(0.5)
        res = pd.DataFrame(rows)
        _save(res, "technical_passed_with_fundamentals.csv")
        final = res[res["Fund_Pass"] == True]  # noqa: E712

    meta["final"] = len(final)
    _save(final, "final_picks.csv")
    _save_json(meta, "scan_meta.json")
    print("\n===== ఫైనల్ షార్ట్‌లిస్ట్ =====")
    print(final.to_string(index=False) if len(final) else "ఏదీ లేదు (CSV చూడండి)")

    for _, r in final.head(a.max_charts).iterrows():
        sym = r["Stock"] + ".NS"
        p = plot_stock(sym, prices[sym], os.path.join(config.OUTPUT_DIR, "charts"),
                              levels=(r["StopLoss"], r["Target"]))
        print("చార్ట్:", p)

    print("\nమీరు చేయాల్సినవి: Pledged % (Screener.in), గత 1-2 నెలల న్యూస్, చార్ట్ ఒకసారి చూడటం.")
    print("ఇది ఆర్థిక సలహా కాదు.")


def cmd_chart(a):
    sym = a.symbol.upper().replace(".NS", "") + ".NS"
    prices = download_prices([sym], "2y")
    if sym not in prices:
        raise SystemExit("డేటా దొరకలేదు: " + sym)
    p = plot_stock(sym, prices[sym], os.path.join(config.OUTPUT_DIR, "charts"))
    print("చార్ట్ సేవ్ అయింది:", p)


def cmd_backtest(a):
    tickers = get_nifty500()
    if a.limit:
        tickers = tickers[:a.limit]
    period = f"{a.years + 1}y"
    prices = download_prices(tickers, period)
    nifty_ok = None
    if a.market_filter:
        nifty_ok = market_uptrend(download_index(period))
    trades = run_backtest(prices, nifty_ok, a.hold_days)
    if trades.empty:
        print("ఏ ట్రేడ్ రాలేదు.")
        return
    _save(trades, "backtest_trades.csv")
    stats, eq = summarize(trades)
    print("\n===== బ్యాక్‌టెస్ట్ ఫలితం =====")
    for k, v in stats.items():
        print(f"{k:38s} {v}")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    if len(eq):
        print("Equity చార్ట్:", plot_equity(eq, os.path.join(config.OUTPUT_DIR, "equity_curve.png")))

    # ఉత్తమ/చెత్త ట్రేడ్ చార్ట్స్ (ఎంట్రీ ▲, ఎగ్జిట్ ▼ మార్కర్స్‌తో)
    closed = trades[trades["Reason"] != "OPEN"].sort_values("R")
    summary = {"stats": stats, "years": a.years, "stocks": len(prices),
               "market_filter": bool(a.market_filter), "best": [], "worst": []}
    for key, part in (("worst", closed.head(2)), ("best", closed.tail(2).iloc[::-1])):
        for _, r in part.iterrows():
            sym = r["Stock"] + ".NS"
            fn = f"bt_{r['Stock']}_{key}.png"
            try:
                plot_stock(sym, prices[sym], os.path.join(config.OUTPUT_DIR, "charts"),
                                  bars=min(400, len(prices[sym]) - 1), trades=trades, filename=fn)
                summary[key].append({"Stock": r["Stock"], "R": float(r["R"]),
                                     "ReturnPct": float(r["ReturnPct"]), "img": fn})
            except Exception as e:
                print("చార్ట్ ఫెయిల్:", sym, e)
    _save_json(summary, "backtest_summary.json")
    print("\nగమనిక: ఇది టెక్నికల్ షరతుల బ్యాక్‌టెస్ట్ మాత్రమే. గత ఫలితాలు భవిష్యత్తుకు గ్యారెంటీ కాదు.")


def cmd_report(a):
    print("రిపోర్ట్ సిద్ధం:", build_report(config.OUTPUT_DIR, a.site))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="ఈరోజు స్కాన్")
    s.add_argument("--no-fund", action="store_true", help="ఫండమెంటల్ చెక్ వదిలేయి (వేగంగా)")
    s.add_argument("--max-charts", type=int, default=15)
    s.set_defaults(fn=cmd_scan)

    c = sub.add_parser("chart", help="ఒక స్టాక్ చార్ట్ (ట్రెండ్ లైన్స్‌తో)")
    c.add_argument("symbol")
    c.set_defaults(fn=cmd_chart)

    b = sub.add_parser("backtest", help="బ్యాక్‌టెస్ట్")
    b.add_argument("--years", type=int, default=3)
    b.add_argument("--limit", type=int, default=0, help="మొదటి N స్టాక్స్ మాత్రమే (వేగం కోసం)")
    b.add_argument("--market-filter", action="store_true", help="Nifty అప్‌ట్రెండ్‌లో ఉన్నప్పుడే ఎంట్రీ")
    b.add_argument("--hold-days", type=int, default=config.HOLD_DAYS)
    b.set_defaults(fn=cmd_backtest)

    r = sub.add_parser("report", help="HTML రిపోర్ట్ (site/index.html)")
    r.add_argument("--site", default="site")
    r.set_defaults(fn=cmd_report)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
