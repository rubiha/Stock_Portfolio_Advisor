"""Stock universe and price history: download once a day, store in data/, load fast.

Files written by refresh():
    data/prices.parquet   daily closes in US dollars (dates x tickers), split/dividend adjusted
    data/stocks.csv       one row per stock: Ticker, name, sector, market, market cap ($)
    data/meta.json        when the data was refreshed and what it contains

The universe follows the notebook's survey (Block 1): every NASDAQ and NYSE stock above a
market-cap floor (from the exchange screener), plus a curated list of large Tel Aviv stocks.
Tel Aviv prices (quoted in agorot) are converted to dollars, so every return in the app is in USD.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
PRICES_FILE = DATA_DIR / "prices.parquet"
STOCKS_FILE = DATA_DIR / "stocks.csv"
META_FILE = DATA_DIR / "meta.json"

MIN_CAP_USD = 10e9           # US stocks below this company value are left out of the stored data
MIN_PRICE_USD = 5.0
HISTORY = "5y"
BLACKLIST = {"TSEM.TA"}      # also listed on NASDAQ as TSEM
BENCHMARKS = {"SPY": "S&P 500 (SPY)", "QQQ": "Nasdaq-100 (QQQ)", "^TA125.TA": "Tel Aviv 125 (in $)"}
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9"}

# Large Tel Aviv stocks (from the notebook's TASE list) with their sectors.
TASE = {
    "ESLT.TA": ("Elbit Systems", "Industrials"), "ICL.TA": ("ICL Group", "Basic Materials"),
    "NVMI.TA": ("Nova", "Technology"), "CAMT.TA": ("Camtek", "Technology"), "NICE.TA": ("NICE", "Technology"),
    "TEVA.TA": ("Teva Pharmaceutical", "Health Care"), "ELAL.TA": ("El Al Israel Airlines", "Industrials"),
    "AZRG.TA": ("Azrieli Group", "Real Estate"), "FIBI.TA": ("First International Bank", "Finance"),
    "LUMI.TA": ("Bank Leumi", "Finance"), "POLI.TA": ("Bank Hapoalim", "Finance"),
    "DSCT.TA": ("Israel Discount Bank", "Finance"), "MZTF.TA": ("Mizrahi Tefahot Bank", "Finance"),
    "BEZQ.TA": ("Bezeq", "Telecommunications"), "PHOE.TA": ("Phoenix Holdings", "Finance"),
    "HARL.TA": ("Harel Insurance", "Finance"), "MMHD.TA": ("Menora Mivtachim", "Finance"),
    "MLSR.TA": ("Melisron", "Real Estate"), "BIG.TA": ("Big Shopping Centers", "Real Estate"),
    "AMOT.TA": ("Amot Investments", "Real Estate"), "NVPT.TA": ("Navitas Petroleum", "Energy"),
    "NWMD.TA": ("NewMed Energy", "Energy"), "SPEN.TA": ("Shapir Engineering", "Industrials"),
    "ILCO.TA": ("Israel Corporation", "Basic Materials"), "ORA.TA": ("Ormat Technologies", "Utilities"),
    "ENGR.TA": ("Energix", "Utilities"), "STRS.TA": ("Strauss Group", "Consumer Staples"),
    "SAE.TA": ("Shufersal", "Consumer Staples"),
}


# ---------------------------------------------------------------- universe
def _money(s) -> float:
    t = str(s or "").replace("$", "").replace(",", "").strip().upper()
    mult = 1.0
    if t and t[-1] in "TBMK":
        mult, t = {"T": 1e12, "B": 1e9, "M": 1e6, "K": 1e3}[t[-1]], t[:-1]
    try:
        return float(t) * mult
    except ValueError:
        return 0.0


def _screener(exchange: str) -> pd.DataFrame:
    """NASDAQ's public stock screener: symbol, name, price, market cap, sector for one exchange."""
    url = f"https://api.nasdaq.com/api/screener/stocks?tableonly=true&download=true&limit=25000&exchange={exchange}"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            d = (r.json() or {}).get("data") or {}
            rows = d.get("rows") or (d.get("table") or {}).get("rows") or []
            out = pd.DataFrame([{
                "Ticker": (x.get("symbol") or "").strip(), "name": (x.get("name") or "").strip(),
                "sector": (x.get("sector") or "").strip() or "Unknown", "cap": _money(x.get("marketCap")),
                "price": _money(x.get("lastsale")), "market": exchange.upper()} for x in rows])
            if len(out):
                return out
        except Exception as exc:                                    # retry, then give up on this exchange
            log.warning("screener %s attempt %d: %s", exchange, attempt + 1, exc)
            time.sleep(3 * (attempt + 1))
    return pd.DataFrame()


def _wikipedia_sp500() -> pd.DataFrame:
    """Fallback when the screener is unreachable: the S&P 500 list (no market caps)."""
    r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                     headers={**HEADERS, "Accept": "text/html"}, timeout=30)
    r.raise_for_status()
    t = pd.read_html(StringIO(r.text))[0]
    return pd.DataFrame({"Ticker": t["Symbol"].astype(str).str.replace(".", "-", regex=False),
                         "name": t["Security"], "sector": t["GICS Sector"], "cap": np.nan,
                         "price": np.nan, "market": "S&P 500"})


def universe(min_cap: float = MIN_CAP_USD) -> pd.DataFrame:
    frames = [_screener("nasdaq"), _screener("nyse")]
    us = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
    if len(us):
        us = us[~us["Ticker"].str.contains(r"[\^/$ ]", regex=True) & (us["Ticker"] != "")]
        us = us[(us["cap"] >= min_cap) & (us["price"] >= MIN_PRICE_USD)]
        us["Ticker"] = us["Ticker"].str.replace(".", "-", regex=False)      # BRK.B -> BRK-B (Yahoo style)
    else:
        log.warning("screener unreachable: falling back to the S&P 500 list")
        us = _wikipedia_sp500()
    il = pd.DataFrame([{"Ticker": t, "name": n, "sector": s, "cap": np.nan, "price": np.nan, "market": "TASE"}
                       for t, (n, s) in TASE.items()])
    u = pd.concat([us, il], ignore_index=True).drop_duplicates("Ticker")
    return u[~u["Ticker"].isin(BLACKLIST)].reset_index(drop=True)


# ---------------------------------------------------------------- prices
def _closes(tickers: list[str], period: str = HISTORY, batch: int = 100) -> pd.DataFrame:
    """Adjusted daily closes for many tickers, in batches, with retries for the ones that failed."""
    import yfinance as yf

    def grab(chunk):
        df = yf.download(chunk, period=period, interval="1d", auto_adjust=True, progress=False,
                         threads=True, group_by="column")
        if df is None or df.empty:
            return pd.DataFrame()
        close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": chunk[0]})
        return close.dropna(how="all", axis=1)

    out, missing = [], []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        try:
            got = grab(chunk)
        except Exception as exc:
            log.warning("batch %d failed: %s", i // batch, exc)
            got = pd.DataFrame()
        out.append(got)
        missing += [t for t in chunk if t not in got.columns]
        log.info("prices: %d / %d", min(i + batch, len(tickers)), len(tickers))
        time.sleep(1.0)
    if missing:                                                   # one slower second pass
        time.sleep(5)
        for i in range(0, len(missing), 25):
            try:
                out.append(grab(missing[i:i + 25]))
            except Exception as exc:
                log.warning("retry failed: %s", exc)
            time.sleep(2)
    px = pd.concat([o for o in out if len(o)], axis=1)
    px = px.loc[:, ~px.columns.duplicated()]
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    return px.sort_index()


def _one_calendar(px: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Drop days on which fewer than half the stocks traded (e.g. Sundays when only Tel Aviv is open)."""
    share = px.notna().sum(axis=1) / px.notna().any().sum()
    return px.loc[share >= min_share]


def refresh(min_cap: float = MIN_CAP_USD) -> pd.DataFrame:
    """Download everything and write the data files. Returns the stock table."""
    DATA_DIR.mkdir(exist_ok=True)
    u = universe(min_cap)
    log.info("universe: %d stocks", len(u))
    tickers = u["Ticker"].tolist() + list(BENCHMARKS) + ["ILS=X"]
    px = _closes(tickers)
    if px.empty or px.shape[1] < 20:
        raise RuntimeError(f"price download returned only {px.shape[1]} series")
    # Tel Aviv: agorot -> shekels -> dollars (ILS=X is shekels per dollar)
    fx = px.pop("ILS=X").ffill().bfill() if "ILS=X" in px else None
    ta = [c for c in px.columns if c.endswith(".TA")]
    if fx is not None and ta:
        px[ta] = px[ta].div(100.0).div(fx, axis=0)
    else:
        px = px.drop(columns=ta)
    px = _one_calendar(px).astype("float32")
    u = u[u["Ticker"].isin(px.columns)].copy()
    u["last_price_usd"] = [float(px[t].dropna().iloc[-1]) for t in u["Ticker"]]
    tmp = PRICES_FILE.with_suffix(".tmp")
    px.to_parquet(tmp, compression="zstd")
    tmp.replace(PRICES_FILE)
    u.to_csv(STOCKS_FILE, index=False)
    meta = {"refreshed": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "last_date": px.index[-1].strftime("%Y-%m-%d"), "first_date": px.index[0].strftime("%Y-%m-%d"),
            "stocks": int(len(u)), "benchmarks": [b for b in BENCHMARKS if b in px.columns],
            "min_cap_usd": min_cap}
    META_FILE.write_text(json.dumps(meta, indent=1))
    return u


def load():
    """(prices, stocks, meta) or (None, None, {}) if the data has not been created yet."""
    if not (PRICES_FILE.exists() and STOCKS_FILE.exists()):
        return None, None, {}
    px = pd.read_parquet(PRICES_FILE)
    px.index = pd.to_datetime(px.index)
    stocks = pd.read_csv(STOCKS_FILE)
    meta = json.loads(META_FILE.read_text()) if META_FILE.exists() else {}
    return px, stocks, meta


def age_hours(meta: dict) -> float:
    try:
        t = datetime.fromisoformat(meta["refreshed"])
        return (datetime.now(timezone.utc) - t).total_seconds() / 3600
    except Exception:
        return float("inf")
