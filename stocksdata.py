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
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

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
def _closes(tickers: list[str], period: str = HISTORY, batch: int = 100, start: str | None = None) -> pd.DataFrame:
    """Adjusted daily closes for many tickers, in batches, with retries for the ones that failed."""
    import yfinance as yf

    def grab(chunk):
        when = {"start": start} if start else {"period": period}
        df = yf.download(chunk, **when, interval="1d", auto_adjust=True, progress=False,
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
    if not any(len(o) for o in out):
        raise RuntimeError("no prices downloaded (Yahoo may be limiting requests; will try again later)")
    px = pd.concat([o for o in out if len(o)], axis=1)
    px = px.loc[:, ~px.columns.duplicated()]
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    return px.sort_index()


def _one_calendar(px: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Drop days on which fewer than half the stocks traded (e.g. Sundays when only Tel Aviv is open)."""
    share = px.notna().sum(axis=1) / px.notna().any().sum()
    return px.loc[share >= min_share]


# ---------------------------------------------------------------- market hours
# Regular sessions (local time). Tel Aviv trades Monday-Friday since January 2026, shorter on Fridays.
# Public holidays are not listed: on a holiday an update simply finds no new prices.
MARKETS = {
    "US":   {"tz": "America/New_York", "open": (9, 30),
             "close": {0: (16, 0), 1: (16, 0), 2: (16, 0), 3: (16, 0), 4: (16, 0)}, "extra": ["SPY", "QQQ"]},
    "TASE": {"tz": "Asia/Jerusalem", "open": (9, 59),
             "close": {0: (17, 30), 1: (17, 30), 2: (17, 30), 3: (17, 30), 4: (14, 0)},
             "extra": ["^TA125.TA", "ILS=X"]},
}
SETTLE_MINUTES = 20          # after the close, wait this long, then take the final closing prices
UPDATE_EVERY_HOURS = 1.0     # while a market is open, update its prices this often
LIST_EVERY_DAYS = 7          # how often the list of US stocks (company value >= $10B) is checked
KEEP_YEARS = 5


def market_of(ticker: str) -> str:
    return "TASE" if ticker.endswith(".TA") else "US"


def market_status(market: str, now: datetime | None = None):
    """(open now?, time of the last completed session's close + settle time, in UTC)."""
    m = MARKETS[market]
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo(m["tz"]))
    is_open, last_close = False, None
    for back in range(0, 10):
        day = (local - timedelta(days=back)).date()
        if day.weekday() not in m["close"]:
            continue
        opens = datetime(day.year, day.month, day.day, *m["open"], tzinfo=local.tzinfo)
        closes = datetime(day.year, day.month, day.day, *m["close"][day.weekday()], tzinfo=local.tzinfo)
        settled = closes + timedelta(minutes=SETTLE_MINUTES)
        if back == 0 and opens <= local < settled:
            is_open = True
        if settled <= local:
            last_close = settled.astimezone(timezone.utc)
            break
    return is_open, last_close


def _time(stamp):
    try:
        t = datetime.fromisoformat(stamp)
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def markets_due(meta: dict, now: datetime | None = None) -> list[str]:
    """Markets whose prices should be updated now: every hour while the market is open, once more
    after it closes (final prices), and straight away if a whole session is missing."""
    now = now or datetime.now(timezone.utc)
    due = []
    for mk in MARKETS:
        last = _time((meta.get("updated") or {}).get(mk)) or _time(meta.get("refreshed"))
        is_open, last_close = market_status(mk, now)
        if last is None or (last_close and last < last_close):
            due.append(mk)
        elif is_open and (now - last).total_seconds() >= UPDATE_EVERY_HOURS * 3600:
            due.append(mk)
    return due


# ---------------------------------------------------------------- writing the files
def _to_usd(px: pd.DataFrame) -> pd.DataFrame:
    """Tel Aviv: agorot -> shekels -> dollars (ILS=X is shekels per dollar)."""
    fx = px.pop("ILS=X").ffill().bfill() if "ILS=X" in px else None
    ta = [c for c in px.columns if c.endswith(".TA")]
    if fx is not None and fx.notna().any() and ta:
        px[ta] = px[ta].div(100.0).div(fx.reindex(px.index).ffill().bfill(), axis=0)
    else:
        px = px.drop(columns=ta)
    return px


def _tidy_calendar(px: pd.DataFrame) -> pd.DataFrame:
    """Drop old days on which fewer than half the stocks traded (Sundays when only Tel Aviv was open
    before 2026). The last week is left alone: today's row may so far hold one market's prices only."""
    recent = px.index >= px.index[-1] - pd.Timedelta(days=7)
    share = px.notna().sum(axis=1) / max(px.notna().any().sum(), 1)
    return px.loc[recent | (share >= 0.5)]


def _write(px: pd.DataFrame, u: pd.DataFrame, meta: dict) -> pd.DataFrame:
    px = px.loc[px.index >= px.index[-1] - pd.Timedelta(days=365 * KEEP_YEARS + 7)]
    px = _tidy_calendar(px.sort_index()).astype("float32")
    u = u[u["Ticker"].isin(px.columns)].copy()
    u["last_price_usd"] = [float(px[t].dropna().iloc[-1]) for t in u["Ticker"]]
    tmp = PRICES_FILE.with_suffix(".tmp")
    px.to_parquet(tmp, compression="zstd")
    tmp.replace(PRICES_FILE)
    u.to_csv(STOCKS_FILE, index=False)
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    meta = {**meta, "refreshed": now, "last_date": px.index[-1].strftime("%Y-%m-%d"),
            "first_date": px.index[0].strftime("%Y-%m-%d"), "stocks": int(len(u)),
            "benchmarks": [b for b in BENCHMARKS if b in px.columns]}
    META_FILE.write_text(json.dumps(meta, indent=1))       # written last: readers key on this file
    return u


def _readjust(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Prices are adjusted for splits and dividends backwards from the newest day, so after a split or a
    dividend Yahoo's whole history shifts by a constant factor. Instead of downloading the history again,
    compare the overlapping days and rescale the stored history of that stock by the same factor."""
    old = old.copy()
    common = [c for c in new.columns if c in old.columns]
    for c in common:
        o = old[c].dropna()
        if o.empty:
            continue
        days = new.index.intersection(o.index[:-1])          # the stored last day may be a mid-session price
        if len(days) == 0:
            continue
        ratio = (new.loc[days, c] / o.loc[days]).replace([np.inf, -np.inf], np.nan).dropna()
        if len(ratio):
            f = float(ratio.median())
            if np.isfinite(f) and f > 0 and abs(f - 1) > 5e-4:
                old[c] = old[c] * f
                log.info("%s: history rescaled by %.4f (split or dividend)", c, f)
    return old


def refresh(min_cap: float = MIN_CAP_USD, markets: list[str] | None = None) -> pd.DataFrame:
    """Bring the data files up to date and return the stock table.
    First time: the stock list and 5 years of prices. After that only new prices are appended, for
    the markets given (default: the ones markets_due() says are due), plus full history only for stocks
    that newly join the list."""
    DATA_DIR.mkdir(exist_ok=True)
    old_px, old_u, meta = load()
    now = datetime.now(timezone.utc)
    stamp = now.isoformat(timespec="minutes")
    if old_px is None:                                       # first run: everything
        u = universe(min_cap)
        px = _closes(u["Ticker"].tolist() + list(BENCHMARKS) + ["ILS=X"])
        if px.empty or px.shape[1] < 20:
            raise RuntimeError(f"price download returned only {px.shape[1]} series")
        return _write(_to_usd(px), u, {"min_cap_usd": min_cap, "list_checked": stamp,
                                       "updated": {m: stamp for m in MARKETS}})

    markets = markets if markets is not None else markets_due(meta, now)
    if not markets:
        return old_u
    u = old_u
    tickers = [t for t in u["Ticker"] if market_of(t) in markets]
    extras = [x for m in markets for x in MARKETS[m]["extra"]]
    cols = [c for c in tickers + extras if c in old_px.columns]
    last_seen = old_px[cols].apply(lambda s: s.last_valid_index()).dropna().min() if cols else old_px.index[-1]
    start = (pd.Timestamp(last_seen) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    new = _closes(tickers + extras, start=start)
    if "TASE" in markets and "ILS=X" not in new:
        new = new.drop(columns=[c for c in new.columns if c.endswith(".TA")])
    new = _to_usd(new)
    if new.shape[1] < 0.5 * max(len(tickers), 1):
        raise RuntimeError(f"update returned only {new.shape[1]} of {len(tickers)} stocks")
    new = new[[c for c in new.columns if c in old_px.columns]]
    px = new.combine_first(_readjust(old_px, new))              # newest prices win, history kept
    log.info("appended %s: %d stocks, last date %s", "+".join(markets), new.shape[1], new.index[-1].date())

    # Now and then: stocks that newly reached the size limit join (their history is downloaded once).
    if "US" in markets and (_time(meta.get("list_checked")) is None
                            or now - _time(meta["list_checked"]) > timedelta(days=LIST_EVERY_DAYS)):
        try:
            fresh = universe(min_cap)
            if len(fresh) > 0.5 * len(u):
                added = fresh[~fresh["Ticker"].isin(px.columns)]
                if len(added):
                    hist = _closes(added["Ticker"].tolist() + (["ILS=X"] if added["market"].eq("TASE").any() else []))
                    hist = _to_usd(hist)
                    px = px.join(hist[[c for c in hist.columns if c not in px.columns]], how="outer")
                    log.info("added %d new stocks", hist.shape[1])
                u = fresh
                meta = {**meta, "list_checked": stamp}
        except Exception as exc:                             # keep the current list
            log.warning("stock list check skipped: %s", exc)

    meta = {**meta, "updated": {**(meta.get("updated") or {}), **{m: stamp for m in markets}}}
    return _write(px, u, meta)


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
