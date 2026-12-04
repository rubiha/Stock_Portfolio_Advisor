"""Stock portfolio builder: rank stocks on the criteria you choose, see the top performers,
and get a suggested diversified portfolio. Based on the 'Stock Survey & Portfolio Model' notebook."""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import pandas as pd
import streamlit as st

import stocksdata
from analysis import CRITERIA, WEIGHTINGS, build_portfolio, metrics_at, months_to_days, path_stats, \
    portfolio_path, rank_table, walk_forward
from charts import AVG, BENCH, PORTFOLIO, corr_fig, growth_fig, scatter_fig, sector_fig

st.set_page_config(page_title="Stock portfolio builder", page_icon="📊", layout="wide")

RETRY_AFTER_MINUTES = 30      # after a failed update, wait this long before trying again
# When to update (hourly while a market is open, once after its close) is set in stocksdata.py.
WINDOWS = {"3 months": 3, "6 months": 6, "1 year": 12, "18 months": 18, "2 years": 24, "3 years": 36, "Custom": None}


def setting(name: str, default: str = "") -> str:
    """Read a value from Streamlit secrets, then environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


# Visitor counter: a free hits.sh badge. Set COUNTER_KEY in Secrets to your app's address; "off" hides it.
COUNTER_KEY = setting("COUNTER_KEY", "stock-portfolio-builder.streamlit.app").removeprefix("https://").strip("/")
COUNTER_BADGE = ("" if COUNTER_KEY.lower() == "off" else
                 f"![visitors](https://hits.sh/{COUNTER_KEY}.svg?view=today-total&label=visitors%20today%20%2F%20total"
                 f"&color=257de0&labelColor=555555)")
DONATE = [(label, setting(key)) for label, key in
          [("☕ Buy Me a Coffee", "BMC_URL"), ("💙 PayPal", "PAYPAL_URL"), ("🎗 Patreon", "PATREON_URL")]]
DISCLAIMER = ("**This is not investment advice.** It is an educational tool that only looks at past prices, "
              "and past performance does not predict future returns. Stocks can lose value. Do your own research "
              "and consult a licensed investment advisor before you buy or sell anything.")


# ---------------------------------------------------------------- data (shared by all visitors)
@st.cache_resource
def _refresher() -> dict:
    """One shared record of the background refresh, for every visitor of this app instance."""
    return {"lock": threading.Lock(), "thread": None, "last_try": 0.0, "error": None}


def _background_refresh(state: dict, markets: list) -> None:
    try:
        stocksdata.refresh(markets=markets)
        state["error"] = None
    except Exception as exc:                       # keep serving the data we have
        state["error"] = str(exc)[:200]
    finally:
        _load.clear()                              # the next page view reads the new files


def start_refresh_if_stale(meta: dict) -> list:
    """Append new prices in a background thread for each market that is due (hourly while it is open,
    once after the close). Visitors keep seeing the current data meanwhile. Returns the markets updating."""
    state = _refresher()
    with state["lock"]:
        if state["thread"] is not None and state["thread"].is_alive():
            return state.get("markets", [])
        due = stocksdata.markets_due(meta)
        if not due or time.time() - state["last_try"] < RETRY_AFTER_MINUTES * 60:
            return []
        state["last_try"], state["markets"] = time.time(), due
        state["thread"] = threading.Thread(target=_background_refresh, args=(state, due), daemon=True)
        state["thread"].start()
        return due


@st.cache_resource(show_spinner="Loading stock prices…")
def _load(file_stamp: float):
    return stocksdata.load()


def get_data():
    stamp = stocksdata.META_FILE.stat().st_mtime if stocksdata.META_FILE.exists() else 0.0
    px, stocks, meta = _load(stamp)
    if px is None:                                  # no data at all yet: must download now (a few minutes)
        with st.spinner("Downloading prices for the first time. This takes a few minutes…"):
            try:
                stocksdata.refresh()
                _load.clear()
                px, stocks, meta = _load(stocksdata.META_FILE.stat().st_mtime)
            except Exception as exc:
                meta = {**meta, "error": str(exc)[:200]}
    return px, stocks, meta


@st.cache_data(ttl=6 * 3600, max_entries=32, show_spinner="Measuring every stock…")
def get_metrics(tickers: tuple, L: int, S: int, rf: float, key):
    px, _, _ = get_data()
    return metrics_at(px[list(tickers)], len(px) - 1, L, S, rf)


@st.cache_data(ttl=6 * 3600, max_entries=16, show_spinner="Replaying the recipe on past periods…")
def get_walk_forward(tickers: tuple, L, S, H, n, rf, weights: tuple, filters: tuple, p: tuple, bench, key):
    px, stocks, _ = get_data()
    sectors = dict(zip(stocks["Ticker"], stocks["sector"]))
    cols = list(tickers) + ([bench] if bench not in tickers else [])
    return walk_forward(px[cols], sectors, L, S, H, n, rf, dict(weights), dict(filters), dict(p), bench)


px, stocks, meta = get_data()

# ---------------------------------------------------------------- header
st.title("Stock portfolio builder")
st.markdown("Rank stocks on what matters to you, see the top performers, and get a suggested diversified portfolio.")
donate_links = " · ".join(f"[{label}]({url})" for label, url in DONATE if url)
if px is None:
    st.error("The price data could not be loaded right now. Please try again later."
             + (f"\n\n`{meta.get('error')}`" if meta.get("error") else ""))
    st.stop()
st.caption(f"Prices up to **{meta.get('last_date', '?')}** · refreshed {str(meta.get('refreshed', '?'))[:16]} UTC · "
           f"{len(stocks)} stocks (US above ${meta.get('min_cap_usd', 10e9) / 1e9:.0f}B company value, "
           f"plus large Tel Aviv stocks) · all returns in US dollars · source: Yahoo Finance, NASDAQ screener")
refreshing = start_refresh_if_stale(meta)
age = stocksdata.age_hours(meta)
if refreshing:
    names = " and ".join({"US": "US", "TASE": "Tel Aviv"}[m] for m in refreshing)
    st.caption(f"🔄 Adding the latest {names} prices in the background. Reload the page in a minute to see them.")
if age > 48 and not refreshing:
    st.info(f"The prices were last refreshed {age / 24:.0f} days ago. The daily update may have stopped: "
            "see 'If the data stops updating' in DEPLOY.md in the GitHub repository.", icon="🕒")
st.warning(DISCLAIMER, icon="⚠️")
if donate_links:
    st.markdown(f"**Find this useful? Help keep it free:** {donate_links}")

benchmarks = [b for b in meta.get("benchmarks", []) if b in px.columns] or ["SPY"]
sectors_all = sorted(stocks["sector"].fillna("Unknown").unique())

# ---------------------------------------------------------------- controls
with st.sidebar:
    st.header("1 · Which stocks")
    markets = st.multiselect("Markets", ["US (NASDAQ + NYSE)", "Israel (Tel Aviv)"],
                             ["US (NASDAQ + NYSE)", "Israel (Tel Aviv)"])
    min_cap = st.slider("Minimum company value, US stocks ($ billions)", 10, 500, 10, step=10)
    sector_pick = st.multiselect("Sectors (empty = all)", sectors_all)

    st.header("2 · How to rank them")
    preset = st.radio("Look-back window", list(WINDOWS), index=4, horizontal=True,
                      help="Performance is measured over this period, ending at the latest price.")
    months = WINDOWS[preset]
    custom_days = None
    if months is None:
        max_days = int((px.index[-1] - px.index[0]).days) - 1
        custom_days = int(st.number_input("Look-back window in days (calendar days)", 30, max_days, 365, step=1,
                                          help=f"Any number from 30 to {max_days:,}. 365 = one year."))
    crit = st.multiselect("Ranking criteria", list(CRITERIA), ["sharpe", "cum"],
                          format_func=lambda k: CRITERIA[k][0],
                          help="Each stock gets a 0-100 score: the weighted average of its rank on each criterion.")
    weights = {}
    if crit:
        with st.expander("Importance of each criterion", expanded=len(crit) > 1):
            for k in crit:
                weights[k] = st.slider(CRITERIA[k][0], 0, 100, 50, step=5, key=f"w_{k}", help=CRITERIA[k][2])
    if not any(weights.values()):
        weights = {"sharpe": 50}
    mom_months = 2
    if "momentum" in crit:
        mom_months = st.slider("Recent momentum: last N months", 1, 6, 2)
    with st.expander("Must-pass filters"):
        min_cum = st.number_input("Minimum cumulative gain in the window (%)", -100, 1000, 0, step=5)
        use_dd = st.checkbox("Limit the worst fall", False)
        max_dd = st.slider("Worst fall no deeper than (%)", 10, 90, 40, step=5, disabled=not use_dd)
        min_sharpe = st.number_input("Minimum Sharpe ratio", -5.0, 5.0, 0.0, step=0.1)
    rf = st.number_input("Risk-free rate for Sharpe (%/year)", 0.0, 15.0, 4.0, step=0.25) / 100

    st.header("3 · Portfolio")
    size = st.slider("Number of stocks", 3, 30, 12)
    weighting = st.selectbox("How to split the money", list(WEIGHTINGS), index=0, format_func=WEIGHTINGS.get)
    capital = st.number_input("Amount to invest ($)", 1000, 100_000_000, 100_000, step=5000)
    with st.expander("Diversification limits"):
        max_pair = st.slider("Max correlation between any two stocks", 0.30, 1.00, 0.80, step=0.05,
                             help="1 = off. Lower = holdings that move more independently.")
        max_avg = st.slider("Max average correlation of the portfolio", 0.20, 1.00, 0.50, step=0.05)
        max_sec = st.slider("Max stocks from one sector", 1, 30, 4)
        min_w, max_w = st.slider("Smallest / largest share of one stock (%)", 1, 50, (3, 20))
    bench = st.selectbox("Compare with", benchmarks, format_func=lambda b: stocksdata.BENCHMARKS.get(b, b))

    if donate_links or COUNTER_BADGE:
        st.divider()
    if donate_links:
        st.markdown("**Support this free tool**")
        for label, url in DONATE:
            if url:
                st.link_button(label, url, width="stretch")
    if COUNTER_BADGE:
        st.markdown(COUNTER_BADGE)

# ---------------------------------------------------------------- universe after filters
u = stocks.copy()
u["sector"] = u["sector"].fillna("Unknown")
keep = pd.Series(False, index=u.index)
if "US (NASDAQ + NYSE)" in markets:
    keep |= (u["market"] != "TASE") & (u["cap"].isna() | (u["cap"] >= min_cap * 1e9))
if "Israel (Tel Aviv)" in markets:
    keep |= u["market"] == "TASE"
if sector_pick:
    keep &= u["sector"].isin(sector_pick)
u = u[keep & u["Ticker"].isin(px.columns)]
if u.empty:
    st.info("No stocks match these choices. Pick at least one market and sector.")
    st.stop()
info = u.set_index("Ticker")
sectors = info["sector"].to_dict()

T = len(px)
if custom_days is not None:   # count the trading days in that many calendar days
    L = int((px.index > px.index[-1] - pd.Timedelta(days=custom_days)).sum())
else:
    L = months_to_days(months)
L = max(5, min(L, T - 2))
S = months_to_days(mom_months)
filters = {"min_cum": float(min_cum), "max_dd": float(max_dd) if use_dd else None, "min_sharpe": float(min_sharpe)}
p = {"size": int(size), "weighting": weighting, "max_pair": None if max_pair >= 1 else float(max_pair),
     "max_avg": None if max_avg >= 1 else float(max_avg), "max_per_sector": int(max_sec),
     "min_w": min_w / 100, "max_w": max_w / 100}
data_key = meta.get("refreshed")
tickers = tuple(u["Ticker"])

m = get_metrics(tickers, L, S, rf, data_key)
ranked = rank_table(m, weights, filters).join(info[["name", "sector", "market", "last_price_usd"]])
port, reasons, C = build_portfolio(px, ranked, sectors, T - 1, L, p)
t0 = T - 1 - L
start_date, end_date = px.index[t0].date(), px.index[-1].date()
crit_text = ", ".join(f"{CRITERIA[k][0]} ({v})" for k, v in weights.items() if v > 0)

st.markdown(f"**{len(tickers)} stocks** considered, **{len(ranked)}** pass the filters, ranked over "
            f"**{start_date} → {end_date}** by {crit_text}.")
if ranked.empty:
    st.info("No stock passes the filters. Loosen the must-pass filters or pick a longer window.")
    st.stop()

pct = lambda label, d=1: st.column_config.NumberColumn(label, format=f"%.{d}f%%")
COLS = {"rank": st.column_config.NumberColumn("Rank", format="%d"), "Ticker": "Ticker", "name": "Company",
        "sector": "Sector", "market": "Market", "score": st.column_config.NumberColumn("Score", format="%.0f"),
        "cum": pct("Cum. gain"), "cagr": pct("Per year"), "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
        "sortino": st.column_config.NumberColumn("Sortino", format="%.2f"), "vol": pct("Swing/yr"),
        "maxdd": pct("Worst fall"), "momentum": pct(f"Last {mom_months}m"), "pos_months": pct("Up months", 0),
        "calmar": st.column_config.NumberColumn("Return ÷ fall", format="%.2f")}


def show_table(df, extra=None, rows=None):
    d = df.copy()
    for c in ("cum", "cagr", "vol", "maxdd", "momentum", "pos_months", "weight"):
        if c in d:
            d[c] = d[c] * 100
    d = d.reset_index().rename(columns={"index": "Ticker"})
    cols = ["rank", "Ticker", "name", "sector"] + (extra or []) + ["score", "cum", "cagr", "sharpe", "sortino",
                                                                  "vol", "maxdd", "momentum", "pos_months", "calmar"]
    st.dataframe(d[cols].head(rows) if rows else d[cols], hide_index=True, width="stretch",
                 column_config={**COLS, **{"weight": pct("Weight"),
                                          "amount": st.column_config.NumberColumn("Amount ($)", format="$%,.0f"),
                                          "shares": st.column_config.NumberColumn("≈ Shares", format="%d"),
                                          "why": "Why not in the portfolio"}})


tab_top, tab_port, tab_check, tab_how = st.tabs(
    ["🏆 Top performers", "💼 Suggested portfolio", "🔁 Check on past data", "ℹ️ How it works"])

# ---------------------------------------------------------------- top performers
with tab_top:
    top = ranked.head(5)
    cols = st.columns(len(top))
    for i, (tk, r) in enumerate(top.iterrows()):
        cols[i].metric(f"#{i + 1} {tk}", f"{r['cum'] * 100:+.0f}%", f"Sharpe {r['sharpe']:.2f}", delta_color="off",
                       help=r["name"])
        cols[i].caption(f"{r['name']} · {r['sector']}")
    n_lines = st.slider("Stocks on the chart", 3, 8, 5)
    lines = {tk: px[tk].iloc[t0:].ffill().bfill() for tk in ranked.index[:n_lines]}
    lines[stocksdata.BENCHMARKS.get(bench, bench)] = px[bench].iloc[t0:].ffill().bfill()
    st.plotly_chart(growth_fig(lines, {stocksdata.BENCHMARKS.get(bench, bench): BENCH},
                               title=f"Top {n_lines} against {stocksdata.BENCHMARKS.get(bench, bench)}",
                               dash=(stocksdata.BENCHMARKS.get(bench, bench),)), width="stretch")
    st.markdown("#### Full ranking")
    show_table(ranked)
    st.download_button("⬇ Ranking (CSV)", ranked.reset_index().rename(columns={"index": "Ticker"})
                       .to_csv(index=False).encode("utf-8-sig"), file_name=f"stock_ranking_{end_date}.csv",
                       mime="text/csv")

# ---------------------------------------------------------------- suggested portfolio
with tab_port:
    if port.empty:
        st.info("No portfolio could be built with these limits. Loosen the diversification limits.")
    else:
        port = port.copy()
        port["amount"] = port["weight"] * capital
        port["shares"] = np.floor(port["amount"] / port["last_price_usd"]).fillna(0).astype(int)
        cash = 1 - port["weight"].sum()
        if len(port) < size:
            st.info(f"Only {len(port)} stocks fit within your diversification limits (you asked for {size}).")
        path = portfolio_path(px, port["weight"], t0, T - 1)
        bpath = px[bench].iloc[t0:].ffill().bfill()
        ps, bs = path_stats(path, rf), path_stats(bpath / bpath.iloc[0], rf)
        bname = stocksdata.BENCHMARKS.get(bench, bench)
        c = st.columns(4)
        c[0].metric("Gain over the window", f"{ps['cum'] * 100:+.1f}%", f"{(ps['cum'] - bs['cum']) * 100:+.1f} pts vs {bench}")
        c[1].metric("Sharpe ratio", f"{ps['sharpe']:.2f}", f"{ps['sharpe'] - bs['sharpe']:+.2f} vs {bench}")
        c[2].metric("Swing per year", f"{ps['vol'] * 100:.1f}%", f"{(ps['vol'] - bs['vol']) * 100:+.1f} pts vs {bench}",
                    delta_color="inverse")
        c[3].metric("Worst fall", f"{ps['maxdd'] * 100:.1f}%", f"{(ps['maxdd'] - bs['maxdd']) * 100:+.1f} pts vs {bench}")
        st.caption("These numbers are hindsight: the stocks were picked *because* they did well in this window. "
                   "See **Check on past data** for a fair test.")
        show_table(port.sort_values("weight", ascending=False), ["weight", "amount", "shares"])
        if cash > 0.001:
            st.caption(f"{cash * 100:.1f}% stays in cash because the largest-share limit can't be met with this few stocks.")
        st.plotly_chart(growth_fig({"Suggested portfolio": path, bname: bpath},
                                   {"Suggested portfolio": PORTFOLIO, bname: BENCH},
                                   title="The suggested mix over the look-back window (hindsight)", dash=(bname,)),
                        width="stretch")
        a, b = st.columns([3, 2])
        a.plotly_chart(corr_fig(C), width="stretch")
        b.plotly_chart(sector_fig(port), width="stretch")
        st.plotly_chart(scatter_fig(ranked, port.index.tolist()), width="stretch")
        skipped = ranked.loc[[t for t in ranked.index[: ranked.index.get_loc(port.index[-1]) + 1]
                              if t in reasons]].copy()
        if len(skipped):
            st.markdown("#### High-ranked stocks left out, and why")
            skipped["why"] = [reasons[t] for t in skipped.index]
            show_table(skipped, ["why"])
        out = port.reset_index().rename(columns={"index": "Ticker"})[
            ["Ticker", "name", "sector", "weight", "amount", "shares", "last_price_usd", "score", "cum", "sharpe"]]
        st.download_button("⬇ Portfolio (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"suggested_portfolio_{end_date}.csv", mime="text/csv")

# ---------------------------------------------------------------- walk-forward check
with tab_check:
    st.markdown("Would this recipe have worked before? At each past date the app picks a portfolio **using only "
                "the prices known on that date**, holds it, and measures what happened next. The next period "
                "starts with a fresh pick. A 0.10% trading cost is charged on every change.")
    a, b = st.columns(2)
    hold = a.select_slider("Hold each portfolio for", [1, 2, 3, 6], 3, format_func=lambda v: f"{v} months")
    n_per = b.slider("Number of past periods", 2, 24, 8)
    H = months_to_days(hold)
    wf = get_walk_forward(tickers, L, S, H, n_per, rf, tuple(sorted(weights.items())),
                          tuple(sorted(filters.items())), tuple(sorted(p.items())), bench, data_key)
    if wf is None:
        st.info("Not enough history for this look-back window. Pick a shorter window or fewer periods.")
    else:
        per = wf["periods"]
        bname = stocksdata.BENCHMARKS.get(bench, bench)
        tot = (1 + per["portfolio %"] / 100).prod() - 1
        btot = (1 + per["benchmark %"] / 100).prod() - 1
        atot = (1 + per["all stocks avg %"] / 100).prod() - 1
        beat = per["beat benchmark"].dropna()
        c = st.columns(4)
        c[0].metric("Recipe, all periods chained", f"{tot * 100:+.1f}%")
        c[1].metric(bname, f"{btot * 100:+.1f}%")
        c[2].metric("Average stock (equal split)", f"{atot * 100:+.1f}%")
        c[3].metric("Periods that beat the benchmark", f"{int(beat.sum())} of {len(beat)}")
        lines = {"Recipe (picked without hindsight)": wf["path"], "Average stock": wf["avg"]}
        if wf["bench"] is not None:
            lines[bname] = wf["bench"]
        st.plotly_chart(growth_fig(lines, {"Recipe (picked without hindsight)": PORTFOLIO, "Average stock": AVG,
                                           bname: BENCH}, title="Re-picked every period, measured on the next one",
                                   dash=(bname,)), width="stretch")
        st.dataframe(per, hide_index=True, width="stretch", column_config={
            "portfolio %": pct("Portfolio"), "benchmark %": pct(bname), "all stocks avg %": pct("Average stock")})
        st.caption("A few periods prove little: markets change, and a recipe that worked can stop working. "
                   "Today's list of stocks is used for every period, so companies that shrank or were delisted "
                   "since then are missing (survivorship bias), which flatters all three lines.")

# ---------------------------------------------------------------- explainer
with tab_how:
    st.markdown(f"""
**1. Measure.** For every stock the app measures the look-back window you chose: cumulative gain, return per year,
swing (volatility), Sharpe and Sortino ratios, the worst fall from a peak, return ÷ worst fall, share of months
that ended up, and recent momentum. Stocks with gaps in their price history or obvious data errors are left out.

**2. Rank.** On each criterion you picked, every stock gets a percentile rank (100 = best). Its score is the
weighted average of those ranks, using the importance you set. Ranks are used instead of raw numbers so that a
huge gain on one criterion can't swamp the others.

**3. Build the portfolio.** The app walks down the ranking and adds a stock unless it moves too closely with one
already chosen (correlation of weekly returns above your limit), would lift the portfolio's average correlation
above its limit, or would exceed the per-sector limit. It stops when it has the number of stocks you asked for.

**4. Split the money.** Equally, by score, giving calmer stocks more (inverse volatility), or by the mix with the
lowest combined swing (minimum variance), always within your smallest/largest share per stock.

**5. Check on past data.** The same recipe is replayed at earlier dates using only what was known then.
That is the fair test; the numbers on the portfolio tab are hindsight.

**Terms.** *Sharpe* = (return per year − risk-free rate) ÷ swing per year. *Sortino* = the same, counting only
down-swings. *Correlation (ρ)*: 0 = unrelated, 1 = move in lock-step; lower means one stock's bad news hurts
the portfolio less. All prices are adjusted for splits and dividends and converted to US dollars, so Tel Aviv
returns include the shekel's moves against the dollar.
""")

# ---------------------------------------------------------------- footer
st.divider()
st.markdown(DISCLAIMER + "\n\nPrices from Yahoo Finance; US stock list and company values from the NASDAQ "
            "stock screener. Data can be late or wrong; check prices with your broker.")
if donate_links:
    st.markdown("**Find this useful? Support this free tool:**")
    cols = st.columns(4)
    for col, (label, url) in zip(cols, [(lb, u) for lb, u in DONATE if u]):
        col.link_button(label, url, width="stretch")
