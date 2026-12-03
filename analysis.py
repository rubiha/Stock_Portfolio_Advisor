"""Ranking, portfolio building and the check on past data.

The portfolio logic follows the notebook (Block 2): stocks are scored by the average of their
percentile ranks on the chosen criteria, then picked from the top of the ranking while keeping
correlations and sector concentration within limits, then weighted.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

TD_YEAR = 252
TD_MONTH = 21

# key: (label, higher is better, short help)
CRITERIA = {
    "sharpe":    ("Sharpe ratio", True, "Return above the risk-free rate per unit of swing. Higher = smoother gains."),
    "cum":       ("Cumulative gain", True, "Total gain over the window."),
    "cagr":      ("Annualised return", True, "Gain per year over the window (compounded)."),
    "sortino":   ("Sortino ratio", True, "Like Sharpe, but only counts the down-swings as risk."),
    "momentum":  ("Recent momentum", True, "Gain over the last few months (set below)."),
    "calmar":    ("Return ÷ worst fall", True, "Annualised return divided by the largest drop (Calmar)."),
    "pos_months": ("Positive months %", True, "Share of months that ended up. Higher = more consistent."),
    "vol":       ("Low volatility", False, "Yearly swing of the price. Lower ranks better."),
    "maxdd":     ("Small worst fall", False, "Largest drop from a peak. A smaller drop ranks better."),
}
WEIGHTINGS = {"equal": "Equal weights", "score": "By score (best gets more)",
              "inverse_vol": "Calmer stocks get more (inverse volatility)",
              "min_variance": "Lowest combined swing (minimum variance)"}


def months_to_days(m: float) -> int:
    return max(5, int(round(m * TD_MONTH)))


# ---------------------------------------------------------------- per-stock metrics
def _glitchy(P: np.ndarray, up=1.5, down=-0.75, revert=0.30, look=10) -> np.ndarray:
    """Stocks with a huge one-day move that reverses within days: a data error, not a real move."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = P[1:] / P[:-1] - 1.0
    bad = np.zeros(P.shape[1], bool)
    rows, cols = np.where((r > up) | (r < down))
    for i, j in zip(rows, cols):
        before, after = P[i, j], P[i + 2: i + 2 + look, j]
        after = after[np.isfinite(after)]
        if np.isfinite(before) and before > 0 and len(after) and np.abs(after / before - 1).min() < revert:
            bad[j] = True
    return bad


def metrics_at(px: pd.DataFrame, t: int, L: int, S: int, rf: float) -> pd.DataFrame:
    """Metrics for every stock over rows (t-L .. t], using no data after row t."""
    raw = px.iloc[max(0, t - L): t + 1]
    W = raw.ffill(limit=5).to_numpy(dtype=float)
    n_rows = W.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # stocks with no data in the window -> NaN
        R = W[1:] / W[:-1] - 1.0
        mean = np.nanmean(R, axis=0)
        vol = np.nanstd(R, axis=0, ddof=1) * math.sqrt(TD_YEAR)
        down = np.sqrt(np.nanmean(np.minimum(R, 0.0) ** 2, axis=0)) * math.sqrt(TD_YEAR)
        cum = W[-1] / W[0] - 1.0
        years = (n_rows - 1) / TD_YEAR
        cagr = np.sign(1 + cum) * np.abs(1 + cum) ** (1 / years) - 1.0
        sharpe = (mean * TD_YEAR - rf) / vol
        sortino = (mean * TD_YEAR - rf) / down
        Wf = pd.DataFrame(W).ffill().bfill().to_numpy()
        maxdd = np.nanmin(Wf / np.maximum.accumulate(Wf, axis=0) - 1.0, axis=0)
        calmar = cagr / np.maximum(np.abs(maxdd), 1e-3)
        s = min(S, n_rows - 1)
        momentum = W[-1] / W[-1 - s] - 1.0
        monthly = pd.DataFrame(Wf, index=raw.index).resample("ME").last()
        mret = monthly.pct_change().iloc[1:]
        pos_months = (mret > 0).mean().to_numpy() if len(mret) else np.full(W.shape[1], np.nan)
    has = raw.notna().to_numpy()
    coverage = has.mean(axis=0)
    fresh = has[-15:].any(axis=0)
    valid = (np.isfinite(cum) & np.isfinite(vol) & (vol > 0) & (coverage >= 0.9) & fresh
             & ~_glitchy(W))
    return pd.DataFrame({"cum": cum, "cagr": cagr, "vol": vol, "sharpe": sharpe, "sortino": sortino,
                         "maxdd": maxdd, "calmar": calmar, "momentum": momentum, "pos_months": pos_months,
                         "valid": valid}, index=px.columns)


def score(m: pd.DataFrame, weights: dict) -> pd.Series:
    """0-100: weighted average of each criterion's percentile rank among the stocks given."""
    total = sum(weights.values()) or 1.0
    sc = pd.Series(0.0, index=m.index)
    for k, w in weights.items():
        if w <= 0:
            continue
        hib = CRITERIA[k][1]
        sc += w * m[k].rank(pct=True, ascending=hib).fillna(0) * 100
    return sc / total


def rank_table(m: pd.DataFrame, weights: dict, filters: dict) -> pd.DataFrame:
    """Valid stocks that pass the filters, scored and sorted best first."""
    ok = m["valid"].copy()
    if filters.get("min_cum") is not None:
        ok &= m["cum"] * 100 >= filters["min_cum"]
    if filters.get("max_dd") is not None:
        ok &= m["maxdd"] * 100 >= -filters["max_dd"]
    if filters.get("min_sharpe") is not None:
        ok &= m["sharpe"] >= filters["min_sharpe"]
    t = m[ok].copy()
    if t.empty:
        return t.assign(score=[], rank=[])
    t["score"] = score(t, weights)
    t = t.sort_values("score", ascending=False)
    t["rank"] = np.arange(1, len(t) + 1)
    return t


# ---------------------------------------------------------------- portfolio
def weekly_corr_cov(px: pd.DataFrame, t: int, days: int, tickers: list[str]):
    seg = px.iloc[max(0, t - days): t + 1][tickers].ffill(limit=5)
    wk = seg.resample("W-FRI").last()
    lr = np.log(wk / wk.shift(1)).iloc[1:]
    mp = max(8, int(0.6 * len(lr)))
    return lr.corr(min_periods=mp), lr.cov(min_periods=mp) * 52.0


def select_limited(order, C, sector, kmax, max_pair, max_avg, max_per_sector):
    """Walk down the ranking and accept a stock unless it breaks a limit (as in the notebook).
    Returns (chosen positions, {position: reason it was skipped})."""
    chosen, pair_sum, per_sec, why = [], 0.0, {}, {}
    for i in order:
        if len(chosen) >= kmax:
            break
        sec = sector[i]
        if max_per_sector and sec != "Unknown" and per_sec.get(sec, 0) >= max_per_sector:
            why[i] = f"already {max_per_sector} stocks from {sec}"
            continue
        if chosen:
            c = C[i, chosen]
            if not np.isfinite(c).all():
                why[i] = "too little shared history to measure correlation"
                continue
            if max_pair is not None and c.max() > max_pair:
                why[i] =("too correlated", int(chosen[int(np.argmax(c))]), float(c.max()))
                continue
            if max_avg is not None:
                n = len(chosen)
                new_avg = (pair_sum + c.sum()) / (n * (n + 1) / 2.0)
                if new_avg > max_avg:
                    why[i] = f"would lift the average correlation to {new_avg:.2f}"
                    continue
            pair_sum += float(c.sum())
        chosen.append(int(i))
        per_sec[sec] = per_sec.get(sec, 0) + 1
    return chosen, why


def bound_weights(w, lo, hi, iters=200):
    w = np.asarray(w, float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    n = len(w)
    if n == 0:
        return w
    lo, hi = min(lo, 1.0 / n), max(hi, 1.0 / n)
    w = w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)
    for _ in range(iters):
        w = np.clip(w, lo, hi)
        s = w.sum()
        if abs(s - 1.0) < 1e-10:
            break
        free = (w > lo + 1e-12) if s > 1 else (w < hi - 1e-12)
        if not free.any():
            break
        room = (w[free] - lo) if s > 1 else (hi - w[free])
        w[free] += (1.0 - s) * room / room.sum()
    return w / w.sum()


def make_weights(method, sc, vol, V, lo, hi):
    n = len(sc)
    if n == 0:
        return np.array([])
    if method == "inverse_vol":
        raw = 1.0 / np.maximum(vol, 0.01)
    elif method == "score":
        raw = sc - sc.min() + 0.25 * (sc.max() - sc.min()) + 1e-6
    elif method == "min_variance":
        try:
            from scipy.optimize import minimize
            l2, h2 = min(lo, 1.0 / n), max(hi, 1.0 / n)
            res = minimize(lambda w: w @ V @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * V @ w, method="SLSQP",
                           bounds=[(l2, h2)] * n,
                           constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}])
            raw = res.x if res.success and np.isfinite(res.x).all() else 1.0 / np.maximum(vol, 0.01)
        except Exception:
            raw = 1.0 / np.maximum(vol, 0.01)
    else:
        raw = np.ones(n)
    return bound_weights(raw, lo, hi)


def build_portfolio(px, ranked, sectors, t, L, p):
    """→ (portfolio table, reasons for skipped top-ranked stocks, correlation matrix)."""
    pool = ranked.head(200)
    if pool.empty:
        return pool.iloc[:0], {}, pd.DataFrame()
    tickers = pool.index.tolist()
    C, V = weekly_corr_cov(px, t, max(L, 126), tickers)
    Cn = C.to_numpy()
    sec = np.array([sectors.get(x, "Unknown") for x in tickers])
    chosen, why = select_limited(range(len(tickers)), Cn, sec, p["size"], p["max_pair"], p["max_avg"],
                                 p["max_per_sector"])
    reasons = {}
    for i, r in why.items():
        if isinstance(r, tuple):
            r = f"moves too closely with {tickers[r[1]]} (correlation {r[2]:.2f})"
        reasons[tickers[i]] = r
    picked = [tickers[i] for i in chosen]
    port = pool.loc[picked].copy()
    Vs = V.loc[picked, picked].fillna(0).to_numpy()
    port["weight"] = make_weights(p["weighting"], port["score"].to_numpy(), port["vol"].to_numpy(), Vs,
                                  p["min_w"], p["max_w"])
    return port, reasons, C.loc[picked, picked]


def portfolio_path(px, weights: pd.Series, t0: int, t1: int) -> pd.Series:
    """Value of $1 split by `weights` at row t0 and held (no rebalancing) to row t1."""
    seg = px.iloc[t0: t1 + 1][weights.index].ffill().bfill()
    rel = seg / seg.iloc[0]
    return (rel * weights.values).sum(axis=1) / weights.sum()


def path_stats(path: pd.Series, rf: float) -> dict:
    r = path.pct_change().dropna()
    years = max(len(r) / TD_YEAR, 1e-9)
    cum = path.iloc[-1] / path.iloc[0] - 1
    vol = r.std() * math.sqrt(TD_YEAR)
    return {"cum": cum, "cagr": (1 + cum) ** (1 / years) - 1, "vol": vol,
            "sharpe": (r.mean() * TD_YEAR - rf) / vol if vol > 0 else np.nan,
            "maxdd": (path / path.cummax() - 1).min()}


# ---------------------------------------------------------------- check on past data
def walk_forward(px, sectors, L, S, H, n_periods, rf, weights, filters, p, bench, cost_bps=10.0):
    """Replay the exact same recipe at earlier dates. At each pick date only earlier prices are used;
    the portfolio is then held for H trading days that the recipe did not see."""
    T = len(px)
    n = min(n_periods, (T - 1 - L) // H)
    if n < 1:
        return None
    starts = [T - 1 - k * H for k in range(n, 0, -1)]
    rows, chain, bchain, achain = [], [], [], []
    value = bval = aval = 1.0
    prev = pd.Series(dtype=float)
    for t0 in starts:
        t1 = min(t0 + H, T - 1)
        m = metrics_at(px, t0, L, S, rf)
        ranked = rank_table(m, weights, filters)
        port, _, _ = build_portfolio(px, ranked, sectors, t0, L, p)
        if port.empty:
            continue
        w = port["weight"]
        turnover = w.subtract(prev, fill_value=0).abs().sum() if len(prev) else 1.0
        cost = turnover * cost_bps / 1e4
        path = portfolio_path(px, w, t0, t1) * (1 - cost)
        allv = m.index[m["valid"]]
        avg = portfolio_path(px, pd.Series(1.0 / len(allv), index=allv), t0, t1)
        seg = [path * value]
        chain.append(seg[0]); achain.append(avg * aval)
        r = path.iloc[-1] - 1
        a = avg.iloc[-1] - 1
        b = np.nan
        if bench in px.columns:
            bp = px[bench].iloc[t0: t1 + 1].ffill().bfill()
            bp = bp / bp.iloc[0]
            bchain.append(bp * bval)
            b = bp.iloc[-1] - 1
            bval *= 1 + b
        value *= 1 + r
        aval *= 1 + a
        rows.append({"picked on": px.index[t0].date(), "held until": px.index[t1].date(),
                     "stocks": len(w), "portfolio %": r * 100, "benchmark %": b * 100,
                     "all stocks avg %": a * 100, "beat benchmark": bool(r > b) if np.isfinite(b) else None,
                     "holdings": ", ".join(w.sort_values(ascending=False).index[:8])
                                 + (" …" if len(w) > 8 else "")})
        prev = w
    if not rows:
        return None
    dedup = lambda parts: pd.concat(parts)[lambda s: ~s.index.duplicated(keep="last")]
    return {"periods": pd.DataFrame(rows), "path": dedup(chain), "bench": dedup(bchain) if bchain else None,
            "avg": dedup(achain)}
