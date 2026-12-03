"""Plotly charts. Colours: a fixed categorical order, portfolio always blue, benchmark grey."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PORTFOLIO, BENCH, AVG = "#257de0", "#7a7a7a", "#f47230"
GRID = "#e6e9ef"


def _style(fig, ytitle="", pct=False, height=420):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=80, b=10), hovermode="x unified",
                      plot_bgcolor="white", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      font=dict(color="#191919"))
    fig.update_xaxes(showgrid=False, linecolor="#bbb")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=ytitle, ticksuffix="%" if pct else "")
    return fig


def growth_fig(lines: dict[str, pd.Series], colors: dict[str, str] | None = None, title="", dash=()):
    """Gain since the start (%) for several value series that start at 1."""
    fig = go.Figure()
    for i, (name, s) in enumerate(lines.items()):
        c = (colors or {}).get(name, SERIES[i % len(SERIES)])
        fig.add_scatter(x=s.index, y=(s / s.iloc[0] - 1) * 100, name=name, mode="lines",
                        line=dict(color=c, width=2, dash="dot" if name in dash else "solid"),
                        hovertemplate="%{y:.1f}%")
    fig.update_layout(title=title)
    return _style(fig, "Gain since start", pct=True)


def scatter_fig(table: pd.DataFrame, highlight: list[str]):
    d = table.reset_index().rename(columns={"index": "Ticker"})
    d["Return %/yr"] = d["cagr"] * 100
    d["Swing %/yr"] = d["vol"] * 100
    d["group"] = ["Suggested portfolio" if t in highlight else "Other ranked stocks" for t in d["Ticker"]]
    fig = px.scatter(d, x="Swing %/yr", y="Return %/yr", color="group", hover_name="Ticker",
                     hover_data={"name": True, "sharpe": ":.2f", "score": ":.0f", "group": False},
                     color_discrete_map={"Suggested portfolio": PORTFOLIO, "Other ranked stocks": "#c3c8d0"},
                     category_orders={"group": ["Other ranked stocks", "Suggested portfolio"]})
    fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
    fig.update_layout(title="Return against swing (each dot is a stock)", hovermode="closest")
    fig = _style(fig, "Return per year", pct=True, height=460)
    fig.update_xaxes(title="Swing (volatility) per year", ticksuffix="%")
    return fig


def corr_fig(C: pd.DataFrame):
    fig = go.Figure(go.Heatmap(z=C.values, x=C.columns, y=C.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#257de0"], [0.5, "#f2f2f2"], [1, "#ec4647"]],
                               text=C.round(2).values, texttemplate="%{text}" if len(C) <= 15 else None,
                               hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
                               colorbar=dict(title="ρ")))
    fig.update_layout(title="How closely the holdings move together (correlation of weekly returns)",
                      height=max(360, 28 * len(C) + 120), margin=dict(l=10, r=10, t=40, b=10),
                      yaxis=dict(autorange="reversed"))
    return fig


def sector_fig(port: pd.DataFrame):
    s = port.groupby("sector")["weight"].sum().sort_values() * 100
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=PORTFOLIO,
                           text=[f"{v:.0f}%" for v in s.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(title="Money per sector", hovermode="closest")
    fig = _style(fig, height=max(240, 34 * len(s) + 90))
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=GRID, range=[0, s.max() * 1.2])
    return fig
