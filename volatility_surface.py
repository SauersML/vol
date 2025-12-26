#!/usr/bin/env python3
"""
Download option chain data and plot a 3D implied volatility surface.
"""

from __future__ import annotations

import datetime as dt
import os
import webbrowser
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

import yfinance as yf
import matplotlib.tri as mtri
import plotly.graph_objects as go
from plotly.subplots import make_subplots


TICKER = "AAPL"
OPTION_TYPE = "call"
MAX_EXPIRIES: Optional[int] = None
MIN_PRICE = 0.01
MAX_TTM_DAYS = 28
SAVE_HTML = True
OUTPUT_HTML = "iv_surface.html"
OPEN_INTERACTIVE = True
CACHE_DIR = "cache"


def cache_path(ticker: str, option_type: str) -> str:
    today = dt.datetime.now(dt.UTC).date().isoformat()
    safe_ticker = ticker.upper()
    return os.path.join(CACHE_DIR, f"{safe_ticker}_{option_type}_{today}.csv")


def fetch_option_data(ticker: str, option_type: str, max_expiries: Optional[int]) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cached = cache_path(ticker, option_type)
    if os.path.exists(cached):
        return pd.read_csv(cached)

    t = yf.Ticker(ticker)
    expirations = t.options
    if max_expiries:
        expirations = expirations[:max_expiries]
    rows: List[pd.DataFrame] = []

    for exp in expirations:
        chain = t.option_chain(exp)
        df = chain.calls if option_type == "call" else chain.puts
        df = df.copy()
        df["expiration"] = pd.to_datetime(exp)
        if "contractSize" in df.columns:
            df = df[df["contractSize"] == "REGULAR"]
        rows.append(df)

    if not rows:
        raise RuntimeError("No option chain data returned.")

    df_all = pd.concat(rows, ignore_index=True)
    df_all.to_csv(cached, index=False)
    return df_all


def prepare_surface_data(
    df: pd.DataFrame, min_price: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    today = dt.datetime.now(dt.UTC).date()
    df = df[
        ["strike", "expiration", "lastPrice", "bid", "ask", "openInterest", "volume"]
    ].dropna(subset=["strike", "expiration"])
    df["expiration"] = pd.to_datetime(df["expiration"], utc=True, errors="coerce")
    df = df.dropna(subset=["expiration"])
    delta = df["expiration"] - pd.Timestamp(today, tz="UTC")
    df["ttm_weeks"] = delta / pd.Timedelta(days=7)
    df = df[(df["ttm_weeks"] > 0) & (df["ttm_weeks"] <= MAX_TTM_DAYS / 7.0)]

    bid = df["bid"].fillna(0).to_numpy(dtype=float)
    ask = df["ask"].fillna(0).to_numpy(dtype=float)
    last = df["lastPrice"].fillna(0).to_numpy(dtype=float)
    mid = np.where((bid > 0) & (ask > 0), 0.5 * (bid + ask), last)

    strikes = df["strike"].to_numpy(dtype=float)
    ttms = df["ttm_weeks"].to_numpy(dtype=float)
    open_interest = df["openInterest"].fillna(0).to_numpy(dtype=float)
    volume = df["volume"].fillna(0).to_numpy(dtype=float)
    prices = np.array(mid, dtype=float)
    mask = prices >= min_price
    strikes = strikes[mask]
    ttms = ttms[mask]
    prices = prices[mask]
    open_interest = open_interest[mask]
    volume = volume[mask]
    return strikes, ttms, prices, open_interest, volume


def fetch_spot_price(ticker: str) -> Optional[float]:
    t = yf.Ticker(ticker)
    fast_info = getattr(t, "fast_info", None)
    if fast_info:
        price = fast_info.get("last_price") or fast_info.get("lastPrice")
        if price:
            return float(price)
    hist = t.history(period="1d")
    if not hist.empty:
        return float(hist["Close"].iloc[-1])
    return None


def plot_surface_interactive(
    strikes: np.ndarray,
    ttms: np.ndarray,
    prices: np.ndarray,
    open_interest: np.ndarray,
    volume: np.ndarray,
    ticker: str,
    option_type: str,
    spot: Optional[float],
) -> None:
    weights = np.sqrt(open_interest + volume)
    max_w = weights.max() if weights.max() > 0 else 1.0
    marker_sizes = 8 + 24 * (weights / max_w)
    spot_label = f"Spot {spot:.2f}" if spot else "Spot N/A"

    triangulation = mtri.Triangulation(strikes, ttms)
    surface = go.Mesh3d(
        x=strikes,
        y=ttms,
        z=prices,
        i=triangulation.triangles[:, 0],
        j=triangulation.triangles[:, 1],
        k=triangulation.triangles[:, 2],
        intensity=prices,
        colorscale="Turbo",
        opacity=0.9,
        colorbar=dict(title="Option Price"),
    )
    points = go.Scatter3d(
        x=strikes,
        y=ttms,
        z=prices,
        mode="markers",
        marker=dict(size=marker_sizes, color=prices, colorscale="Turbo", opacity=0.6),
        customdata=np.stack([open_interest, volume], axis=1),
        hovertemplate=(
            "Strike: %{x:.2f}<br>"
            "TTM: %{y:.2f}w<br>"
            "Price: %{z:.2f}<br>"
            "OI: %{customdata[0]:.0f}<br>"
            "Vol: %{customdata[1]:.0f}<extra></extra>"
        ),
        name="Quotes",
    )

    return surface, points, spot_label


def apply_scene_style(scene: dict) -> dict:
    scene.update(
        xaxis=dict(
            title="Strike",
            backgroundcolor="#fff3e8",
            gridcolor="#ead7c2",
            zerolinecolor="#d8c2ab",
        ),
        yaxis=dict(
            title="Time to Maturity (weeks)",
            backgroundcolor="#fff3e8",
            gridcolor="#ead7c2",
            zerolinecolor="#d8c2ab",
        ),
        zaxis=dict(
            title="Option Price",
            backgroundcolor="#fff3e8",
            gridcolor="#ead7c2",
            zerolinecolor="#d8c2ab",
        ),
        bgcolor="#f7eadc",
        camera=dict(eye=dict(x=1.7, y=-1.8, z=1.0)),
    )
    return scene
    if SAVE_HTML:
        fig.write_html(OUTPUT_HTML, include_plotlyjs="cdn", auto_open=OPEN_INTERACTIVE)
    elif OPEN_INTERACTIVE:
        webbrowser.open("about:blank")


def main() -> None:
    df_calls = fetch_option_data(TICKER, "call", MAX_EXPIRIES)
    df_puts = fetch_option_data(TICKER, "put", MAX_EXPIRIES)
    spot = fetch_spot_price(TICKER)
    if not spot:
        raise RuntimeError("Unable to fetch spot price.")

    strikes_c, ttms_c, prices_c, oi_c, vol_c = prepare_surface_data(df_calls, MIN_PRICE)
    strikes_p, ttms_p, prices_p, oi_p, vol_p = prepare_surface_data(df_puts, MIN_PRICE)
    if len(prices_c) == 0 or len(prices_p) == 0:
        raise RuntimeError("No option price data after filtering.")

    surface_c, points_c, spot_label = plot_surface_interactive(
        strikes_c, ttms_c, prices_c, oi_c, vol_c, TICKER, "call", spot
    )
    surface_p, points_p, _ = plot_surface_interactive(
        strikes_p, ttms_p, prices_p, oi_p, vol_p, TICKER, "put", spot
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        subplot_titles=(
            f"{TICKER.upper()} Calls • {spot_label}",
            f"{TICKER.upper()} Puts • {spot_label}",
        ),
    )
    fig.add_trace(surface_c, row=1, col=1)
    if points_c is not None:
        fig.add_trace(points_c, row=1, col=1)
    fig.add_trace(surface_p, row=1, col=2)
    if points_p is not None:
        fig.add_trace(points_p, row=1, col=2)

    fig.update_layout(
        paper_bgcolor="#f7eadc",
        font=dict(family="Georgia, Times New Roman, serif", size=13, color="#2c1b10"),
        margin=dict(l=0, r=0, t=80, b=0),
        scene=apply_scene_style({}),
        scene2=apply_scene_style({}),
    )

    if SAVE_HTML:
        fig.write_html(OUTPUT_HTML, include_plotlyjs="cdn", auto_open=OPEN_INTERACTIVE)
    elif OPEN_INTERACTIVE:
        webbrowser.open("about:blank")


if __name__ == "__main__":
    main()
