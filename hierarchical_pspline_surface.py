#!/usr/bin/env python3
"""
Hierarchical P-spline price surface with spatially varying smoothing.

This models option price as a smooth surface over strike and time-to-maturity,
with anisotropic, spatially varying penalties. The smoothing parameters have
their own spline fields with hyperpriors up to L levels.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import arviz as az

try:
    import pymc as pm
    import pytensor.tensor as at
except Exception as exc:  # pragma: no cover - optional dependency
    pm = None
    at = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


TICKER = "AAPL"
MAX_TTM_DAYS = 28
MIN_PRICE = 0.01
MAX_EXPIRIES: Optional[int] = None
CACHE_DIR = "cache"
SNAPSHOT_DIR = "snapshots"

BSPLINE_DEGREE = 3
N_KNOTS_STRIKE = 10
N_KNOTS_TTM = 8
N_KNOTS_LAM_STRIKE = 6
N_KNOTS_LAM_TTM = 5
L_LEVELS = 4

SAMPLES = 500
TUNE = 500
CHAINS = 2
CORES = 1
TARGET_ACCEPT = 0.9
SIGMA_THRESHOLD = 2.0



@dataclass
class SurfaceData:
    strike: np.ndarray
    ttm_weeks: np.ndarray
    price: np.ndarray
    expiration: np.ndarray
    contract_symbol: np.ndarray
    price_mean: float
    price_std: float


def cache_path(ticker: str, option_type: str) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H")
    safe_ticker = ticker.upper()
    return os.path.join(CACHE_DIR, f"{safe_ticker}_{option_type}_{stamp}.csv")


def fetch_option_data(ticker: str, option_type: str, max_expiries: Optional[int]) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cached = cache_path(ticker, option_type)
    if os.path.exists(cached):
        return pd.read_csv(cached)

    t = yf.Ticker(ticker)
    expirations = t.options
    if max_expiries:
        expirations = expirations[:max_expiries]

    rows = []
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


def snapshot_path(ticker: str, option_type: str, date_str: str) -> str:
    safe_ticker = ticker.upper()
    return os.path.join(SNAPSHOT_DIR, f"{safe_ticker}_{option_type}_{date_str}.csv")


def save_snapshot(df: pd.DataFrame, ticker: str, option_type: str, as_of: dt.date) -> str:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    path = snapshot_path(ticker, option_type, as_of.isoformat())
    if os.path.exists(path):
        return path
    keep = ["contractSymbol", "strike", "expiration", "bid", "ask", "lastPrice", "contractSize"]
    cols = [c for c in keep if c in df.columns]
    snap = df[cols].copy()
    snap["option_type"] = option_type
    snap["as_of"] = as_of.isoformat()
    snap.to_csv(path, index=False)
    return path


def load_snapshot(ticker: str, option_type: str, date_str: str) -> pd.DataFrame:
    path = snapshot_path(ticker, option_type, date_str)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def list_snapshots(ticker: str, option_type: str) -> list[str]:
    if not os.path.exists(SNAPSHOT_DIR):
        return []
    prefix = f"{ticker.upper()}_{option_type}_"
    files = [f for f in os.listdir(SNAPSHOT_DIR) if f.startswith(prefix) and f.endswith(".csv")]
    dates = [f[len(prefix) : -4] for f in files]
    return sorted(dates)


def prepare_surface_data(
    df: pd.DataFrame,
    min_price: float,
    as_of_date: Optional[dt.date] = None,
) -> SurfaceData:
    if as_of_date is None:
        if "as_of" in df.columns:
            as_of_date = pd.to_datetime(df["as_of"].iloc[0]).date()
        else:
            as_of_date = dt.datetime.now(dt.timezone.utc).date()
    cols = ["strike", "expiration", "bid", "ask"]
    if "contractSymbol" in df.columns:
        cols.append("contractSymbol")
    df = df[cols].dropna(subset=["strike", "expiration"])
    df["expiration"] = pd.to_datetime(df["expiration"], utc=True, errors="coerce")
    df = df.dropna(subset=["expiration"])
    delta = df["expiration"] - pd.Timestamp(as_of_date, tz="UTC")
    df["ttm_weeks"] = delta / pd.Timedelta(days=7)
    df = df[(df["ttm_weeks"] > 0) & (df["ttm_weeks"] <= MAX_TTM_DAYS / 7.0)]

    bid = df["bid"].fillna(0).to_numpy(dtype=float)
    ask = df["ask"].fillna(0).to_numpy(dtype=float)
    mid = np.where((bid > 0) & (ask > 0), 0.5 * (bid + ask), np.nan)

    strike = df["strike"].to_numpy(dtype=float)
    ttm_weeks = df["ttm_weeks"].to_numpy(dtype=float)
    expiration = df["expiration"].to_numpy()
    contract_symbol = (
        df["contractSymbol"].astype(str).to_numpy()
        if "contractSymbol" in df.columns
        else np.array([""] * len(df))
    )
    price = np.array(mid, dtype=float)

    mask = (price >= min_price) & np.isfinite(price)
    price = price[mask]
    mean = float(np.mean(price)) if len(price) else 0.0
    std = float(np.std(price)) if len(price) else 1.0
    std = std if std > 1e-8 else 1.0
    return SurfaceData(
        strike=strike[mask],
        ttm_weeks=ttm_weeks[mask],
        price=price,
        expiration=expiration[mask],
        contract_symbol=contract_symbol[mask],
        price_mean=mean,
        price_std=std,
    )


def make_knots(x: np.ndarray, n_internal: int, degree: int) -> np.ndarray:
    xmin, xmax = float(x.min()), float(x.max())
    if n_internal > 0:
        internal = np.linspace(xmin, xmax, n_internal + 2)[1:-1]
    else:
        internal = np.array([], dtype=float)
    start = np.repeat(xmin, degree + 1)
    end = np.repeat(xmax, degree + 1)
    return np.concatenate([start, internal, end])


def bspline_basis(x: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    n = len(x)
    k = degree
    n_basis = len(knots) - k - 1
    basis = np.zeros((n, n_basis), dtype=float)

    for i in range(n_basis):
        left = knots[i]
        right = knots[i + 1]
        basis[:, i] = ((x >= left) & (x < right)).astype(float)
    basis[x == knots[-1], -1] = 1.0

    for d in range(1, k + 1):
        new_basis = np.zeros_like(basis)
        for i in range(n_basis):
            left_num = x - knots[i]
            left_den = knots[i + d] - knots[i]
            right_num = knots[i + d + 1] - x
            right_den = knots[i + d + 1] - knots[i + 1]

            left = np.zeros_like(left_num)
            np.divide(left_num, left_den, out=left, where=left_den > 0)
            left = left * basis[:, i]

            right = np.zeros_like(right_num)
            np.divide(right_num, right_den, out=right, where=right_den > 0)
            right = right * (basis[:, i + 1] if i + 1 < n_basis else 0.0)
            new_basis[:, i] = left + right
        basis = new_basis
    return basis


def greville_points(knots: np.ndarray, degree: int) -> np.ndarray:
    n_basis = len(knots) - degree - 1
    centers = np.zeros(n_basis, dtype=float)
    for i in range(n_basis):
        centers[i] = np.mean(knots[i + 1 : i + degree + 1])
    return centers


def tensor_basis(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    n = bx.shape[0]
    kx = bx.shape[1]
    ky = by.shape[1]
    design = np.zeros((n, kx * ky), dtype=float)
    for i in range(n):
        design[i, :] = np.kron(by[i], bx[i])
    return design


def diff_matrix(n: int, order: int = 2) -> np.ndarray:
    eye = np.eye(n)
    return np.diff(eye, n=order, axis=0)


def smoothing_weights_from_surface(loglam: at.TensorVariable, axis: str) -> at.TensorVariable:
    if axis == "x":
        center = loglam[:, 1:-1]
    else:
        center = loglam[1:-1, :]
    return at.exp(at.clip(center.reshape((-1,)), -6.0, 6.0))


def add_anisotropic_penalty_scalar(
    name: str,
    coef_vec: at.TensorVariable,
    kx: int,
    ky: int,
    lam_x: at.TensorVariable,
    lam_y: at.TensorVariable,
) -> None:
    dx = diff_matrix(kx, order=2)
    dy = diff_matrix(ky, order=2)
    dx_full = np.kron(np.eye(ky), dx)
    dy_full = np.kron(dy, np.eye(kx))

    penalty_x = -0.5 * lam_x * at.sum(at.square(at.dot(dx_full, coef_vec)))
    penalty_y = -0.5 * lam_y * at.sum(at.square(at.dot(dy_full, coef_vec)))
    pm.Potential(f"{name}_penalty_x", penalty_x)
    pm.Potential(f"{name}_penalty_y", penalty_y)


def add_anisotropic_penalty(
    name: str,
    coef_vec: at.TensorVariable,
    kx: int,
    ky: int,
    loglam_x: at.TensorVariable,
    loglam_y: at.TensorVariable,
) -> None:
    dx = diff_matrix(kx, order=2)
    dy = diff_matrix(ky, order=2)
    dx_full = np.kron(np.eye(ky), dx)
    dy_full = np.kron(dy, np.eye(kx))

    lam_x = smoothing_weights_from_surface(loglam_x, "x")
    lam_y = smoothing_weights_from_surface(loglam_y, "y")

    penalty_x = -0.5 * at.sum(lam_x * at.square(at.dot(dx_full, coef_vec)))
    penalty_y = -0.5 * at.sum(lam_y * at.square(at.dot(dy_full, coef_vec)))
    pm.Potential(f"{name}_penalty_x", penalty_x)
    pm.Potential(f"{name}_penalty_y", penalty_y)


def hierarchical_log_lambda(
    name: str,
    kx: int,
    ky: int,
    knots_x: np.ndarray,
    knots_y: np.ndarray,
    levels: int,
) -> at.TensorVariable:
    levels = max(1, levels)
    centers_x = greville_points(knots_x, BSPLINE_DEGREE)
    centers_y = greville_points(knots_y, BSPLINE_DEGREE)
    knots_lam_x = make_knots(centers_x, N_KNOTS_LAM_STRIKE, BSPLINE_DEGREE)
    knots_lam_y = make_knots(centers_y, N_KNOTS_LAM_TTM, BSPLINE_DEGREE)

    bx_lam = bspline_basis(centers_x, knots_lam_x, BSPLINE_DEGREE)
    by_lam = bspline_basis(centers_y, knots_lam_y, BSPLINE_DEGREE)
    design_lam = tensor_basis(bx_lam, by_lam)
    kxl = bx_lam.shape[1]
    kyl = by_lam.shape[1]

    main_levels = []
    meta_x_levels = []
    meta_y_levels = []

    for level in range(levels):
        main_levels.append(pm.Normal(f"{name}_level_{level}", mu=0.0, sigma=0.5, shape=(kyl, kxl)))
        meta_x_levels.append(pm.Normal(f"{name}_meta_x_level_{level}", mu=0.0, sigma=0.5, shape=(kyl, kxl)))
        meta_y_levels.append(pm.Normal(f"{name}_meta_y_level_{level}", mu=0.0, sigma=0.5, shape=(kyl, kxl)))

    for level in range(levels - 1):
        add_anisotropic_penalty(
            f"{name}_smooth_{level}",
            main_levels[level].reshape((kxl * kyl,)),
            kxl,
            kyl,
            meta_x_levels[level + 1],
            meta_y_levels[level + 1],
        )
        add_anisotropic_penalty(
            f"{name}_meta_x_smooth_{level}",
            meta_x_levels[level].reshape((kxl * kyl,)),
            kxl,
            kyl,
            meta_x_levels[level + 1],
            meta_y_levels[level + 1],
        )
        add_anisotropic_penalty(
            f"{name}_meta_y_smooth_{level}",
            meta_y_levels[level].reshape((kxl * kyl,)),
            kxl,
            kyl,
            meta_x_levels[level + 1],
            meta_y_levels[level + 1],
        )

    lam_x_top = pm.HalfNormal(f"{name}_top_lam_x", sigma=1.0)
    lam_y_top = pm.HalfNormal(f"{name}_top_lam_y", sigma=1.0)
    add_anisotropic_penalty_scalar(
        f"{name}_top",
        main_levels[-1].reshape((kxl * kyl,)),
        kxl,
        kyl,
        lam_x_top,
        lam_y_top,
    )
    add_anisotropic_penalty_scalar(
        f"{name}_meta_x_top",
        meta_x_levels[-1].reshape((kxl * kyl,)),
        kxl,
        kyl,
        lam_x_top,
        lam_y_top,
    )
    add_anisotropic_penalty_scalar(
        f"{name}_meta_y_top",
        meta_y_levels[-1].reshape((kxl * kyl,)),
        kxl,
        kyl,
        lam_x_top,
        lam_y_top,
    )

    loglam_vec = 0.0
    for level in range(levels):
        loglam_vec = loglam_vec + at.dot(design_lam, main_levels[level].reshape((kxl * kyl,)))
    return loglam_vec.reshape((ky, kx))


def build_model(data: SurfaceData, knots_x: np.ndarray, knots_y: np.ndarray) -> pm.Model:
    if pm is None:
        raise RuntimeError(f"PyMC is required to run this model: {_IMPORT_ERROR}")

    bx = bspline_basis(data.strike, knots_x, BSPLINE_DEGREE)
    by = bspline_basis(data.ttm_weeks, knots_y, BSPLINE_DEGREE)

    design = tensor_basis(bx, by)
    ky = by.shape[1]
    kx = bx.shape[1]

    with pm.Model() as model:
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=(ky, kx))
        beta_vec = beta.reshape((kx * ky,))

        loglam_x = hierarchical_log_lambda("loglam_x", kx, ky, knots_x, knots_y, L_LEVELS)
        loglam_y = hierarchical_log_lambda("loglam_y", kx, ky, knots_x, knots_y, L_LEVELS)
        add_anisotropic_penalty("beta", beta_vec, kx, ky, loglam_x, loglam_y)

        gamma_sigma = pm.Normal("gamma_sigma", mu=0.0, sigma=0.5, shape=(ky, kx))
        gamma_sigma_vec = gamma_sigma.reshape((kx * ky,))
        lam_sigma_x = pm.HalfNormal("lam_sigma_x", sigma=1.0)
        lam_sigma_y = pm.HalfNormal("lam_sigma_y", sigma=1.0)
        add_anisotropic_penalty_scalar("sigma_smooth", gamma_sigma_vec, kx, ky, lam_sigma_x, lam_sigma_y)

        mu = at.dot(design, beta_vec)
        log_sigma = at.dot(design, gamma_sigma_vec)
        sigma = at.exp(at.clip(log_sigma, -6.0, 6.0))
        y = (data.price - data.price_mean) / data.price_std
        pm.Normal("price", mu=mu, sigma=sigma, observed=y)

    return model


def fit_surface(data: SurfaceData, knots_x: np.ndarray, knots_y: np.ndarray) -> az.InferenceData:
    model = build_model(data, knots_x, knots_y)
    with model:
        trace = pm.sample(
            draws=SAMPLES,
            tune=TUNE,
            chains=CHAINS,
            cores=CORES,
            target_accept=TARGET_ACCEPT,
            progressbar=True,
        )
    return trace


def make_design_matrices(
    strike: np.ndarray,
    ttm_weeks: np.ndarray,
    knots_x: Optional[np.ndarray] = None,
    knots_y: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    if knots_x is None:
        knots_x = make_knots(strike, N_KNOTS_STRIKE, BSPLINE_DEGREE)
    if knots_y is None:
        knots_y = make_knots(ttm_weeks, N_KNOTS_TTM, BSPLINE_DEGREE)
    bx = bspline_basis(strike, knots_x, BSPLINE_DEGREE)
    by = bspline_basis(ttm_weeks, knots_y, BSPLINE_DEGREE)
    design = tensor_basis(bx, by)
    return design, (knots_x, knots_y)


def posterior_mean_and_std(
    trace: az.InferenceData,
    strike: np.ndarray,
    ttm_weeks: np.ndarray,
    knots_x: Optional[np.ndarray] = None,
    knots_y: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    design, _ = make_design_matrices(strike, ttm_weeks, knots_x=knots_x, knots_y=knots_y)
    beta_da = trace.posterior["beta"].stack(sample=("chain", "draw"))
    if beta_da.dims[0] != "sample":
        other_dims = [d for d in beta_da.dims if d != "sample"]
        beta_da = beta_da.transpose("sample", *other_dims)
    beta = beta_da.values.reshape(beta_da.sizes["sample"], -1)
    preds = beta @ design.T
    mean = preds.mean(axis=0)
    std = preds.std(axis=0)
    return mean, std


def build_posterior_mean_surface(
    trace: az.InferenceData,
    data: SurfaceData,
    option_type: str,
    ticker: str,
    knots_x: np.ndarray,
    knots_y: np.ndarray,
):
    beta_da = trace.posterior["beta"].stack(sample=("chain", "draw"))
    if beta_da.dims[0] != "sample":
        other_dims = [d for d in beta_da.dims if d != "sample"]
        beta_da = beta_da.transpose("sample", *other_dims)
    beta = beta_da.values.reshape(beta_da.sizes["sample"], -1)

    x_grid = np.linspace(data.strike.min(), data.strike.max(), 60)
    y_grid = np.linspace(data.ttm_weeks.min(), data.ttm_weeks.max(), 40)
    xx, yy = np.meshgrid(x_grid, y_grid)

    grid_design, _ = make_design_matrices(xx.ravel(), yy.ravel(), knots_x=knots_x, knots_y=knots_y)
    preds = beta @ grid_design.T
    mean = preds.mean(axis=0)
    zz = (mean * data.price_std + data.price_mean).reshape(xx.shape)
    x_range = float(x_grid.max() - x_grid.min())
    y_range = float(y_grid.max() - y_grid.min())
    z_range = float(np.nanmax(zz) - np.nanmin(zz))
    base = max(x_range, y_range, 1e-6)
    z_ratio = z_range / base
    z_scale = max(0.6, 6.0 * z_ratio)

    surface = go.Surface(
        x=xx,
        y=yy,
        z=zz,
        colorscale="Turbo",
        opacity=0.9,
        colorbar=dict(title="Option Price"),
    )
    points = go.Scatter3d(
        x=data.strike,
        y=data.ttm_weeks,
        z=data.price,
        mode="markers",
        marker=dict(size=4, color=data.price, colorscale="Turbo", opacity=0.5),
        name="Quotes",
    )
    title = f"{ticker.upper()} {option_type.capitalize()} P-spline Mean Surface"
    scene_cfg = dict(
        xaxis=dict(title="Strike"),
        yaxis=dict(title="Time to Maturity (weeks)", range=[float(y_grid.min()), float(y_grid.max())]),
        zaxis=dict(title="Option Price", range=[float(np.nanmin(zz)), float(np.nanmax(zz))]),
        aspectmode="manual",
        aspectratio=dict(x=1.0, y=1.0, z=z_scale),
        camera=dict(eye=dict(x=1.7, y=-1.7, z=1.1)),
        dragmode="orbit",
    )
    return surface, points, title, scene_cfg


def score_points(
    trace: az.InferenceData,
    data: SurfaceData,
    knots_x: Optional[np.ndarray] = None,
    knots_y: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    mean, std = posterior_mean_and_std(
        trace, data.strike, data.ttm_weeks, knots_x=knots_x, knots_y=knots_y
    )
    mean = mean * data.price_std + data.price_mean
    std = std * data.price_std

    design, _ = make_design_matrices(data.strike, data.ttm_weeks, knots_x=knots_x, knots_y=knots_y)
    gamma_da = trace.posterior["gamma_sigma"].stack(sample=("chain", "draw"))
    if gamma_da.dims[0] != "sample":
        other_dims = [d for d in gamma_da.dims if d != "sample"]
        gamma_da = gamma_da.transpose("sample", *other_dims)
    gamma = gamma_da.values.reshape(gamma_da.sizes["sample"], -1)
    log_sigma = gamma @ design.T
    sigma_point = np.exp(np.clip(log_sigma, -6.0, 6.0)).mean(axis=0) * data.price_std

    pred_std = np.sqrt(std**2 + sigma_point**2)
    z = (data.price - mean) / np.where(pred_std > 1e-8, pred_std, 1.0)
    signal = np.where(z > SIGMA_THRESHOLD, "sell", np.where(z < -SIGMA_THRESHOLD, "buy", "hold"))
    return pd.DataFrame(
        {
            "strike": data.strike,
            "ttm_weeks": data.ttm_weeks,
            "price": data.price,
            "expiration": data.expiration,
            "contractSymbol": data.contract_symbol,
            "mean_price": mean,
            "std_price": pred_std,
            "z_score": z,
            "signal": signal,
        }
    )


def summarize_lambda_levels(trace: az.InferenceData, prefix: str, levels: int) -> pd.DataFrame:
    rows = []
    for level in range(levels):
        name = f"{prefix}_level_{level}"
        if name not in trace.posterior:
            continue
        values = trace.posterior[name].values
        var = np.var(values, axis=(0, 1))
        rows.append(
            {
                "level": level,
                "mean_variance": float(np.mean(var)),
                "median_variance": float(np.median(var)),
                "max_variance": float(np.max(var)),
            }
        )
    return pd.DataFrame(rows)


def backtest_signals(quotes: pd.DataFrame, cost_per_contract: float = 0.05) -> pd.DataFrame:
    required = {"date", "strike", "expiration", "option_type", "mid_price", "next_mid_price", "signal"}
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"Missing required columns for backtest: {sorted(missing)}")

    direction = np.where(quotes["signal"] == "buy", 1.0, np.where(quotes["signal"] == "sell", -1.0, 0.0))
    pnl = direction * (quotes["next_mid_price"] - quotes["mid_price"]) - cost_per_contract * np.abs(direction)
    out = quotes.copy()
    out["pnl"] = pnl
    return out


def snapshot_mid_prices(df: pd.DataFrame) -> pd.DataFrame:
    bid = df["bid"].fillna(0).to_numpy(dtype=float)
    ask = df["ask"].fillna(0).to_numpy(dtype=float)
    mid = np.where((bid > 0) & (ask > 0), 0.5 * (bid + ask), np.nan)
    out = df.copy()
    out["mid_price"] = mid
    out = out[np.isfinite(out["mid_price"])]
    return out


def backtest_from_snapshots(
    ticker: str, option_type: str, cost_per_contract: float = 0.05
) -> Optional[pd.DataFrame]:
    dates = list_snapshots(ticker, option_type)
    if len(dates) < 2:
        return None
    d0, d1 = dates[-2], dates[-1]
    df0 = load_snapshot(ticker, option_type, d0)
    df1 = load_snapshot(ticker, option_type, d1)
    as_of = pd.to_datetime(df0["as_of"].iloc[0]).date() if "as_of" in df0.columns else None
    data0 = prepare_surface_data(df0, MIN_PRICE, as_of_date=as_of)
    if len(data0.price) == 0:
        return None
    _, (knots_x, knots_y) = make_design_matrices(data0.strike, data0.ttm_weeks)
    trace = fit_surface(data0, knots_x, knots_y)
    scored = score_points(trace, data0, knots_x=knots_x, knots_y=knots_y)

    df0_mid = snapshot_mid_prices(df0)
    df1_mid = snapshot_mid_prices(df1)
    if "expiration" in df0_mid.columns:
        df0_mid["expiration"] = pd.to_datetime(df0_mid["expiration"], utc=True, errors="coerce")
    if "expiration" in df1_mid.columns:
        df1_mid["expiration"] = pd.to_datetime(df1_mid["expiration"], utc=True, errors="coerce")
    merged = df0_mid.merge(
        df1_mid,
        on=["contractSymbol", "strike", "expiration"],
        suffixes=("_t0", "_t1"),
    )
    join_cols = ["strike", "expiration"]
    if "contractSymbol" in merged.columns and "contractSymbol" in scored.columns:
        if scored["contractSymbol"].ne("").any():
            join_cols = ["contractSymbol", "strike", "expiration"]
    merged = merged.merge(scored, on=join_cols, how="left")
    merged["date"] = d0
    merged["next_date"] = d1
    merged["option_type"] = option_type
    merged = merged.rename(
        columns={"mid_price_t0": "mid_price", "mid_price_t1": "next_mid_price"}
    )
    quotes = merged[
        [
            "date",
            "next_date",
            "strike",
            "expiration",
            "option_type",
            "mid_price",
            "next_mid_price",
            "signal",
        ]
    ].dropna(subset=["signal"])
    return backtest_signals(quotes, cost_per_contract=cost_per_contract)


def main() -> None:
    if pm is None:
        raise SystemExit(f"Install pymc to run: {_IMPORT_ERROR}")

    as_of = dt.datetime.now(dt.timezone.utc).date()
    surfaces = {}
    for option_type in ("call", "put"):
        df = fetch_option_data(TICKER, option_type, MAX_EXPIRIES)
        save_snapshot(df, TICKER, option_type, as_of)
        data = prepare_surface_data(df, MIN_PRICE, as_of_date=as_of)
        if len(data.price) == 0:
            raise RuntimeError(f"No option price data after filtering for {option_type}.")
        _, (knots_x, knots_y) = make_design_matrices(data.strike, data.ttm_weeks)
        trace = fit_surface(data, knots_x, knots_y)
        trace.to_netcdf(f"{TICKER.lower()}_{option_type}_trace.nc")
        scored = score_points(trace, data, knots_x=knots_x, knots_y=knots_y)
        scored.to_csv(f"{TICKER.lower()}_{option_type}_signals.csv", index=False)
        lam_x = summarize_lambda_levels(trace, "loglam_x", L_LEVELS)
        lam_y = summarize_lambda_levels(trace, "loglam_y", L_LEVELS)
        lam_x.to_csv(f"{TICKER.lower()}_{option_type}_lambda_x_variance.csv", index=False)
        lam_y.to_csv(f"{TICKER.lower()}_{option_type}_lambda_y_variance.csv", index=False)

        backtest = backtest_from_snapshots(TICKER, option_type)
        if backtest is not None:
            backtest.to_csv(f"{TICKER.lower()}_{option_type}_backtest.csv", index=False)
        surfaces[option_type] = build_posterior_mean_surface(
            trace,
            data,
            option_type,
            TICKER,
            knots_x=knots_x,
            knots_y=knots_y,
        )

    if "call" in surfaces and "put" in surfaces:
        call_surface, call_points, call_title, call_scene = surfaces["call"]
        put_surface, put_points, put_title, put_scene = surfaces["put"]
        fig = make_subplots(
            rows=1,
            cols=2,
            specs=[[{"type": "surface"}, {"type": "surface"}]],
            subplot_titles=(call_title, put_title),
        )
        fig.add_trace(call_surface, row=1, col=1)
        fig.add_trace(call_points, row=1, col=1)
        fig.add_trace(put_surface, row=1, col=2)
        fig.add_trace(put_points, row=1, col=2)
        fig.update_layout(
            scene=call_scene,
            scene2=put_scene,
            margin=dict(l=0, r=0, t=70, b=0),
        )
        fig.write_html(f"{TICKER.lower()}_pspline_surface.html", include_plotlyjs="cdn", auto_open=True)


if __name__ == "__main__":
    main()
