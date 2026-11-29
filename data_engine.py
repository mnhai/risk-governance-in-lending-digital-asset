import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests


BINANCE_MIRRORS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
]


def fetch_realtime_price(symbol: str = "ETHUSDT") -> float:
    """Fetch the latest Binance spot price trying multiple official mirror domains."""
    last_err = None
    for base_url in BINANCE_MIRRORS:
        try:
            response = requests.get(
                f"{base_url}/api/v3/ticker/price",
                params={"symbol": symbol},
                timeout=10,
            )
            response.raise_for_status()
            price = float(response.json()["price"])
            if np.isfinite(price) and price > 0:
                return price
        except Exception as e:
            last_err = e
            continue
    raise ConnectionError(f"Không thể kết nối API Binance qua các mirror. Lỗi: {last_err}")


def fetch_historical_data(symbol: str = "ETHUSDT", days: int = 1095) -> pd.DataFrame:
    """Fetch daily candles and exclude the still-open daily candle."""
    now = datetime.now(timezone.utc)
    end_time = int(now.timestamp() * 1000)
    start_time = int((now - timedelta(days=days + 2)).timestamp() * 1000)

    working_base_url = None
    for base_url in BINANCE_MIRRORS:
        try:
            test_res = requests.get(
                f"{base_url}/api/v3/klines",
                params={"symbol": symbol, "interval": "1d", "limit": 1},
                timeout=10,
            )
            if test_res.status_code == 200:
                working_base_url = base_url
                break
        except Exception:
            continue

    if not working_base_url:
        raise ConnectionError("Không thể kết nối lấy nến lịch sử Binance qua các mirror.")

    url = f"{working_base_url}/api/v3/klines"
    all_klines = []
    current_start = start_time

    print(f"Đang kéo dữ liệu lịch sử từ Binance ({working_base_url})...")
    while current_start < end_time:
        response = requests.get(
            url,
            params={
                "symbol": symbol,
                "interval": "1d",
                "startTime": current_start,
                "endTime": end_time,
                "limit": 1000,
            },
            timeout=20,
        )
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        all_klines.extend(batch)
        next_start = int(batch[-1][0]) + 1
        if next_start <= current_start:
            raise RuntimeError("Binance pagination không tiến về phía trước.")
        current_start = next_start

    if not all_klines:
        raise RuntimeError("Không nhận được nến lịch sử từ Binance.")

    columns = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "qav", "num_trades", "tbbv", "tbqv", "ignore",
    ]
    df = pd.DataFrame(all_klines, columns=columns)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")

    # Prevent a partial current-day candle from contaminating calibration.
    df = df[df["close_time"] < end_time].copy()
    df = df.dropna(subset=["close"]).sort_values("open_time")
    df = df.drop_duplicates(subset=["open_time"], keep="last")
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["log_return"])
    if len(df) < 100:
        raise RuntimeError(f"Chỉ có {len(df)} quan sát hợp lệ; cần tối thiểu 100.")
    return df.reset_index(drop=True)


def _batch_garch_nll(
    eps2: np.ndarray,
    sample_var: float,
    omega_vec: np.ndarray,
    alpha_vec: np.ndarray,
    beta_vec: np.ndarray,
) -> np.ndarray:
    """Evaluate Gaussian GARCH(1,1) negative log-likelihood for a batch of parameters."""
    g = int(omega_vec.size)
    var = np.full(g, sample_var, dtype=np.float64)
    nll = np.zeros(g, dtype=np.float64)
    for e2 in eps2:
        var_safe = np.maximum(var, 1e-14)
        nll += np.log(var_safe) + e2 / var_safe
        var = omega_vec + alpha_vec * e2 + beta_vec * var_safe
    return 0.5 * nll


def fit_garch_11(non_jump_daily_log_returns: np.ndarray) -> dict:
    """Fit a stationary GARCH(1,1) model using pure-NumPy Gaussian QMLE."""
    arr = np.asarray(non_jump_daily_log_returns, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 30:
        raise ValueError("Cần ít nhất 30 quan sát lợi suất hữu hạn để ước lượng GARCH(1,1).")

    eps = arr - float(np.mean(arr))
    eps2 = eps ** 2
    sample_var = float(np.var(eps, ddof=1))
    if not math.isfinite(sample_var) or sample_var <= 1e-16:
        return {
            "omega": 1e-16,
            "alpha": 0.0,
            "beta": 0.0,
            "long_run_annual_vol": 1e-8,
            "current_annual_vol": 1e-8,
            "current_daily_var": 1e-16,
            "persistence": 0.0,
        }

    # Stage 1: Coarse variance-targeted 2D grid over stationary (alpha, beta)
    alphas = np.linspace(0.01, 0.30, 15)
    betas = np.linspace(0.55, 0.97, 22)
    aa, bb = np.meshgrid(alphas, betas, indexing="ij")
    mask = (aa + bb) <= 0.994
    a_vec = aa[mask]
    b_vec = bb[mask]
    w_vec = np.maximum(sample_var * (1.0 - a_vec - b_vec), 1e-12)
    nlls = _batch_garch_nll(eps2, sample_var, w_vec, a_vec, b_vec)
    best_idx = int(np.argmin(nlls))
    w_best = float(w_vec[best_idx])
    a_best = float(a_vec[best_idx])
    b_best = float(b_vec[best_idx])

    # Stage 2: Multi-resolution local coordinate refinement in 3D (omega, alpha, beta)
    for da, db, dw in ((0.04, 0.04, 0.25), (0.012, 0.012, 0.08), (0.003, 0.003, 0.025)):
        a_grid = np.linspace(max(0.0, a_best - da), min(0.994, a_best + da), 5)
        b_grid = np.linspace(max(0.0, b_best - db), min(0.994, b_best + db), 5)
        w_grid = np.maximum(w_best * np.linspace(1.0 - dw, 1.0 + dw, 5), 1e-12)
        ww, aa, bb = np.meshgrid(w_grid, a_grid, b_grid, indexing="ij")
        stat_mask = (ww > 1e-12) & (aa >= 0.0) & (bb >= 0.0) & ((aa + bb) <= 0.994)
        w_cand = np.append(ww[stat_mask], w_best)
        a_cand = np.append(aa[stat_mask], a_best)
        b_cand = np.append(bb[stat_mask], b_best)
        cand_nll = _batch_garch_nll(eps2, sample_var, w_cand, a_cand, b_cand)
        idx = int(np.argmin(cand_nll))
        w_best = float(w_cand[idx])
        a_best = float(a_cand[idx])
        b_best = float(b_cand[idx])

    v = sample_var
    for e2 in eps2:
        v = w_best + a_best * float(e2) + b_best * v
    current_daily_var = max(float(v), 1e-16)
    persistence = float(a_best + b_best)
    long_run_daily_var = float(w_best / max(1.0 - persistence, 1e-6))

    return {
        "omega": float(w_best),
        "alpha": float(a_best),
        "beta": float(b_best),
        "long_run_annual_vol": float(math.sqrt(max(long_run_daily_var, 1e-16) * 365.0)),
        "current_annual_vol": float(math.sqrt(current_daily_var * 365.0)),
        "current_daily_var": current_daily_var,
        "persistence": persistence,
    }


def calibrate_merton_parameters(
    df: pd.DataFrame,
    jump_threshold_sigma: float = 3.0,
) -> dict:
    """Calibrate an asymmetric downside-jump diffusion from daily log returns.

    mu is the annualized mean log return on non-downside-jump days. The jump
    component is added separately, so no Merton arithmetic-drift compensator
    is applied in simulation (avoids counting historical jumps twice).
    """
    if "log_return" not in df:
        raise KeyError("DataFrame phải có cột log_return.")

    returns = np.asarray(df["log_return"].dropna(), dtype=float)
    returns = returns[np.isfinite(returns)]
    if returns.size < 100:
        raise ValueError("Không đủ dữ liệu lợi suất để hiệu chỉnh Merton.")
    if jump_threshold_sigma <= 0:
        raise ValueError("jump_threshold_sigma phải > 0.")

    daily_sigma_all = float(np.std(returns, ddof=1))
    threshold = jump_threshold_sigma * daily_sigma_all
    jump_mask = returns < -threshold
    negative_jumps = returns[jump_mask]
    diffusion_returns = returns[~jump_mask]

    if diffusion_returns.size < 30:
        raise ValueError("Quá ít quan sát diffusion sau khi tách downside jumps.")

    mu_log_annual = float(np.mean(diffusion_returns) * 365.0)
    sigma_annual = float(np.std(diffusion_returns, ddof=1) * np.sqrt(365.0))
    observation_years = returns.size / 365.0
    jump_intensity = float(negative_jumps.size / observation_years)

    if negative_jumps.size:
        jump_mean = float(np.mean(negative_jumps))
        # With one observed jump, its sample dispersion cannot be estimated.
        jump_std = float(np.std(negative_jumps, ddof=1)) if negative_jumps.size > 1 else 0.0
    else:
        jump_mean, jump_std = 0.0, 0.0

    garch_params = fit_garch_11(diffusion_returns)

    return {
        "mu": mu_log_annual,
        "mu_diffusion_log": mu_log_annual,
        "sigma": max(sigma_annual, 1e-8),
        "lam": jump_intensity,
        "mu_j": jump_mean,
        "sigma_j": max(jump_std, 0.0),
        "jump_count": int(negative_jumps.size),
        "observations": int(returns.size),
        "jump_threshold_sigma": float(jump_threshold_sigma),
        "jump_threshold_daily": float(threshold),
        "calibration_method": "downside-only threshold jumps; non-jump log-return diffusion",
        "garch": garch_params,
    }
