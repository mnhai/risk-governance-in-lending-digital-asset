import math

import numpy as np

from config import ModelConfig


def _norm_ppf_array(p: np.ndarray) -> np.ndarray:
    """Vectorized Acklam (2003) inverse standard normal CDF (max error < 1.15e-9)."""
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.empty_like(p_arr, dtype=np.float64)

    mask_low = p_arr < p_low
    mask_high = p_arr > p_high
    mask_mid = (~mask_low) & (~mask_high)

    if np.any(mask_low):
        q = np.sqrt(-2.0 * np.log(p_arr[mask_low]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        out[mask_low] = num / den

    if np.any(mask_mid):
        q = p_arr[mask_mid] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        out[mask_mid] = num / den

    if np.any(mask_high):
        q = np.sqrt(-2.0 * np.log(1.0 - p_arr[mask_high]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        out[mask_high] = -(num / den)

    return out


def _truncated_neg_normal_g(beta: float) -> float:
    """Evaluate g(beta) = beta + phi(beta)/Phi(beta) without underflow/cancellation."""
    if beta >= -5.0:
        phi = math.exp(-0.5 * beta * beta) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * math.erfc(-beta / math.sqrt(2.0))
        return beta + phi / max(Phi, 1e-300)
    t = -beta
    c = 0.0
    for k in range(30, 0, -1):
        c = k / (t + c)
    return c


def _calibrate_truncated_normal_loc(target_mean: float, sigma: float) -> float:
    """Find exact pre-truncation mean mu_pre so E[X | X <= 0] == target_mean."""
    target = float(target_mean)
    sig = float(sigma)
    if target >= 0.0:
        raise ValueError("target_mean phải < 0.")
    if sig <= 0.0:
        return target

    def _trunc_mean(mu: float) -> float:
        return -sig * _truncated_neg_normal_g(-mu / sig)

    lo = target
    hi = max(0.0, target + sig)
    hi_cap = max(1e4 * sig, 10.0 * sig * sig / max(abs(target), 1e-12))
    while _trunc_mean(hi) < target and hi < hi_cap:
        hi = min(hi_cap, max(sig, hi * 2.0))

    tol = 1e-12 * max(1.0, abs(target), sig)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _trunc_mean(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


def _truncated_neg_normal_var(target_mean: float, sigma: float) -> float:
    """Exact Var(X | X <= 0) for mean-preserving truncated negative normal."""
    target = float(target_mean)
    sig = float(sigma)
    if target >= 0.0 or sig <= 1e-12:
        return 0.0

    mu_pre = _calibrate_truncated_normal_loc(target, sig)
    beta = -mu_pre / sig
    if beta >= -5.0:
        g = _truncated_neg_normal_g(beta)
        mills = max(g - beta, 0.0)
        return max((sig * sig) * (1.0 - mills * g), 0.0)

    # Deep-tail branch (beta < -5.0): continued-fraction identity avoids cancellation
    t = -beta
    c2 = 0.0
    for k in range(30, 1, -1):
        c2 = k / (t + c2)
    c1 = 1.0 / (t + c2)
    return max((sig * sig) * c1 * (c2 - c1), 0.0)


def _sample_truncated_negative_normal(
    rng: np.random.Generator,
    target_mean: float,
    sigma: float,
    size: int,
) -> np.ndarray:
    """Sample strictly negative jumps with exact target_mean preservation."""
    n = int(size)
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    target = float(target_mean)
    sig = float(sigma)
    if target >= 0.0:
        return np.zeros(n, dtype=np.float64)
    if sig <= 1e-12:
        return np.full(n, target, dtype=np.float64)

    mu_pre = _calibrate_truncated_normal_loc(target, sig)
    beta = -mu_pre / sig
    p_max = 0.5 * math.erfc(-beta / math.sqrt(2.0))

    if beta >= -6.5 and p_max > 1e-11:
        u = rng.uniform(1e-15, 1.0 - 1e-15, size=n)
        z = _norm_ppf_array(u * p_max)
        return np.minimum(mu_pre + sig * z, -1e-15)

    # Deep-tail branch (beta < -6.5): Robert (1995) exponential-proposal rejection sampler
    t = -beta
    alpha_star = 0.5 * (t + math.sqrt(t * t + 4.0))
    accepted = np.empty(n, dtype=np.float64)
    filled = 0
    while filled < n:
        need = n - filled
        batch = max(need + 16, int(math.ceil(need * 1.15)))
        u1 = rng.uniform(1e-15, 1.0, size=batch)
        u2 = rng.uniform(0.0, 1.0, size=batch)
        y = t - np.log(u1) / alpha_star
        accept_mask = u2 <= np.exp(-0.5 * (y - alpha_star) ** 2)
        y_acc = y[accept_mask]
        take = min(need, int(y_acc.size))
        if take > 0:
            accepted[filled : filled + take] = y_acc[:take]
            filled += take
    return np.minimum(mu_pre - sig * accepted, -1e-15)


def simulate_merton_jump_diffusion(
    S0: float,
    params: dict,
    config: ModelConfig,
) -> np.ndarray:
    """Simulate downside-jump ETH price paths under a Merton-style process.

    params['mu'] is the annualized log drift of non-jump observations. For a
    Poisson count N, the sum of N iid Normal(mu_j, sigma_j^2) jumps is sampled
    as Normal(N*mu_j, sqrt(N)*sigma_j), which handles multiple jumps correctly.
    When config.enable_garch_volatility is True and params['garch'] is present,
    daily conditional variance evolves via GARCH(1,1) across horizon days.
    When config.use_truncated_downside_jumps is True, individual jumps are
    sampled from a mean-preserving Normal truncated strictly below 0.
    """
    config.validate()
    if not np.isfinite(S0) or S0 <= 0:
        raise ValueError("S0 phải là giá dương và hữu hạn.")

    n_sims = int(config.n_sims)
    n_steps = int(config.horizon_days * config.steps_per_day)
    dt = 1.0 / (365.0 * config.steps_per_day)

    mu = float(params["mu_diffusion_log"] if "mu_diffusion_log" in params else params["mu"])
    sigma = float(params["sigma"])
    lam = float(params["lam"])
    mu_j = float(params["mu_j"])
    sigma_j = float(params["sigma_j"])
    if sigma < 0 or lam < 0 or sigma_j < 0:
        raise ValueError("sigma, lambda và sigma_j không được âm.")

    rng = np.random.default_rng(config.seed)
    z = rng.standard_normal((n_steps, n_sims))

    jump_counts = rng.poisson(lam * dt, size=(n_steps, n_sims))
    if config.use_truncated_downside_jumps:
        jump_totals = np.zeros((n_steps, n_sims), dtype=np.float64)
        flat_counts = jump_counts.ravel()
        nz_idx = np.flatnonzero(flat_counts > 0)
        if nz_idx.size > 0:
            nz_counts = flat_counts[nz_idx]
            total_jumps = int(np.sum(nz_counts))
            indiv = _sample_truncated_negative_normal(rng, mu_j, sigma_j, total_jumps)
            offsets = np.concatenate(([0], np.cumsum(nz_counts[:-1], dtype=np.intp)))
            jump_totals.ravel()[nz_idx] = np.add.reduceat(indiv, offsets)
    else:
        jump_totals = rng.normal(
            loc=mu_j * jump_counts,
            scale=sigma_j * np.sqrt(jump_counts),
        )

    garch_dict = params.get("garch")
    use_garch = False
    if config.enable_garch_volatility and isinstance(garch_dict, dict):
        try:
            omega = float(garch_dict["omega"])
            alpha = float(garch_dict["alpha"])
            beta = float(garch_dict["beta"])
            current_daily_var = float(garch_dict["current_daily_var"])
            if (
                math.isfinite(omega)
                and math.isfinite(alpha)
                and math.isfinite(beta)
                and math.isfinite(current_daily_var)
                and omega > 0.0
                and alpha >= 0.0
                and beta >= 0.0
                and (alpha + beta) < 1.0
                and current_daily_var > 0.0
            ):
                use_garch = True
        except (KeyError, TypeError, ValueError):
            use_garch = False

    if use_garch:
        daily_var = np.full(n_sims, current_daily_var, dtype=np.float64)
        diffusion = np.empty((n_steps, n_sims), dtype=np.float64)
        steps_per_day = float(config.steps_per_day)
        if config.use_truncated_downside_jumps:
            eff_mu_j = mu_j if mu_j < 0.0 else 0.0
            indiv_jump_var = _truncated_neg_normal_var(mu_j, sigma_j)
        else:
            eff_mu_j = mu_j
            indiv_jump_var = sigma_j ** 2
        jump_daily_mean = (lam / 365.0) * eff_mu_j
        jump_daily_var = (lam / 365.0) * (eff_mu_j ** 2 + indiv_jump_var)
        for day_idx in range(config.horizon_days):
            s0 = day_idx * config.steps_per_day
            s1 = (day_idx + 1) * config.steps_per_day
            # Subtract jump second moment v_J from conditional GARCH variance (ARJI-GARCH)
            diff_daily_var = np.maximum(daily_var - jump_daily_var, 1e-12)
            step_sigma = np.sqrt(diff_daily_var / steps_per_day)
            day_diff = z[s0:s1, :] * step_sigma[None, :]
            diffusion[s0:s1, :] = day_diff
            day_jump = np.sum(jump_totals[s0:s1, :], axis=0)
            day_eps = np.sum(day_diff, axis=0) + (day_jump - jump_daily_mean)
            daily_var = np.maximum(omega + alpha * (day_eps ** 2) + beta * daily_var, 1e-12)
    else:
        diffusion = sigma * np.sqrt(dt) * z

    # mu is calibrated as the mean log return of non-jump observations.
    # Therefore it is already a log-drift: do not subtract 0.5*sigma^2 again,
    # and do not apply an arithmetic-drift jump compensator.
    log_returns = mu * dt + diffusion + jump_totals

    price_paths = np.empty((n_steps + 1, n_sims), dtype=np.float64)
    price_paths[0, :] = float(S0)
    price_paths[1:, :] = S0 * np.exp(np.cumsum(log_returns, axis=0))
    return price_paths
