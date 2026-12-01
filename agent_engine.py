"""Rule-based agent layer for crypto-collateralized lending stress tests.

Borrower agents hold heterogeneous ETH collateral sizes and use different
fractions of the protocol's maximum LTV. A protocol monitor evaluates each
position using a lagged Chainlink-style oracle. Liquidator agents execute
greedily in descending marginal-profit order against shared DEX pool depth and
configured gas costs, executing only profitable marginal trades.
"""

import math

import numpy as np

from config import ModelConfig


def generate_borrower_population(config: ModelConfig) -> dict:
    """Generate one reproducible heterogeneous borrower population.

    Sizes follow shifted Pareto (default, whale-heavy DeFi distribution) or
    lognormal with mean normalized to 1 ETH * scale. Utilization is sampled
    uniformly within the configured interval. Profiles stay fixed across LTV
    candidates so candidate comparisons use common agents.
    """
    rng = np.random.default_rng(config.seed + 1)
    dist_mode = getattr(config, "borrower_distribution", "pareto")
    if dist_mode == "pareto":
        alpha = float(getattr(config, "borrower_pareto_alpha", 1.8))
        raw_sizes = rng.pareto(alpha, size=config.n_borrower_agents) + 0.15
    elif dist_mode == "lognormal":
        sigma = float(config.borrower_size_sigma)
        raw_sizes = rng.lognormal(mean=-0.5 * sigma**2, sigma=sigma, size=config.n_borrower_agents)
    else:
        raise ValueError("borrower_distribution phải là 'pareto' hoặc 'lognormal'.")
    scale = float(getattr(config, "borrower_collateral_scale", 1.0))
    collateral_eth = (raw_sizes / np.mean(raw_sizes)) * scale
    utilization = rng.uniform(
        config.min_borrow_utilization,
        config.max_borrow_utilization,
        size=config.n_borrower_agents,
    )
    return {
        "collateral_eth": collateral_eth.astype(float),
        "borrow_utilization": utilization.astype(float),
    }


def scale_borrower_population(base_population: dict, scale: float) -> dict:
    """Scale a base borrower population preserving exact Common Random Numbers."""
    scale_val = float(scale)
    if not math.isfinite(scale_val) or scale_val <= 0.0:
        raise ValueError("scale phải là số hữu hạn > 0.")
    return {
        "collateral_eth": np.asarray(base_population["collateral_eth"], dtype=float) * scale_val,
        "borrow_utilization": np.asarray(base_population["borrow_utilization"], dtype=float).copy(),
    }


def _estimate_slippage_array(
    notional_usd: np.ndarray,
    config: ModelConfig,
    effective_liquidity: float | np.ndarray | None = None,
) -> np.ndarray:
    """Estimate execution slippage supporting both QuoterV2 curves and TVL proxy with LP haircut."""
    notional = np.maximum(np.asarray(notional_usd, dtype=float), 0.0)
    base_liq = max(float(config.dex_liquidity_usd), 1.0)
    eff_liq = (
        np.maximum(np.asarray(effective_liquidity, dtype=float), 1.0)
        if effective_liquidity is not None
        else base_liq
    )
    if config.use_uniswap_v3_quoter and len(config.slippage_curve_notional_usd) >= 2:
        xp = np.asarray(config.slippage_curve_notional_usd, dtype=float)
        fp = np.asarray(config.slippage_curve_rates, dtype=float)
        if xp[0] > 0.0:
            xp = np.concatenate(([0.0], xp))
            fp = np.concatenate(([0.0], fp))
        if effective_liquidity is not None:
            liq_scale = np.clip(eff_liq / base_liq, 1e-6, 1.0)
            eff_notional = notional / liq_scale
        else:
            eff_notional = notional
        slip = np.interp(eff_notional, xp, fp, left=0.0, right=float(fp[-1]))
        return np.clip(slip, 0.0, 0.9999)
    ratio = notional / eff_liq
    slip = config.slippage_coefficient * np.power(ratio, config.slippage_exponent)
    return np.clip(slip, 0.0, config.max_slippage)


def _lagged_oracle_price(
    price_paths: np.ndarray,
    step: int,
    delay_steps: float,
    oracle_anchor_price: float,
) -> np.ndarray:
    """Interpolate in log-price space for fractional oracle delays."""
    n_steps = price_paths.shape[0] - 1
    effective_index = max(0.0, min(float(step) - delay_steps, float(n_steps)))
    lo = int(np.floor(effective_index))
    hi = min(lo + 1, n_steps)
    weight = effective_index - lo
    log_p0 = np.log(np.maximum(price_paths[lo], 1e-12))
    log_p1 = np.log(np.maximum(price_paths[hi], 1e-12))
    simulated_lagged = np.exp((1.0 - weight) * log_p0 + weight * log_p1)
    market_anchor = float(price_paths[0, 0])
    return simulated_lagged * (float(oracle_anchor_price) / market_anchor)


def _context_signature(
    paths: np.ndarray,
    config: ModelConfig,
    oracle_anchor: float,
    flex_price_paths: np.ndarray | None,
) -> tuple:
    haircut_pct = float(getattr(config, "liquidity_haircut_pct", 0.0))
    haircut_trigger = float(getattr(config, "liquidity_haircut_trigger_pct", 0.15))
    haircut_recovery = int(getattr(config, "liquidity_haircut_recovery_steps", 0))
    flex_sig = (
        ("custom", id(flex_price_paths), np.asarray(flex_price_paths).shape)
        if flex_price_paths is not None
        else ("mode", config.flex_price_mode, float(config.flex_initial_price_usd), float(config.flex_scenario_shock_pct))
    )
    return (
        paths.shape,
        float(paths[0, 0]),
        float(oracle_anchor),
        int(config.steps_per_day),
        int(config.horizon_days),
        float(config.oracle_delay_hours),
        float(config.borrow_apr),
        float(config.dex_liquidity_usd),
        haircut_pct,
        haircut_trigger,
        haircut_recovery,
        flex_sig,
    )


def precompute_simulation_context(
    price_paths: np.ndarray,
    config: ModelConfig,
    oracle_anchor_price: float | None = None,
    flex_price_paths: np.ndarray | None = None,
) -> dict:
    """Precompute scale- and LB-invariant path, oracle, and LP Haircut arrays once per CRN run."""
    config.validate()
    paths = np.asarray(price_paths, dtype=float)
    if paths.ndim != 2 or paths.shape[0] < 2:
        raise ValueError("price_paths phải có shape (n_steps + 1, n_sims).")
    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError("price_paths chứa giá không hợp lệ.")

    n_rows, n_sims = paths.shape
    if n_sims != config.n_sims:
        raise ValueError(
            f"Số price paths ({n_sims}) không khớp config.n_sims ({config.n_sims})."
        )
    n_steps = n_rows - 1
    s0 = float(paths[0, 0])
    if not np.allclose(paths[0], s0):
        raise ValueError("Tất cả price paths phải có cùng giá khởi tạo.")
    oracle_anchor = float(oracle_anchor_price if oracle_anchor_price is not None else s0)
    if oracle_anchor <= 0:
        raise ValueError("oracle_anchor_price phải > 0.")

    if flex_price_paths is not None:
        flex_prices = np.asarray(flex_price_paths, dtype=float)
        if flex_prices.shape == (n_rows,):
            flex_prices = np.repeat(flex_prices[:, None], n_sims, axis=1)
        elif flex_prices.shape != (n_rows, n_sims):
            raise ValueError(f"flex_price_paths shape ({flex_prices.shape}) không khớp (n_steps + 1, n_sims).")
    elif config.flex_price_mode == "scenario" and config.flex_scenario_shock_pct != 0.0:
        base_flex_p = float(config.flex_initial_price_usd)
        shocked_flex_p = base_flex_p * (1.0 + float(config.flex_scenario_shock_pct))
        flex_prices = np.full((n_rows, n_sims), shocked_flex_p)
        flex_prices[0, :] = base_flex_p
    else:
        flex_prices = np.full((n_rows, n_sims), float(config.flex_initial_price_usd))

    initial_flex_price = float(flex_prices[0, 0])
    if initial_flex_price <= 0:
        raise ValueError("initial_flex_price phải > 0.")

    eps = 1e-10
    delay_steps = max(0.0, config.oracle_delay_hours * config.steps_per_day / 24.0)
    dt_years = 1.0 / (365.0 * config.steps_per_day)
    interest_factor = float(np.exp(config.borrow_apr * dt_years))

    steps_arr = np.arange(1, n_rows, dtype=float)
    eff_idx = np.clip(steps_arr - delay_steps, 0.0, float(n_steps))
    lo_idx = np.floor(eff_idx).astype(np.intp)
    hi_idx = np.minimum(lo_idx + 1, n_steps)
    weights = (eff_idx - lo_idx)[:, None]
    log_paths = np.log(np.maximum(paths, 1e-12))
    oracle_prices = np.exp((1.0 - weights) * log_paths[lo_idx] + weights * log_paths[hi_idx]) * (
        float(oracle_anchor) / s0
    )

    cum_interest = np.power(interest_factor, steps_arr)
    terminal_interest = float(cum_interest[-1])
    denom_price = np.maximum(cum_interest[:, None] * flex_prices[1:], eps)
    price_ratio = oracle_prices / denom_price
    min_price_ratio = np.min(price_ratio, axis=0)

    haircut_pct = float(getattr(config, "liquidity_haircut_pct", 0.0))
    haircut_enabled = haircut_pct > 0.0
    haircut_trigger = float(getattr(config, "liquidity_haircut_trigger_pct", 0.15))
    haircut_recovery = int(getattr(config, "liquidity_haircut_recovery_steps", 0))
    effective_liquidity_usd = np.full(n_sims, float(config.dex_liquidity_usd), dtype=float)
    has_haircut_triggered = np.zeros(n_sims, dtype=bool)
    if haircut_enabled:
        effective_liquidity_by_step = np.empty((n_steps, n_sims), dtype=float)
        steps_since_haircut = np.full(n_sims, -1, dtype=np.int32)
        rolling_window_steps = max(1, int(config.steps_per_day))
        effective_liquidity_history: list[float] = [float(config.dex_liquidity_usd)]
        for step_idx in range(n_steps):
            step = step_idx + 1
            lookback_step = max(0, step - rolling_window_steps)
            lookback_price = paths[lookback_step]
            m_price = paths[step]
            drop_24h = (lookback_price - m_price) / np.maximum(lookback_price, eps)
            drop_from_s0 = (paths[0] - m_price) / np.maximum(paths[0], eps)
            path_drop = np.maximum(drop_24h, drop_from_s0)

            new_triggers = (path_drop >= haircut_trigger) & ~has_haircut_triggered
            if np.any(new_triggers):
                has_haircut_triggered |= new_triggers
                effective_liquidity_usd = np.where(
                    has_haircut_triggered,
                    float(config.dex_liquidity_usd) * (1.0 - haircut_pct),
                    float(config.dex_liquidity_usd),
                )
                steps_since_haircut[new_triggers] = 0

            if haircut_recovery > 0:
                recovering = has_haircut_triggered & (steps_since_haircut >= 0)
                steps_since_haircut[recovering] += 1
                recovered = steps_since_haircut >= haircut_recovery
                if np.any(recovered):
                    effective_liquidity_usd[recovered] = float(config.dex_liquidity_usd)
                    has_haircut_triggered[recovered] = False
                    steps_since_haircut[recovered] = -1

            effective_liquidity_by_step[step_idx] = effective_liquidity_usd
            effective_liquidity_history.append(float(np.mean(effective_liquidity_usd)))
    else:
        effective_liquidity_by_step = None
        effective_liquidity_history = [float(config.dex_liquidity_usd)] * n_rows

    return {
        "_signature": _context_signature(paths, config, oracle_anchor, flex_price_paths),
        "n_rows": n_rows,
        "n_steps": n_steps,
        "n_sims": n_sims,
        "s0": s0,
        "oracle_anchor": oracle_anchor,
        "flex_prices": flex_prices,
        "initial_flex_price": initial_flex_price,
        "interest_factor": interest_factor,
        "oracle_prices": oracle_prices,
        "cum_interest": cum_interest,
        "terminal_interest": terminal_interest,
        "min_price_ratio": min_price_ratio,
        "haircut_pct": haircut_pct,
        "haircut_enabled": haircut_enabled,
        "effective_liquidity_usd": effective_liquidity_usd,
        "has_haircut_triggered": has_haircut_triggered,
        "effective_liquidity_by_step": effective_liquidity_by_step,
        "effective_liquidity_history": effective_liquidity_history,
    }


def evaluate_hf_breach_invariance(
    ltv: float,
    lt: float,
    config: ModelConfig,
    base_borrower_population: dict,
    precomputed_context: dict,
) -> dict:
    """Compute exact P(HF Breach) metrics analytically (strictly invariant to LB, Scale, and LP Haircut)."""
    eps = 1e-10
    s0 = float(precomputed_context["s0"])
    oracle_anchor = float(precomputed_context["oracle_anchor"])
    initial_flex_price = float(precomputed_context["initial_flex_price"])
    min_price_ratio = precomputed_context["min_price_ratio"]
    n_sims = int(precomputed_context["n_sims"])

    collateral_profile = np.asarray(base_borrower_population["collateral_eth"], dtype=float)
    utilization = np.asarray(base_borrower_population["borrow_utilization"], dtype=float)
    initial_debt_flex_1d = (collateral_profile * s0 * float(ltv) * utilization) / initial_flex_price
    initial_oracle_hf_1d = (
        collateral_profile * oracle_anchor * float(lt)
        / np.maximum(initial_debt_flex_1d * initial_flex_price, eps)
    )

    if bool(np.any(initial_debt_flex_1d <= eps)):
        oracle_prices = precomputed_context["oracle_prices"]
        cum_interest = precomputed_context["cum_interest"]
        flex_prices = precomputed_context["flex_prices"]
        min_hf = np.repeat(initial_oracle_hf_1d[:, None], n_sims, axis=1)
        pos = initial_debt_flex_1d > eps
        if np.any(pos):
            denom = np.maximum(cum_interest[:, None] * flex_prices[1:], eps)
            mpr = np.min(oracle_prices / denom, axis=0)
            coeff = (collateral_profile[pos] * float(lt)) / initial_debt_flex_1d[pos]
            min_hf[pos] = np.minimum(initial_oracle_hf_1d[pos, None], coeff[:, None] * mpr[None, :])
    else:
        base_hf_coeff = (collateral_profile * float(lt)) / initial_debt_flex_1d
        min_hf = np.minimum(
            initial_oracle_hf_1d[:, None],
            base_hf_coeff[:, None] * min_price_ratio[None, :],
        )

    min_hf_per_scenario = np.min(min_hf, axis=0)
    breach_mask = min_hf_per_scenario < 1.0
    successes = int(np.sum(breach_mask))
    p_hat = successes / n_sims
    z = 1.959963984540054
    z2 = z * z
    denom_w = 1.0 + z2 / n_sims
    center = (p_hat + z2 / (2.0 * n_sims)) / denom_w
    half_w = z * math.sqrt(p_hat * (1.0 - p_hat) / n_sims + z2 / (4.0 * n_sims * n_sims)) / denom_w
    ci_low = max(0.0, float(center - half_w))
    ci_high = min(1.0, float(center + half_w))

    return {
        "breach_mask": breach_mask,
        "hf_breach_count": successes,
        "n_sims": n_sims,
        "p_hf_breach": float(p_hat),
        "p_hf_breach_ci95_low": ci_low,
        "p_hf_breach_ci95_high": ci_high,
        "mean_min_hf": float(np.mean(min_hf_per_scenario)),
        "borrower_hf_breach_rate": float(np.mean(np.any(min_hf < 1.0, axis=1))),
        "min_hf_per_scenario": min_hf_per_scenario,
    }


def simulate_agent_based_portfolio(
    price_paths: np.ndarray,
    ltv: float,
    config: ModelConfig,
    borrower_population: dict,
    oracle_anchor_price: float | None = None,
    flex_price_paths: np.ndarray | None = None,
    precomputed_context: dict | None = None,
) -> dict:
    """Simulate borrower/protocol/liquidator interactions for all MC paths.

    Asset architecture:
      - Collateral: ETH (quantity maintained in Collateral_ETH)
      - Debt: FLEX (quantity maintained in Debt_FLEX)
      - Numeraire: USD (used to value collateral, debt, Health Factor, and shortfall)

    Valuation formulas:
      Collateral_USD(t) = Collateral_ETH(t) * ETH_USD_Oracle_Price(t)
      Debt_USD(t) = Debt_FLEX(t) * FLEX_USD_Price(t)
      HF(t) = [Collateral_USD(t) * Liquidation_Threshold] / Debt_USD(t)

    FLEX price modes:
      - Mode A (pegged): FLEX/USD = 1.0 constant throughout horizon.
      - Mode B (scenario): flex_price_paths provided or flex_scenario_shock_pct applied.

    Metric definitions (all per Monte Carlo scenario, portfolio level):
      * Health_Factor_Breach: some borrower has oracle HF < 1 at some step.
      * Liquidation_Flag: at least one liquidation was EXECUTED (subset of HF breach).
      * Bad_Debt = Realized_Shortfall + Closeout_Shortfall (USD).
          - Realized: debt left on borrowers whose collateral was fully seized.
          - Closeout: shortfall on borrowers still holding collateral at horizon end.
      * Peak_Liquidation_Slippage: highest pool-impact applied to an interim batch.
    """
    config.validate()
    paths = np.asarray(price_paths, dtype=float)
    if paths.ndim != 2 or paths.shape[0] < 2:
        raise ValueError("price_paths phải có shape (n_steps + 1, n_sims).")
    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError("price_paths chứa giá không hợp lệ.")

    n_rows, n_sims = paths.shape
    if n_sims != config.n_sims:
        raise ValueError(
            f"Số price paths ({n_sims}) không khớp config.n_sims ({config.n_sims})."
        )
    n_steps = n_rows - 1
    collateral_profile = np.asarray(borrower_population["collateral_eth"], dtype=float)
    utilization = np.asarray(borrower_population["borrow_utilization"], dtype=float)
    if collateral_profile.ndim != 1 or utilization.shape != collateral_profile.shape:
        raise ValueError("Borrower population không hợp lệ.")
    if collateral_profile.size != config.n_borrower_agents:
        raise ValueError("Số borrower agents không khớp config.n_borrower_agents.")

    s0 = float(paths[0, 0])
    if not np.allclose(paths[0], s0):
        raise ValueError("Tất cả price paths phải có cùng giá khởi tạo.")
    oracle_anchor = float(oracle_anchor_price if oracle_anchor_price is not None else s0)
    if oracle_anchor <= 0:
        raise ValueError("oracle_anchor_price phải > 0.")

    expected_sig = _context_signature(paths, config, oracle_anchor, flex_price_paths)
    ctx = (
        precomputed_context
        if isinstance(precomputed_context, dict) and precomputed_context.get("_signature") == expected_sig
        else precompute_simulation_context(
            paths,
            config,
            oracle_anchor_price=oracle_anchor,
            flex_price_paths=flex_price_paths,
        )
    )

    flex_prices = ctx["flex_prices"]
    initial_flex_price = float(ctx["initial_flex_price"])

    # ------------------------------------------------------------------
    # Initial Portfolios (Borrower agents x Monte Carlo scenarios)
    # ------------------------------------------------------------------
    n_agents = int(collateral_profile.size)
    initial_debt_usd_per_agent_1d = collateral_profile * s0 * float(ltv) * utilization
    initial_debt_usd = float(np.sum(initial_debt_usd_per_agent_1d))
    initial_debt_flex_1d = initial_debt_usd_per_agent_1d / initial_flex_price
    initial_debt_flex = float(np.sum(initial_debt_flex_1d))

    eps = 1e-10
    interest_factor = float(ctx["interest_factor"])
    oracle_prices = ctx["oracle_prices"]
    cum_interest = ctx["cum_interest"]
    terminal_interest = float(ctx["terminal_interest"])
    min_price_ratio = ctx["min_price_ratio"]

    initial_oracle_hf_1d = (
        collateral_profile * oracle_anchor * config.liquidation_threshold
        / np.maximum(initial_debt_flex_1d * initial_flex_price, eps)
    )

    collateral_eth = np.repeat(collateral_profile[:, None], n_sims, axis=1)
    debt_flex = np.repeat((initial_debt_flex_1d * terminal_interest)[:, None], n_sims, axis=1)
    liquidation_events = np.zeros((n_agents, n_sims), dtype=np.int32)
    full_liquidation_events = np.zeros((n_agents, n_sims), dtype=np.int32)
    slippage_cost = np.zeros(n_sims, dtype=float)
    peak_liquidation_slippage = np.zeros(n_sims, dtype=float)

    haircut_pct = float(ctx["haircut_pct"])
    haircut_enabled = bool(ctx["haircut_enabled"])
    effective_liquidity_usd = ctx["effective_liquidity_usd"]
    has_haircut_triggered = ctx["has_haircut_triggered"]
    effective_liquidity_by_step = ctx["effective_liquidity_by_step"]
    effective_liquidity_history = list(ctx["effective_liquidity_history"])

    gas_cost_usd = float(config.liquidation_gas_cost_usd)
    gas_cost_total = np.zeros(n_sims, dtype=float)
    partial_batch_steps = 0

    # Exact pre-breach screening invariant:
    # Paths where no borrower ever breaches HF < 1.0 cannot trigger liquidations,
    # so collateral, debt, and min_hf remain exact without stepping through steps.
    has_zero_debt_agent = bool(np.any(initial_debt_flex_1d <= eps))
    if has_zero_debt_agent:
        min_hf = np.repeat(initial_oracle_hf_1d[:, None], n_sims, axis=1)
        active_idx = np.arange(n_sims, dtype=np.intp)
    else:
        base_hf_coeff = (collateral_profile * config.liquidation_threshold) / initial_debt_flex_1d
        min_hf = np.minimum(
            initial_oracle_hf_1d[:, None],
            base_hf_coeff[:, None] * min_price_ratio[None, :],
        )
        min_agent_coeff = float(np.min(base_hf_coeff))
        active_mask = (min_agent_coeff * min_price_ratio) < 1.0
        active_idx = np.flatnonzero(active_mask)

    # ------------------------------------------------------------------
    # Exact Step-by-Step Liquidation Loop (Active Breaching Paths Only)
    # ------------------------------------------------------------------
    if active_idx.size > 0:
        a_coll = np.repeat(collateral_profile[:, None], active_idx.size, axis=1)
        a_debt = np.repeat(initial_debt_flex_1d[:, None], active_idx.size, axis=1)
        a_min_hf = np.repeat(initial_oracle_hf_1d[:, None], active_idx.size, axis=1)
        a_liq_events = np.zeros((n_agents, active_idx.size), dtype=np.int32)
        a_full_liq_events = np.zeros((n_agents, active_idx.size), dtype=np.int32)
        a_slip_cost = np.zeros(active_idx.size, dtype=float)
        a_peak_slip = np.zeros(active_idx.size, dtype=float)
        a_gas_spent = np.zeros(active_idx.size, dtype=float)

        a_paths = paths[:, active_idx]
        a_oracle = oracle_prices[:, active_idx]
        a_flex = flex_prices[:, active_idx]

        for step_idx in range(n_steps):
            step = step_idx + 1
            market_price = a_paths[step]
            oracle_price = a_oracle[step_idx]
            flex_p = a_flex[step]

            # Accrue interest in FLEX debt tokens
            a_debt *= interest_factor

            # USD valuations
            debt_usd = a_debt * flex_p[None, :]
            collateral_usd = a_coll * oracle_price[None, :]

            # Health Factor evaluation
            hf = (collateral_usd * config.liquidation_threshold) / np.maximum(debt_usd, eps)
            a_min_hf = np.minimum(a_min_hf, hf)

            # State B: Eligible for liquidation
            eligible = (hf < 1.0) & (a_debt > eps) & (a_coll > eps)
            if not np.any(eligible):
                continue

            # Dynamic Close Factor (Aave V3-style HF-based escalation)
            if config.enable_dynamic_close_factor:
                use_full_cf = hf < config.hf_full_liquidation_threshold
                effective_close_factor = np.where(
                    use_full_cf,
                    float(config.full_liquidation_close_factor),
                    float(config.close_factor),
                )
            else:
                use_full_cf = np.zeros_like(eligible, dtype=bool)
                effective_close_factor = float(config.close_factor)

            # Close factor limits the repayable FLEX debt
            repay_requested_flex = a_debt * effective_close_factor
            repay_requested_usd = repay_requested_flex * flex_p[None, :]

            # Collateral seized in USD and converted to ETH
            seize_requested_usd = repay_requested_usd * (1.0 + config.liquidation_bonus)
            seize_requested_eth = seize_requested_usd / np.maximum(oracle_price[None, :], eps)

            # Collateral actually available to seize
            seize_amount_eth = np.minimum(a_coll, seize_requested_eth)
            # Cap repayment if collateral was fully seized
            repay_actual_usd = np.minimum(
                repay_requested_usd,
                seize_amount_eth * oracle_price[None, :] / (1.0 + config.liquidation_bonus),
            )
            repay_actual_flex = repay_actual_usd / np.maximum(flex_p[None, :], eps)
            sale_notional_usd = seize_amount_eth * market_price[None, :]

            # Liquidator agents assess order flow against shared pool depth & gas cost
            step_eff_liq = (
                effective_liquidity_by_step[step_idx, active_idx]
                if effective_liquidity_by_step is not None
                else None
            )

            if config.enable_greedy_liquidation:
                remaining = eligible & (repay_actual_usd > eps)
                execute = np.zeros_like(eligible, dtype=bool)
                cum_flow = np.zeros(active_idx.size, dtype=float)
                cum_proceeds = np.zeros(active_idx.size, dtype=float)
                step_slip_cost = np.zeros(active_idx.size, dtype=float)

                for _ in range(n_agents):
                    p_idx = np.flatnonzero(np.any(remaining, axis=0))
                    if p_idx.size == 0:
                        break
                    rem_sub = remaining[:, p_idx]
                    notional_sub = sale_notional_usd[:, p_idx]
                    repay_sub = repay_actual_usd[:, p_idx]
                    eff_liq_sub = step_eff_liq[None, p_idx] if step_eff_liq is not None else None

                    cand_flow = cum_flow[None, p_idx] + notional_sub
                    cand_slip = _estimate_slippage_array(cand_flow, config, eff_liq_sub)
                    cand_total_proceeds = cand_flow * (1.0 - cand_slip)
                    marginal_proceeds = np.maximum(cand_total_proceeds - cum_proceeds[None, p_idx], 0.0)
                    marginal_profit = marginal_proceeds - repay_sub - gas_cost_usd
                    masked_profit = np.where(rem_sub, marginal_profit, -np.inf)

                    best_agent = np.argmax(masked_profit, axis=0)
                    col_range = np.arange(p_idx.size, dtype=np.intp)
                    best_profit = masked_profit[best_agent, col_range]
                    take = best_profit > 0.0

                    if np.any(~take):
                        # No remaining agent is profitable at current cum_flow; more flow can only worsen slippage
                        remaining[:, p_idx[~take]] = False
                    if not np.any(take):
                        break

                    take_cols = np.flatnonzero(take)
                    win_p = p_idx[take]
                    win_a = best_agent[take]
                    execute[win_a, win_p] = True
                    remaining[win_a, win_p] = False

                    win_notional = sale_notional_usd[win_a, win_p]
                    win_proceeds = marginal_proceeds[win_a, take_cols]
                    cum_flow[win_p] += win_notional
                    cum_proceeds[win_p] += win_proceeds
                    step_slip_cost[win_p] += np.maximum(win_notional - win_proceeds, 0.0)

                executed_notional = cum_flow
                step_slippage = _estimate_slippage_array(executed_notional, config, step_eff_liq)
            else:
                preliminary_flow = np.sum(np.where(eligible, sale_notional_usd, 0.0), axis=0)
                preliminary_slippage = _estimate_slippage_array(preliminary_flow, config, step_eff_liq)
                preliminary_profit = (
                    sale_notional_usd * (1.0 - preliminary_slippage[None, :])
                    - repay_actual_usd
                    - gas_cost_usd
                )
                candidates = eligible & (preliminary_profit > 0.0) & (repay_actual_usd > eps)

                # Reprice the executable flow once and execute profitable liquidations
                executable_flow = np.sum(np.where(candidates, sale_notional_usd, 0.0), axis=0)
                step_slippage = _estimate_slippage_array(executable_flow, config, step_eff_liq)
                final_profit = (
                    sale_notional_usd * (1.0 - step_slippage[None, :])
                    - repay_actual_usd
                    - gas_cost_usd
                )
                execute = candidates & (final_profit > 0.0)
                executed_notional = np.sum(np.where(execute, sale_notional_usd, 0.0), axis=0)
                step_slip_cost = executed_notional * step_slippage

            elig_cnt = np.sum(eligible, axis=0)
            exec_cnt = np.sum(execute, axis=0)
            partial_batch_steps += int(np.sum((exec_cnt > 0) & (exec_cnt < elig_cnt)))

            # State C: Executed liquidations
            executed_seize_eth = np.where(execute, seize_amount_eth, 0.0)
            executed_repay_flex = np.where(execute, repay_actual_flex, 0.0)

            a_coll = np.maximum(a_coll - executed_seize_eth, 0.0)
            a_debt = np.maximum(a_debt - executed_repay_flex, 0.0)
            a_liq_events += execute.astype(np.int32)
            a_full_liq_events += (execute & use_full_cf).astype(np.int32)

            a_gas_spent += exec_cnt.astype(float) * gas_cost_usd
            a_slip_cost += step_slip_cost
            a_peak_slip = np.maximum(
                a_peak_slip, np.where(exec_cnt > 0, step_slippage, 0.0)
            )

        collateral_eth[:, active_idx] = a_coll
        debt_flex[:, active_idx] = a_debt
        min_hf[:, active_idx] = a_min_hf
        liquidation_events[:, active_idx] = a_liq_events
        full_liquidation_events[:, active_idx] = a_full_liq_events
        slippage_cost[active_idx] = a_slip_cost
        peak_liquidation_slippage[active_idx] = a_peak_slip
        gas_cost_total[active_idx] = a_gas_spent

    # ------------------------------------------------------------------
    # Terminal Closeout (Going-Concern: settle only distressed positions)
    # ------------------------------------------------------------------
    final_market_price = paths[-1]
    final_oracle_price = oracle_prices[-1]
    final_flex_price = flex_prices[-1]

    terminal_debt_usd = debt_flex * final_flex_price[None, :]
    terminal_notional_by_agent = collateral_eth * final_market_price[None, :]
    has_open_debt = terminal_debt_usd > eps
    collateral_exhausted = collateral_eth <= eps
    terminal_market_hf = np.where(
        has_open_debt,
        (collateral_eth * final_market_price[None, :] * config.liquidation_threshold)
        / np.maximum(terminal_debt_usd, eps),
        np.inf,
    )
    terminal_oracle_hf = np.where(
        has_open_debt,
        (collateral_eth * final_oracle_price[None, :] * config.liquidation_threshold)
        / np.maximum(terminal_debt_usd, eps),
        np.inf,
    )
    needs_terminal_closeout = (
        has_open_debt
        & (~collateral_exhausted)
        & ((terminal_market_hf < 1.0) | (terminal_oracle_hf < 1.0))
    )

    terminal_sell_notional = np.where(needs_terminal_closeout, terminal_notional_by_agent, 0.0)
    terminal_flow = np.sum(terminal_sell_notional, axis=0)
    terminal_slippage = _estimate_slippage_array(
        terminal_flow,
        config,
        effective_liquidity_usd if haircut_enabled else None,
    )
    terminal_recovery = terminal_sell_notional * (1.0 - terminal_slippage[None, :])

    slippage_cost += terminal_flow * terminal_slippage
    realized_bad_debt_by_agent = np.where(collateral_exhausted, terminal_debt_usd, 0.0)
    unhealthy_closeout_by_agent = np.where(
        needs_terminal_closeout,
        np.maximum(terminal_debt_usd - terminal_recovery, 0.0),
        0.0,
    )
    bad_debt_by_agent = realized_bad_debt_by_agent + unhealthy_closeout_by_agent
    bad_debt_scenarios = np.sum(bad_debt_by_agent, axis=0)

    realized_shortfall = np.sum(realized_bad_debt_by_agent, axis=0)
    closeout_shortfall = np.sum(unhealthy_closeout_by_agent, axis=0)
    unhealthy_closeout_shortfall = closeout_shortfall
    healthy_closeout_shortfall = np.zeros(n_sims, dtype=float)

    liquidation_events_per_scenario = np.sum(liquidation_events, axis=0)
    liquidation_flag = liquidation_events_per_scenario > 0
    minimum_hf_per_scenario = np.min(min_hf, axis=0)

    # Borrower-level summary rates across population
    borrower_hf_breach_rate = float(np.mean(np.any(min_hf < 1.0, axis=1)))
    borrower_liquidation_rate = float(np.mean(np.any(liquidation_events > 0, axis=1)))
    borrower_bad_debt_rate = float(np.mean(np.any(bad_debt_by_agent > eps, axis=1)))

    return {
        "Initial_Debt": initial_debt_usd,
        "Initial_Debt_USD": initial_debt_usd,
        "Initial_Debt_FLEX": initial_debt_flex,
        "Terminal_Collateral_ETH": collateral_eth,
        "Terminal_Debt_FLEX": debt_flex,
        "Bad_Debt_Scenarios": bad_debt_scenarios,
        "Realized_Shortfall_Scenarios": realized_shortfall,
        "Closeout_Shortfall_Scenarios": closeout_shortfall,
        "Unhealthy_Closeout_Shortfall_Scenarios": unhealthy_closeout_shortfall,
        "Healthy_Closeout_Shortfall_Scenarios": healthy_closeout_shortfall,
        "Peak_Liquidation_Slippage_Scenarios": peak_liquidation_slippage,
        "Liquidation_Flag_Scenarios": liquidation_flag,
        "Health_Factor_Breach_Scenarios": minimum_hf_per_scenario < 1.0,
        "Liquidation_Events_Scenarios": liquidation_events_per_scenario,
        "Full_Liquidation_Events_Scenarios": np.sum(full_liquidation_events, axis=0),
        "Minimum_Health_Factor_Scenarios": minimum_hf_per_scenario,
        "Slippage_Cost_Scenarios": slippage_cost,
        "Borrower_Agents": int(collateral_profile.size),
        "Borrower_HF_Breach_Rate": borrower_hf_breach_rate,
        "Borrower_Liquidation_Rate": borrower_liquidation_rate,
        "Borrower_Bad_Debt_Rate": borrower_bad_debt_rate,
        "FLEX_Price_Mode": config.flex_price_mode,
        "FLEX_Initial_Price": initial_flex_price,
        "FLEX_Price_Source": getattr(config, "flex_price_source", "assumed"),
        # Liquidity Crunch diagnostics
        "Liquidity_Haircut_Active": haircut_enabled,
        "Liquidity_Haircut_Pct": haircut_pct if haircut_enabled else 0.0,
        "Liquidity_Crunch_Steps": int(np.sum(has_haircut_triggered)),
        "Liquidity_Crunch_Scenario_Rate": float(np.mean(has_haircut_triggered)) if haircut_enabled else 0.0,
        "Liquidity_Crunch_Scenarios": has_haircut_triggered,
        "Effective_Liquidity_Final_USD": float(np.mean(effective_liquidity_usd)),
        "Effective_Liquidity_Scenarios": effective_liquidity_usd,
        "Effective_Liquidity_History": effective_liquidity_history,
        # Greedy Liquidation & Gas Cost diagnostics
        "Greedy_Liquidation_Active": bool(config.enable_greedy_liquidation),
        "Partial_Batch_Liquidation_Steps": int(partial_batch_steps),
        "Liquidation_Gas_Cost_Total_Scenarios": gas_cost_total,
    }
