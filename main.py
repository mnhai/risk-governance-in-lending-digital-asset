from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import sys

import numpy as np
import pandas as pd
from dataclasses import replace

from agent_engine import (
    evaluate_hf_breach_invariance,
    generate_borrower_population,
    precompute_simulation_context,
    scale_borrower_population,
    simulate_agent_based_portfolio,
)
from config import ModelConfig
from data_engine import fetch_historical_data, fetch_realtime_price, calibrate_merton_parameters
from onchain_engine import (
    build_uniswap_v3_slippage_curve,
    fetch_chainlink_oracle_data,
    fetch_uniswap_liquidity,
)
from simulation import simulate_merton_jump_diffusion


def _ltv_grid(config: ModelConfig) -> list[float]:
    n = int(round((config.max_ltv - config.min_ltv) / config.ltv_step))
    return [round(config.min_ltv + i * config.ltv_step, 10) for i in range(n + 1)]


def _cvar_upper_tail(losses: np.ndarray, alpha: float = 0.99) -> float:
    """Empirical Expected Shortfall using exactly the upper (1-alpha) tail mass."""
    values = np.sort(np.asarray(losses, dtype=float))
    if values.size == 0:
        return 0.0
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha phải thuộc (0, 1).")
    tail_mass = (1.0 - alpha) * values.size
    if tail_mass <= 0:
        return float(values[-1])
    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole
    total = float(np.sum(values[-whole:])) if whole else 0.0
    if fraction > 1e-12:
        total += fraction * float(values[-whole - 1])
    return total / tail_mass


def _bootstrap_cvar_ratio_ci(
    losses: np.ndarray,
    initial_debt: float,
    alpha: float = 0.99,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Vectorized 95% bootstrap confidence interval for CVaR(alpha) / initial_debt."""
    arr = np.asarray(losses, dtype=np.float64).ravel()
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha phải thuộc (0, 1).")
    if arr.size == 0:
        return (0.0, 0.0)
    if np.max(arr) <= 0.0:
        return (0.0, 0.0)
    debt = float(initial_debt)
    if not math.isfinite(debt) or debt <= 0.0:
        return (np.inf, np.inf)

    n = int(arr.size)
    tail_mass = (1.0 - float(alpha)) * n
    if tail_mass <= 0.0:
        tail_mass = 1.0
    whole = int(np.floor(tail_mass))
    frac = tail_mass - whole
    k_need = max(1, whole + (1 if frac > 1e-12 else 0))

    rng = np.random.default_rng(int(seed))
    pos = arr[arr > 0.0]
    m = int(pos.size)
    boot_ratios = np.empty(int(n_boot), dtype=np.float64)

    if m <= 0.25 * n:
        # Exact sparse-mixture speedup: Binomial(n, m/n) positive count + draws from pos
        k_pos = rng.binomial(n, m / float(n), size=int(n_boot))
        denom = tail_mass * debt
        for i, k in enumerate(k_pos):
            k_int = int(k)
            if k_int == 0:
                boot_ratios[i] = 0.0
                continue
            sampled = pos[rng.integers(0, m, size=k_int)]
            if k_int <= whole:
                total = float(np.sum(sampled))
            elif k_int < k_need:
                # k_int == whole and frac > 1e-12: remaining tail weight is on 0.0
                total = float(np.sum(sampled))
            else:
                part = np.partition(sampled, k_int - k_need)
                top = part[k_int - k_need :]
                if frac > 1e-12:
                    total = float(np.sum(top) - (1.0 - frac) * np.min(top))
                else:
                    total = float(np.sum(top))
            boot_ratios[i] = total / denom
    else:
        denom = tail_mass * debt
        chunk_size = 100
        for start in range(0, int(n_boot), chunk_size):
            end = min(start + chunk_size, int(n_boot))
            b_sz = end - start
            idx = rng.integers(0, n, size=(b_sz, n))
            samples = arr[idx]
            part = np.partition(samples, n - k_need, axis=1)
            top = part[:, n - k_need :]
            if frac > 1e-12:
                # top has k_need = whole + 1 elements; smallest of top is the (whole+1)-th largest
                totals = np.sum(top, axis=1) - (1.0 - frac) * np.min(top, axis=1)
            else:
                totals = np.sum(top, axis=1)
            boot_ratios[start:end] = totals / denom

    return float(np.quantile(boot_ratios, 0.025)), float(np.quantile(boot_ratios, 0.975))


def _wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a simulated event probability.

    The interval measures finite Monte Carlo sampling error only. It does not
    include uncertainty in calibrated parameters or model assumptions.
    """
    if trials <= 0:
        raise ValueError("trials phải > 0.")
    if successes < 0 or successes > trials:
        raise ValueError("successes phải nằm trong [0, trials].")
    p_hat = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denominator
    half_width = (
        z
        * np.sqrt(p_hat * (1.0 - p_hat) / trials + z2 / (4.0 * trials * trials))
        / denominator
    )
    return max(0.0, float(center - half_width)), min(1.0, float(center + half_width))


# ---------------------------------------------------------------------------
# LTV feasibility and selection (Phase 1 of the roadmap)
#
# Core logic, in plain words:
#   for each LTV on the grid (ascending):
#       simulate -> metrics
#       feasible = ALL active limits hold
#           (probabilities are judged on the Wilson 95% UPPER bound)
#   optimal LTV = the largest feasible LTV; if none is feasible -> None
#                 (the model never falls back to a "closest" LTV).
# ---------------------------------------------------------------------------
_PROBABILITY_CONSTRAINTS = ("P(HF Breach)", "P(Liquidation)", "P(Bad Debt)")


def min_simulations_for_limit(limit: float, z: float = 1.959963984540054) -> float:
    """Smallest n_sims for which a Wilson upper bound can pass `limit`.

    Even with ZERO observed events the Wilson upper bound is z^2/(n+z^2), so a
    limit p is reachable only if n >= z^2 (1-p)/p. Below that, no LTV can ever
    be feasible when limits are judged on the upper bound.
    """
    if limit <= 0:
        return math.inf
    if limit >= 1:
        return 0.0
    return math.ceil(z * z * (1.0 - limit) / limit)


def evaluate_feasibility(
    row: dict,
    config: ModelConfig,
    use_ci_upper_bound: bool | None = None,
) -> list[tuple[str, float, float]]:
    """Return the violated constraints of one LTV candidate as (name, value, limit).

    An empty list means the candidate is feasible. Probability limits use the
    Wilson 95% upper bound when `use_ci_upper_bound` is True (default from
    config), otherwise the point estimate. CVaR99/InitialDebt is always the
    point estimate (a CI for the tail mean is not computed).
    """
    use_ci = config.use_ci_upper_bound if use_ci_upper_bound is None else use_ci_upper_bound

    def prob(name: str) -> float:
        return float(row[f"{name} CI95 High"] if use_ci else row[name])

    checks = []
    if config.max_hf_breach_probability is not None:
        checks.append(("P(HF Breach)", prob("P(HF Breach)"), config.max_hf_breach_probability))
    checks.extend([
        ("P(Liquidation)", prob("P(Liquidation)"), config.max_liquidation_probability),
        ("P(Bad Debt)", prob("P(Bad Debt)"), config.max_bad_debt_probability),
        ("CVaR99/InitialDebt", float(row["CVaR99/InitialDebt"]), config.max_cvar_ratio),
    ])
    return [(name, value, limit) for name, value, limit in checks if value > limit]


def format_violations(violations: list[tuple[str, float, float]], use_ci: bool) -> str:
    if not violations:
        return ""
    parts = []
    for name, value, limit in violations:
        tag = " (cận trên CI95)" if use_ci and name in _PROBABILITY_CONSTRAINTS else ""
        parts.append(f"{name}{tag} = {value:.2%} > {limit:.2%}")
    return "; ".join(parts)


def apply_feasibility(results_df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Add Feasible, Feasible (Point Est.) and Violated Constraints columns."""
    out = results_df.copy()
    feasible, feasible_point, reasons = [], [], []
    for row in out.to_dict("records"):
        violations = evaluate_feasibility(row, config)
        feasible.append(not violations)
        feasible_point.append(not evaluate_feasibility(row, config, use_ci_upper_bound=False))
        reasons.append(format_violations(violations, config.use_ci_upper_bound))
    out["Feasible (Point Est.)"] = feasible_point
    out["Feasible"] = feasible
    out["Violated Constraints"] = reasons
    return out


def select_optimal_ltv(rate_df: pd.DataFrame) -> dict:
    """Pick the largest feasible LTV for ONE APR scenario and record the evidence.

    Returns a status instead of guessing: if no LTV is feasible the optimum is
    None and `status == "NO_FEASIBLE_LTV"`. Also reports the next grid LTV that
    was rejected and why, whether the optimum sits on the grid's upper edge
    (a censored result), and any non-monotone pattern (a feasible LTV above an
    infeasible one), which would indicate Monte Carlo noise or model artefacts.
    """
    ordered = rate_df.sort_values("LTV").reset_index(drop=True)
    feasible = ordered[ordered["Feasible"]]
    if feasible.empty:
        lowest = ordered.iloc[0]
        return {
            "status": "NO_FEASIBLE_LTV",
            "optimal_ltv": None,
            "optimal_lt": None,
            "optimal_lb": None,
            "next_ltv": None,
            "next_ltv_violations": None,
            "lowest_tested_ltv": float(lowest["LTV"]),
            "lowest_tested_ltv_violations": str(lowest["Violated Constraints"]),
            "at_grid_upper_bound": False,
            "infeasible_ltv_below_optimal": [],
        }

    opt_row = feasible.iloc[-1]
    optimal = float(opt_row["LTV"])
    opt_lt = float(opt_row["LT"]) if "LT" in opt_row else (float(opt_row["LT*"]) if "LT*" in opt_row else None)
    opt_lb = float(opt_row["LB"]) if "LB" in opt_row else (float(opt_row["LB*"]) if "LB*" in opt_row else None)
    higher = ordered[ordered["LTV"] > optimal + 1e-9]
    below_infeasible = ordered[(ordered["LTV"] < optimal - 1e-9) & (~ordered["Feasible"])]
    next_row = higher.iloc[0] if not higher.empty else None
    return {
        "status": "OPTIMAL_FOUND",
        "optimal_ltv": optimal,
        "optimal_lt": opt_lt,
        "optimal_lb": opt_lb,
        "next_ltv": float(next_row["LTV"]) if next_row is not None else None,
        "next_ltv_violations": str(next_row["Violated Constraints"]) if next_row is not None else None,
        "lowest_tested_ltv": float(ordered.iloc[0]["LTV"]),
        "lowest_tested_ltv_violations": None,
        "at_grid_upper_bound": next_row is None,
        "infeasible_ltv_below_optimal": [float(x) for x in below_infeasible["LTV"]],
    }


def _reduce_per_ltv_for_limit(rate_df: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    """Evaluate feasibility and dynamically pick the best (LT, LB) bundle per LTV."""
    evaluated = apply_feasibility(rate_df, cfg)
    if evaluated.empty or evaluated["LTV"].is_unique:
        return evaluated

    reduced_rows = []
    for _, grp in evaluated.groupby("LTV", sort=True):
        feas_grp = grp[grp["Feasible"]]
        if not feas_grp.empty:
            sort_cols = [
                c
                for c in ("CVaR99/InitialDebt", "P(Bad Debt)", "P(HF Breach)", "LB", "LT")
                if c in feas_grp.columns
            ]
            best = feas_grp.sort_values(by=sort_cols, ascending=True).iloc[0] if sort_cols else feas_grp.iloc[0]
        else:
            work = grp.copy()
            work["_v_count"] = work["Violated Constraints"].map(
                lambda s: (str(s).count(";") + 1) if str(s).strip() else 0
            )
            sort_cols = ["_v_count"] + [
                c
                for c in ("P(HF Breach) CI95 High", "P(Bad Debt) CI95 High", "CVaR99/InitialDebt", "LB", "LT")
                if c in work.columns
            ]
            best = work.sort_values(by=sort_cols, ascending=True).iloc[0].drop(labels=["_v_count"])
        reduced_rows.append(best.to_dict())
    return pd.DataFrame(reduced_rows).sort_values("LTV").reset_index(drop=True)


def _sensitivity_record(limit_key: str, limit: float, decision: dict) -> dict:
    return {
        "limit": float(limit),
        limit_key: float(limit),  # Backward compatibility
        "optimal_ltv": decision["optimal_ltv"],
        "optimal_lt": decision.get("optimal_lt"),
        "optimal_lb": decision.get("optimal_lb"),
        "status": decision["status"],
        "next_ltv": decision["next_ltv"],
        "next_ltv_violations": decision["next_ltv_violations"],
        "lowest_tested_ltv": decision["lowest_tested_ltv"],
        "lowest_tested_ltv_violations": decision["lowest_tested_ltv_violations"],
    }


def liquidation_limit_sensitivity(
    rate_df: pd.DataFrame,
    config: ModelConfig,
    limits: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20),
) -> list[dict]:
    """Independent sensitivity: vary max_liquidation_probability holding other limits fixed.

    Answers: 'If the protocol tolerates higher liquidation risk, by how much can
    the optimal LTV increase?'
    """
    out = []
    for limit in limits:
        cfg = replace(config, max_liquidation_probability=float(limit))
        decision = select_optimal_ltv(_reduce_per_ltv_for_limit(rate_df, cfg))
        out.append(_sensitivity_record("liquidation_limit", limit, decision))
    return out


def hf_breach_limit_sensitivity(
    rate_df: pd.DataFrame,
    config: ModelConfig,
    limits: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20),
) -> list[dict]:
    """Independent sensitivity: vary max_hf_breach_probability holding other limits fixed.

    Evaluates protocol tolerance for borrowers entering unhealthy health factor territory.
    """
    out = []
    for limit in limits:
        cfg = replace(config, max_hf_breach_probability=float(limit))
        decision = select_optimal_ltv(_reduce_per_ltv_for_limit(rate_df, cfg))
        out.append(_sensitivity_record("hf_breach_limit", limit, decision))
    return out


def bad_debt_limit_sensitivity(
    rate_df: pd.DataFrame,
    config: ModelConfig,
    limits: tuple[float, ...] = (0.005, 0.01, 0.02, 0.03, 0.05),
) -> list[dict]:
    """Independent sensitivity: vary max_bad_debt_probability holding other limits fixed.

    Evaluates protocol solvency constraint sensitivity.
    """
    out = []
    for limit in limits:
        cfg = replace(config, max_bad_debt_probability=float(limit))
        decision = select_optimal_ltv(_reduce_per_ltv_for_limit(rate_df, cfg))
        out.append(_sensitivity_record("bad_debt_limit", limit, decision))
    return out


def cvar_ratio_limit_sensitivity(
    rate_df: pd.DataFrame,
    config: ModelConfig,
    limits: tuple[float, ...] = (0.005, 0.01, 0.02, 0.03, 0.05),
) -> list[dict]:
    """Independent sensitivity: vary max_cvar_ratio (CVaR99 / Initial Debt) holding other limits fixed.

    Evaluates tail loss tolerance sensitivity.
    """
    out = []
    for limit in limits:
        cfg = replace(config, max_cvar_ratio=float(limit))
        decision = select_optimal_ltv(_reduce_per_ltv_for_limit(rate_df, cfg))
        out.append(_sensitivity_record("cvar_limit", limit, decision))
    return out


def distress_joint_limit_sensitivity(
    rate_df: pd.DataFrame,
    config: ModelConfig,
    limits: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20),
) -> list[dict]:
    """Synchronized distress sweep: vary P(HF Breach) and P(Liquidation) limits together.

    Removes the P(HF) == P(Liq) cross-lock at low gas while holding solvency limits
    (max_bad_debt_probability and max_cvar_ratio) fixed.
    """
    out = []
    for limit in limits:
        cfg = replace(
            config,
            max_hf_breach_probability=float(limit),
            max_liquidation_probability=float(limit),
        )
        decision = select_optimal_ltv(_reduce_per_ltv_for_limit(rate_df, cfg))
        out.append(_sensitivity_record("distress_limit", limit, decision))
    return out


def comprehensive_risk_sensitivity(rate_df: pd.DataFrame, config: ModelConfig) -> dict:
    """Return all 4 independent sensitivities plus synchronized distress sensitivity."""
    return {
        "liquidation": liquidation_limit_sensitivity(rate_df, config),
        "hf_breach": hf_breach_limit_sensitivity(rate_df, config),
        "bad_debt": bad_debt_limit_sensitivity(rate_df, config),
        "cvar_ratio": cvar_ratio_limit_sensitivity(rate_df, config),
        "distress_joint": distress_joint_limit_sensitivity(rate_df, config),
    }


_DECISION_COLUMNS = [
    "LTV", "P(HF Breach)", "P(Liquidation)", "P(Bad Debt)",
    "Expected Loss", "CVaR99", "CVaR99/InitialDebt", "Feasible",
]


def format_decision_table(rate_df: pd.DataFrame, decision: dict) -> str:
    """Decision table: chosen LTV and the next LTV that was rejected."""
    ordered = rate_df.sort_values("LTV").reset_index(drop=True)
    rows = []
    if decision["optimal_ltv"] is not None:
        row = ordered[np.isclose(ordered["LTV"], decision["optimal_ltv"])].iloc[0]
        rows.append(("Optimal", row))
    if decision["next_ltv"] is not None:
        row = ordered[np.isclose(ordered["LTV"], decision["next_ltv"])].iloc[0]
        rows.append(("Next (bị loại)", row))
    if not rows:
        row = ordered.iloc[0]
        rows.append(("Thấp nhất đã thử", row))
    table = pd.DataFrame([{"Vai trò": role, **{c: r[c] for c in _DECISION_COLUMNS}} for role, r in rows])
    pct = lambda x: f"{x:.2%}"
    return table.to_string(index=False, formatters={
        "LTV": pct, "P(HF Breach)": pct, "P(Liquidation)": pct, "P(Bad Debt)": pct,
        "CVaR99/InitialDebt": pct,
        "Expected Loss": lambda x: f"${x:,.2f}", "CVaR99": lambda x: f"${x:,.2f}",
    })


_V2_LEGACY_COLUMNS = (
    "LTV",
    "Borrow APR",
    "P(HF Breach)",
    "P(HF Breach) CI95 Low",
    "P(HF Breach) CI95 High",
    "P(Liquidation)",
    "P(Liquidation) CI95 Low",
    "P(Liquidation) CI95 High",
    "P(Bad Debt)",
    "P(Bad Debt) CI95 Low",
    "P(Bad Debt) CI95 High",
    "Expected Loss",
    "P(Realized Shortfall)",
    "Expected Realized Loss",
    "Closeout Share of Expected Loss",
    "Peak Liquidation Slippage",
    "Expected Loss/InitialDebt",
    "Expected Slippage Cost",
    "Mean Minimum HF",
    "VaR99",
    "CVaR99",
    "CVaR99/InitialDebt",
    "Average Liquidation Events",
    "Borrower HF Breach Rate",
    "Borrower Liquidation Rate",
    "Borrower Bad Debt Rate",
)


def is_structurally_valid_bundle(
    ltv: float,
    lt: float,
    lb: float,
    min_lt_ltv_buffer: float = 0.03,
    max_lt_lb_product: float = 0.98,
) -> bool:
    """Enforce structural solvency bounds before simulating a (LTV, LT, LB) bundle."""
    vals = (ltv, lt, lb, min_lt_ltv_buffer, max_lt_lb_product)
    if not all(math.isfinite(float(v)) for v in vals):
        return False
    ltv_f, lt_f, lb_f = float(ltv), float(lt), float(lb)
    buf_f, prod_f = float(min_lt_ltv_buffer), float(max_lt_lb_product)
    return (
        0.0 < ltv_f < 1.0
        and 0.0 < lt_f <= 1.0
        and lb_f >= 0.0
        and (lt_f - ltv_f) >= buf_f - 1e-12
        and (lt_f * (1.0 + lb_f)) <= prod_f + 1e-12
    )


def generate_valid_parameter_bundles(
    ltv_values,
    lt_values,
    lb_values,
    min_lt_ltv_buffer: float = 0.03,
    max_lt_lb_product: float = 0.98,
) -> tuple[list[tuple[float, float, float]], int]:
    """Deduplicate, sort, and pre-filter candidate (LTV, LT, LB) parameter bundles."""
    ltv_grid = sorted({round(float(x), 6) for x in ltv_values})
    lt_grid = sorted({round(float(x), 6) for x in lt_values})
    lb_grid = sorted({round(float(x), 6) for x in lb_values})
    total_raw = len(ltv_grid) * len(lt_grid) * len(lb_grid)
    valid = [
        (ltv, lt, lb)
        for ltv in ltv_grid
        for lt in lt_grid
        for lb in lb_grid
        if is_structurally_valid_bundle(
            ltv,
            lt,
            lb,
            min_lt_ltv_buffer=min_lt_ltv_buffer,
            max_lt_lb_product=max_lt_lb_product,
        )
    ]
    return valid, total_raw


def summarize_portfolio_simulation(
    agent_result: dict,
    ltv: float,
    config: ModelConfig,
    compute_cvar_ci: bool = True,
) -> dict:
    """Summarize one portfolio Monte Carlo result into governance risk metrics."""
    bad_debts = np.asarray(agent_result["Bad_Debt_Scenarios"], dtype=float)
    n_sims = int(bad_debts.size)
    hf_breaches = np.asarray(agent_result["Health_Factor_Breach_Scenarios"], dtype=bool)
    liq_flags = np.asarray(agent_result["Liquidation_Flag_Scenarios"], dtype=bool)
    bad_debt_flags = bad_debts > 1e-8

    p_hf_breach = float(np.mean(hf_breaches))
    p_liquidation = float(np.mean(liq_flags))
    p_bad_debt = float(np.mean(bad_debt_flags))

    hf_ci = _wilson_interval(int(np.sum(hf_breaches)), n_sims)
    liquidation_ci = _wilson_interval(int(np.sum(liq_flags)), n_sims)
    bad_debt_ci = _wilson_interval(int(np.sum(bad_debt_flags)), n_sims)

    expected_loss = float(np.mean(bad_debts))
    realized = np.asarray(agent_result["Realized_Shortfall_Scenarios"], dtype=float)
    closeout = np.asarray(agent_result["Closeout_Shortfall_Scenarios"], dtype=float)
    unhealthy_closeout = np.asarray(
        agent_result.get("Unhealthy_Closeout_Shortfall_Scenarios", np.zeros_like(bad_debts)),
        dtype=float,
    )
    healthy_closeout = np.asarray(
        agent_result.get("Healthy_Closeout_Shortfall_Scenarios", np.zeros_like(bad_debts)),
        dtype=float,
    )
    expected_realized_loss = float(np.mean(realized))
    expected_closeout_shortfall = float(np.mean(closeout))
    closeout_share = expected_closeout_shortfall / expected_loss if expected_loss > 0 else np.nan

    expected_slippage_cost = float(np.mean(agent_result["Slippage_Cost_Scenarios"]))
    mean_minimum_hf = float(np.mean(agent_result["Minimum_Health_Factor_Scenarios"]))
    var_99 = float(np.quantile(bad_debts, 0.99))
    cvar_99 = _cvar_upper_tail(bad_debts, alpha=0.99)
    initial_debt = float(agent_result["Initial_Debt"])
    initial_debt_flex = float(agent_result.get("Initial_Debt_FLEX", initial_debt))
    cvar_ratio = cvar_99 / initial_debt if initial_debt > 0 else np.inf
    if compute_cvar_ci:
        cvar_ci = _bootstrap_cvar_ratio_ci(
            bad_debts,
            initial_debt,
            alpha=0.99,
            n_boot=500,
            seed=config.seed,
        )
    else:
        cvar_ci = (cvar_ratio, cvar_ratio)

    full_liq_arr = agent_result.get("Full_Liquidation_Events_Scenarios", 0.0)
    avg_full_liq_events = float(np.mean(full_liq_arr))

    return {
        "LTV": float(ltv),
        "LT": float(config.liquidation_threshold),
        "LB": float(config.liquidation_bonus),
        "Borrow APR": float(config.borrow_apr),
        "Initial Debt USD": initial_debt,
        "Initial Debt FLEX": initial_debt_flex,
        "Collateral Scale": float(config.borrower_collateral_scale),
        "P(HF Breach)": p_hf_breach,
        "P(HF Breach) CI95 Low": hf_ci[0],
        "P(HF Breach) CI95 High": hf_ci[1],
        "P(Liquidation)": p_liquidation,
        "P(Liquidation) CI95 Low": liquidation_ci[0],
        "P(Liquidation) CI95 High": liquidation_ci[1],
        "P(Bad Debt)": p_bad_debt,
        "P(Bad Debt) CI95 Low": bad_debt_ci[0],
        "P(Bad Debt) CI95 High": bad_debt_ci[1],
        "Expected Loss": expected_loss,
        "P(Realized Shortfall)": float(np.mean(realized > 1e-8)),
        "Expected Realized Loss": expected_realized_loss,
        "Expected Closeout Shortfall": expected_closeout_shortfall,
        "Expected Unhealthy Closeout Shortfall": float(np.mean(unhealthy_closeout)),
        "Expected Healthy Closeout Shortfall": float(np.mean(healthy_closeout)),
        "Closeout Share of Expected Loss": closeout_share,
        "Peak Liquidation Slippage": float(np.max(agent_result["Peak_Liquidation_Slippage_Scenarios"])),
        "Expected Loss/InitialDebt": expected_loss / initial_debt if initial_debt else np.inf,
        "Expected Slippage Cost": expected_slippage_cost,
        "Mean Minimum HF": mean_minimum_hf,
        "VaR99": var_99,
        "CVaR99": cvar_99,
        "CVaR99/InitialDebt": cvar_ratio,
        "CVaR99/InitialDebt CI95 Low": cvar_ci[0],
        "CVaR99/InitialDebt CI95 High": cvar_ci[1],
        "Average Liquidation Events": float(np.mean(agent_result["Liquidation_Events_Scenarios"])),
        "Average Full Liquidation Events": avg_full_liq_events,
        "Borrower HF Breach Rate": float(agent_result.get("Borrower_HF_Breach_Rate", 0.0)),
        "Borrower Liquidation Rate": float(agent_result.get("Borrower_Liquidation_Rate", 0.0)),
        "Borrower Bad Debt Rate": float(agent_result.get("Borrower_Bad_Debt_Rate", 0.0)),
        "Liquidity Crunch Rate": float(agent_result.get("Liquidity_Crunch_Scenario_Rate", 0.0)),
        "Mean Liquidation Gas Cost USD": float(
            np.mean(agent_result.get("Liquidation_Gas_Cost_Total_Scenarios", 0.0))
        ),
        "Partial Batch Liquidation Steps": int(agent_result.get("Partial_Batch_Liquidation_Steps", 0)),
    }


def summarize_liquidity_crunch_regimes(agent_result: dict) -> dict | None:
    """Split Monte Carlo scenario diagnostics into Normal vs. Liquidity Crunch regimes."""
    if not bool(agent_result.get("Liquidity_Haircut_Active", False)):
        return None

    crunch_mask = np.asarray(agent_result["Liquidity_Crunch_Scenarios"], dtype=bool)
    bad_debts = np.asarray(agent_result["Bad_Debt_Scenarios"], dtype=float)
    liq_flags = np.asarray(agent_result["Liquidation_Flag_Scenarios"], dtype=bool)
    hf_breaches = np.asarray(agent_result["Health_Factor_Breach_Scenarios"], dtype=bool)
    peak_slips = np.asarray(agent_result["Peak_Liquidation_Slippage_Scenarios"], dtype=float)
    slip_costs = np.asarray(agent_result["Slippage_Cost_Scenarios"], dtype=float)
    min_hfs = np.asarray(agent_result["Minimum_Health_Factor_Scenarios"], dtype=float)
    initial_debt = float(agent_result.get("Initial_Debt", 0.0))
    n_sims = int(crunch_mask.size)
    total_bd_all = float(np.sum(bad_debts))

    def _group_stats(mask: np.ndarray) -> dict:
        count = int(np.sum(mask))
        share = float(count / n_sims) if n_sims > 0 else 0.0
        if count == 0:
            return {
                "count": 0,
                "share": share,
                "p_hf_breach": 0.0,
                "p_liquidation": 0.0,
                "p_bad_debt": 0.0,
                "mean_peak_slippage": 0.0,
                "p99_peak_slippage": 0.0,
                "max_peak_slippage": 0.0,
                "mean_slippage_cost": 0.0,
                "mean_bad_debt": 0.0,
                "cvar99_bad_debt": 0.0,
                "cvar99_ratio": 0.0,
                "mean_min_hf": float("nan"),
                "share_of_total_bad_debt": 0.0,
            }
        bd_slice = bad_debts[mask]
        slip_slice = peak_slips[mask]
        cvar99_bd = _cvar_upper_tail(bd_slice, alpha=0.99)
        return {
            "count": count,
            "share": share,
            "p_hf_breach": float(np.mean(hf_breaches[mask])),
            "p_liquidation": float(np.mean(liq_flags[mask])),
            "p_bad_debt": float(np.mean(bd_slice > 1e-8)),
            "mean_peak_slippage": float(np.mean(slip_slice)),
            "p99_peak_slippage": float(np.quantile(slip_slice, 0.99)),
            "max_peak_slippage": float(np.max(slip_slice)),
            "mean_slippage_cost": float(np.mean(slip_costs[mask])),
            "mean_bad_debt": float(np.mean(bd_slice)),
            "cvar99_bad_debt": cvar99_bd,
            "cvar99_ratio": (cvar99_bd / initial_debt) if initial_debt > 0.0 else float("inf"),
            "mean_min_hf": float(np.mean(min_hfs[mask])),
            "share_of_total_bad_debt": float(np.sum(bd_slice) / total_bd_all) if total_bd_all > 1e-12 else 0.0,
        }

    return {
        "n_sims": n_sims,
        "haircut_pct": float(agent_result.get("Liquidity_Haircut_Pct", 0.0)),
        "initial_debt_usd": initial_debt,
        "normal": _group_stats(~crunch_mask),
        "crunch": _group_stats(crunch_mask),
        "all": _group_stats(np.ones(n_sims, dtype=bool)),
    }


def build_baseline_cache_key(
    snapshot: dict,
    config: ModelConfig,
    ltv_values,
    lt_values,
    lb_values,
    min_scale: float,
    max_scale: float | None,
    max_iter: int = 10,
    rel_tol: float = 0.025,
) -> tuple:
    """Build deterministic cache key for Baseline (0% LP Haircut) optimizer results.

    Intentionally excludes LP Haircut parameters (pct, trigger, recovery_steps) and
    transient borrower_collateral_scale so repeated Haircut sweeps reuse Baseline 0%.
    """
    mkt = snapshot.get("market") or {}
    cl = snapshot.get("chainlink") or {}
    uni = snapshot.get("uniswap") or {}
    merton = snapshot.get("merton") or {}
    garch = merton.get("garch") or {}
    quoter = snapshot.get("uniswap_quoter") or {}
    snap_sig = (
        round(float(mkt.get("binance_eth_price", 0.0)), 8),
        round(float(cl.get("oracle_price", 0.0)), 8),
        round(float(cl.get("oracle_p90_update_interval_hours", 0.0)), 8),
        round(float(uni.get("liquidity_usd", 0.0)), 2),
        round(float(merton.get("mu", 0.0)), 8),
        round(float(merton.get("sigma", 0.0)), 8),
        round(float(merton.get("lam", 0.0)), 8),
        round(float(garch.get("omega", 0.0)), 12),
        round(float(garch.get("alpha", 0.0)), 8),
        round(float(garch.get("beta", 0.0)), 8),
        tuple(round(float(x), 4) for x in quoter.get("notional_usd", ())),
        tuple(round(float(x), 8) for x in quoter.get("slippage", ())),
    )
    cfg_sig = (
        int(config.horizon_days),
        int(config.steps_per_day),
        int(config.n_sims),
        int(config.seed),
        int(config.n_borrower_agents),
        str(config.borrower_distribution),
        float(config.borrower_pareto_alpha),
        float(config.min_borrow_utilization),
        float(config.max_borrow_utilization),
        str(config.flex_price_mode),
        float(config.flex_initial_price_usd),
        float(config.flex_scenario_shock_pct),
        float(config.close_factor),
        bool(config.enable_dynamic_close_factor),
        float(config.hf_full_liquidation_threshold),
        float(config.full_liquidation_close_factor),
        float(config.min_lt_ltv_buffer),
        float(config.max_lt_lb_product),
        float(config.borrow_apr),
        float(config.liquidation_gas_cost_usd),
        bool(config.enable_greedy_liquidation),
        float(config.oracle_delay_hours),
        float(config.dex_liquidity_usd),
        bool(config.use_truncated_downside_jumps),
        bool(config.enable_garch_volatility),
        bool(config.use_uniswap_v3_quoter),
        tuple(round(float(x), 4) for x in config.slippage_curve_notional_usd),
        tuple(round(float(x), 8) for x in config.slippage_curve_rates),
        float(config.max_bad_debt_probability),
        float(config.max_cvar_ratio),
        float(config.max_liquidation_probability),
        float(config.max_hf_breach_probability) if config.max_hf_breach_probability is not None else None,
        bool(config.use_ci_upper_bound),
    )
    grid_sig = (
        tuple(round(float(x), 6) for x in ltv_values),
        tuple(round(float(x), 6) for x in lt_values),
        tuple(round(float(x), 6) for x in lb_values),
        round(float(min_scale), 8),
        round(float(max_scale), 8) if max_scale is not None else None,
        int(max_iter),
        round(float(rel_tol), 8),
    )
    return (snap_sig, cfg_sig, grid_sig)


def _build_hf_breach_pruned_result(
    ltv: float,
    lt: float,
    lb: float,
    config: ModelConfig,
    base_borrower_population: dict,
    min_scale: float,
    precomputed_context: dict,
    hf_inv: dict,
) -> dict:
    """Build schema-exact INFEASIBLE result when scale/LB-invariant P(HF Breach) exceeds ceiling."""
    s0 = float(precomputed_context["s0"])
    initial_flex_price = float(precomputed_context["initial_flex_price"])
    coll = np.asarray(base_borrower_population["collateral_eth"], dtype=float) * float(min_scale)
    util = np.asarray(base_borrower_population["borrow_utilization"], dtype=float)
    init_debt_usd = float(np.sum(coll * s0 * float(ltv) * util))
    init_debt_flex = init_debt_usd / initial_flex_price
    eff_liq_history = [float(x) for x in precomputed_context["effective_liquidity_history"]]
    haircut_enabled = bool(precomputed_context["haircut_enabled"])
    haircut_pct = float(precomputed_context["haircut_pct"])
    crunch_mask = np.asarray(precomputed_context["has_haircut_triggered"], dtype=bool)
    crunch_rate = float(np.mean(crunch_mask)) if haircut_enabled else 0.0

    p_hf = float(hf_inv["p_hf_breach"])
    p_hf_low = float(hf_inv["p_hf_breach_ci95_low"])
    p_hf_high = float(hf_inv["p_hf_breach_ci95_high"])
    hf_check_val = p_hf_high if config.use_ci_upper_bound else p_hf
    hf_limit = float(config.max_hf_breach_probability) if config.max_hf_breach_probability is not None else 1.0
    violations = [("P(HF Breach)", hf_check_val, hf_limit)] if hf_check_val > hf_limit else []

    min_metrics = {
        "LTV": float(ltv),
        "LT": float(lt),
        "LB": float(lb),
        "Borrow APR": float(config.borrow_apr),
        "Initial Debt USD": init_debt_usd,
        "Initial Debt FLEX": init_debt_flex,
        "Collateral Scale": float(min_scale),
        "P(HF Breach)": p_hf,
        "P(HF Breach) CI95 Low": p_hf_low,
        "P(HF Breach) CI95 High": p_hf_high,
        "P(Liquidation)": 0.0,
        "P(Liquidation) CI95 Low": 0.0,
        "P(Liquidation) CI95 High": 0.0,
        "P(Bad Debt)": 0.0,
        "P(Bad Debt) CI95 Low": 0.0,
        "P(Bad Debt) CI95 High": 0.0,
        "Expected Loss": 0.0,
        "P(Realized Shortfall)": 0.0,
        "Expected Realized Loss": 0.0,
        "Expected Closeout Shortfall": 0.0,
        "Expected Unhealthy Closeout Shortfall": 0.0,
        "Expected Healthy Closeout Shortfall": 0.0,
        "Closeout Share of Expected Loss": float("nan"),
        "Peak Liquidation Slippage": 0.0,
        "Expected Loss/InitialDebt": 0.0,
        "Expected Slippage Cost": 0.0,
        "Mean Minimum HF": float(hf_inv["mean_min_hf"]),
        "VaR99": 0.0,
        "CVaR99": 0.0,
        "CVaR99/InitialDebt": 0.0,
        "CVaR99/InitialDebt CI95 Low": 0.0,
        "CVaR99/InitialDebt CI95 High": 0.0,
        "Average Liquidation Events": 0.0,
        "Average Full Liquidation Events": 0.0,
        "Borrower HF Breach Rate": float(hf_inv["borrower_hf_breach_rate"]),
        "Borrower Liquidation Rate": 0.0,
        "Borrower Bad Debt Rate": 0.0,
        "Liquidity Crunch Rate": crunch_rate,
        "Mean Liquidation Gas Cost USD": 0.0,
        "Partial Batch Liquidation Steps": 0,
    }

    crunch_regimes = None
    if haircut_enabled:
        breach_mask = np.asarray(hf_inv["breach_mask"], dtype=bool)
        min_hfs = np.asarray(hf_inv["min_hf_per_scenario"], dtype=float)
        n_sims = int(hf_inv["n_sims"])

        def _pruned_group(mask: np.ndarray) -> dict:
            cnt = int(np.sum(mask))
            return {
                "count": cnt,
                "share": float(cnt / n_sims) if n_sims > 0 else 0.0,
                "p_hf_breach": float(np.mean(breach_mask[mask])) if cnt > 0 else 0.0,
                "p_liquidation": 0.0,
                "p_bad_debt": 0.0,
                "mean_peak_slippage": 0.0,
                "p99_peak_slippage": 0.0,
                "max_peak_slippage": 0.0,
                "mean_slippage_cost": 0.0,
                "mean_bad_debt": 0.0,
                "cvar99_bad_debt": 0.0,
                "cvar99_ratio": 0.0,
                "mean_min_hf": float(np.mean(min_hfs[mask])) if cnt > 0 else float("nan"),
                "share_of_total_bad_debt": 0.0,
            }

        crunch_regimes = {
            "n_sims": n_sims,
            "haircut_pct": haircut_pct,
            "initial_debt_usd": init_debt_usd,
            "normal": _pruned_group(~crunch_mask),
            "crunch": _pruned_group(crunch_mask),
            "all": _pruned_group(np.ones(n_sims, dtype=bool)),
        }

    return {
        "status": "INFEASIBLE",
        "optimal_scale": 0.0,
        "debt_ceiling_usd": 0.0,
        "debt_ceiling_flex": 0.0,
        "at_upper_bound": False,
        "iterations": 0,
        "binding_constraints": format_violations(violations, config.use_ci_upper_bound),
        "violated_metrics": tuple(v[0] for v in violations),
        "metrics": min_metrics,
        "min_scale_metrics": min_metrics,
        "crunch_regimes": crunch_regimes,
        "min_scale_crunch_regimes": crunch_regimes,
        "effective_liquidity_history": eff_liq_history,
    }


def find_max_debt_ceiling(
    price_paths: np.ndarray,
    ltv: float,
    config: ModelConfig,
    base_borrower_population: dict,
    oracle_anchor_price: float | None = None,
    flex_price_paths: np.ndarray | None = None,
    min_scale: float = 1.0,
    max_scale: float | None = None,
    max_iter: int = 12,
    rel_tol: float = 0.02,
    max_debt_to_liquidity_ratio: float = 1.0,
    precomputed_context: dict | None = None,
    hf_breach_prune_threshold: float | None = None,
) -> dict:
    """Solve for the endogenous liquidity-anchored maximum safe Debt Ceiling via log-space binary search."""
    config.validate()
    ltv_f = float(ltv)
    if not math.isfinite(ltv_f) or not (0.0 < ltv_f < 1.0):
        raise ValueError("ltv phải là số hữu hạn thuộc (0, 1).")
    min_scale_f = float(min_scale)
    rel_tol_f = float(rel_tol)
    ratio_f = float(max_debt_to_liquidity_ratio)
    if not math.isfinite(min_scale_f) or min_scale_f <= 0.0:
        raise ValueError("min_scale phải là số hữu hạn > 0.")
    if int(max_iter) < 1:
        raise ValueError("max_iter phải >= 1.")
    if not math.isfinite(rel_tol_f) or rel_tol_f <= 0.0:
        raise ValueError("rel_tol phải là số hữu hạn > 0.")
    if not math.isfinite(ratio_f) or ratio_f <= 0.0:
        raise ValueError("max_debt_to_liquidity_ratio phải là số hữu hạn > 0.")

    base_debt_usd = float(
        np.sum(
            np.asarray(base_borrower_population["collateral_eth"], dtype=float)
            * float(price_paths[0, 0])
            * float(ltv)
            * np.asarray(base_borrower_population["borrow_utilization"], dtype=float)
        )
    )
    if max_scale is None:
        upper_scale = max(
            min_scale_f * 2.0,
            500.0,
            (ratio_f * float(config.dex_liquidity_usd)) / max(base_debt_usd, 1.0),
        )
    else:
        upper_scale = float(max_scale)
        if not math.isfinite(upper_scale) or upper_scale < min_scale_f:
            raise ValueError("max_scale phải là số hữu hạn >= min_scale.")

    ctx = (
        precomputed_context
        if isinstance(precomputed_context, dict)
        else precompute_simulation_context(
            price_paths=price_paths,
            config=config,
            oracle_anchor_price=oracle_anchor_price,
            flex_price_paths=flex_price_paths,
        )
    )

    if hf_breach_prune_threshold is not None and config.max_hf_breach_probability is not None:
        hf_inv = evaluate_hf_breach_invariance(
            ltv=ltv_f,
            lt=float(config.liquidation_threshold),
            config=config,
            base_borrower_population=base_borrower_population,
            precomputed_context=ctx,
        )
        hf_val = hf_inv["p_hf_breach_ci95_high"] if config.use_ci_upper_bound else hf_inv["p_hf_breach"]
        effective_prune_limit = max(float(config.max_hf_breach_probability), float(hf_breach_prune_threshold))
        if hf_val > effective_prune_limit:
            return _build_hf_breach_pruned_result(
                ltv=ltv_f,
                lt=float(config.liquidation_threshold),
                lb=float(config.liquidation_bonus),
                config=config,
                base_borrower_population=base_borrower_population,
                min_scale=min_scale_f,
                precomputed_context=ctx,
                hf_inv=hf_inv,
            )

    def _eval_scale(scale: float) -> tuple[bool, dict, list[tuple[str, float, float]], dict, ModelConfig]:
        scaled_pop = scale_borrower_population(base_borrower_population, scale)
        scale_cfg = replace(config, borrower_collateral_scale=float(scale))
        agent_res = simulate_agent_based_portfolio(
            price_paths=price_paths,
            ltv=ltv,
            config=scale_cfg,
            borrower_population=scaled_pop,
            oracle_anchor_price=oracle_anchor_price,
            flex_price_paths=flex_price_paths,
            precomputed_context=ctx,
        )
        metrics = summarize_portfolio_simulation(agent_res, ltv, scale_cfg, compute_cvar_ci=False)
        violations = evaluate_feasibility(metrics, scale_cfg)
        return (not violations), metrics, violations, agent_res, scale_cfg

    # Step A: Minimum scale feasibility check
    min_ok, min_metrics, min_violations, min_agent_res, min_scale_cfg = _eval_scale(min_scale_f)
    eval_count = 1
    min_crunch_regimes = summarize_liquidity_crunch_regimes(min_agent_res)
    eff_liq_history = [float(x) for x in min_agent_res.get("Effective_Liquidity_History", ())]
    if not min_ok:
        min_metrics = summarize_portfolio_simulation(min_agent_res, ltv, min_scale_cfg, compute_cvar_ci=True)
        return {
            "status": "INFEASIBLE",
            "optimal_scale": 0.0,
            "debt_ceiling_usd": 0.0,
            "debt_ceiling_flex": 0.0,
            "at_upper_bound": False,
            "iterations": eval_count,
            "binding_constraints": format_violations(min_violations, config.use_ci_upper_bound),
            "violated_metrics": tuple(v[0] for v in min_violations),
            "metrics": min_metrics,
            "min_scale_metrics": min_metrics,
            "crunch_regimes": min_crunch_regimes,
            "min_scale_crunch_regimes": min_crunch_regimes,
            "effective_liquidity_history": eff_liq_history,
        }

    # Step B: Upper bound check
    if math.isclose(min_scale_f, upper_scale, rel_tol=1e-12, abs_tol=1e-12):
        min_metrics = summarize_portfolio_simulation(min_agent_res, ltv, min_scale_cfg, compute_cvar_ci=True)
        return {
            "status": "AT_UPPER_BOUND",
            "optimal_scale": float(upper_scale),
            "debt_ceiling_usd": float(min_metrics["Initial Debt USD"]),
            "debt_ceiling_flex": float(min_metrics["Initial Debt FLEX"]),
            "at_upper_bound": True,
            "iterations": eval_count,
            "binding_constraints": "",
            "violated_metrics": (),
            "metrics": min_metrics,
            "min_scale_metrics": min_metrics,
            "crunch_regimes": min_crunch_regimes,
            "min_scale_crunch_regimes": min_crunch_regimes,
            "effective_liquidity_history": eff_liq_history,
        }

    max_ok, max_metrics, max_violations, max_agent_res, max_scale_cfg = _eval_scale(upper_scale)
    eval_count += 1
    if max_ok:
        min_metrics = summarize_portfolio_simulation(min_agent_res, ltv, min_scale_cfg, compute_cvar_ci=True)
        max_metrics = summarize_portfolio_simulation(max_agent_res, ltv, max_scale_cfg, compute_cvar_ci=True)
        return {
            "status": "AT_UPPER_BOUND",
            "optimal_scale": float(upper_scale),
            "debt_ceiling_usd": float(max_metrics["Initial Debt USD"]),
            "debt_ceiling_flex": float(max_metrics["Initial Debt FLEX"]),
            "at_upper_bound": True,
            "iterations": eval_count,
            "binding_constraints": "",
            "violated_metrics": (),
            "metrics": max_metrics,
            "min_scale_metrics": min_metrics,
            "crunch_regimes": summarize_liquidity_crunch_regimes(max_agent_res),
            "min_scale_crunch_regimes": min_crunch_regimes,
            "effective_liquidity_history": eff_liq_history,
        }

    # Step C: Geometric (log-space) binary search
    lo = min_scale_f
    hi = upper_scale
    best_agent_res = min_agent_res
    best_scale_cfg = min_scale_cfg
    best_is_min = True
    last_infeasible_violations = max_violations

    for _ in range(int(max_iter)):
        if (hi - lo) / max(lo, 1e-12) <= rel_tol_f:
            break
        mid = math.sqrt(lo * hi)
        mid_ok, _, mid_violations, mid_agent_res, mid_scale_cfg = _eval_scale(mid)
        eval_count += 1
        if mid_ok:
            lo = mid
            best_agent_res = mid_agent_res
            best_scale_cfg = mid_scale_cfg
            best_is_min = False
        else:
            hi = mid
            last_infeasible_violations = mid_violations

    min_metrics = summarize_portfolio_simulation(min_agent_res, ltv, min_scale_cfg, compute_cvar_ci=True)
    best_metrics = (
        min_metrics
        if best_is_min
        else summarize_portfolio_simulation(best_agent_res, ltv, best_scale_cfg, compute_cvar_ci=True)
    )
    best_crunch_regimes = (
        min_crunch_regimes
        if best_is_min
        else summarize_liquidity_crunch_regimes(best_agent_res)
    )

    return {
        "status": "FEASIBLE",
        "optimal_scale": float(lo),
        "debt_ceiling_usd": float(best_metrics["Initial Debt USD"]),
        "debt_ceiling_flex": float(best_metrics["Initial Debt FLEX"]),
        "at_upper_bound": False,
        "iterations": eval_count,
        "binding_constraints": format_violations(last_infeasible_violations, config.use_ci_upper_bound),
        "violated_metrics": tuple(v[0] for v in last_infeasible_violations),
        "metrics": best_metrics,
        "min_scale_metrics": min_metrics,
        "crunch_regimes": best_crunch_regimes,
        "min_scale_crunch_regimes": min_crunch_regimes,
        "effective_liquidity_history": eff_liq_history,
    }


_DEBT_CEILING_CURVE_COLUMNS = [
    "LTV",
    "LT",
    "LB",
    "Status",
    "Feasible",
    "Optimal Scale",
    "Debt Ceiling (USD)",
    "Debt Ceiling (FLEX)",
    "At Upper Bound",
    "Peak Liquidation Slippage",
    "P(HF Breach)",
    "P(Liquidation)",
    "P(Bad Debt)",
    "Expected Loss",
    "Expected Closeout Shortfall",
    "CVaR99",
    "CVaR99/InitialDebt",
    "Binding Constraints",
]


def compute_ltv_debt_ceiling_curve(
    price_paths: np.ndarray,
    ltv_values,
    config: ModelConfig,
    base_borrower_population: dict,
    oracle_anchor_price: float | None = None,
    flex_price_paths: np.ndarray | None = None,
    min_scale: float = 1.0,
    max_scale: float | None = None,
    max_iter: int = 12,
    rel_tol: float = 0.02,
    enforce_structural_constraints: bool = True,
) -> pd.DataFrame:
    """Compute the endogenous LTV vs. Max Debt Ceiling (USD) trade-off curve under CRN."""
    config.validate()
    ltv_grid = sorted({round(float(x), 6) for x in ltv_values})
    if enforce_structural_constraints:
        ltv_grid = [
            ltv
            for ltv in ltv_grid
            if is_structurally_valid_bundle(
                ltv,
                config.liquidation_threshold,
                config.liquidation_bonus,
                min_lt_ltv_buffer=config.min_lt_ltv_buffer,
                max_lt_lb_product=config.max_lt_lb_product,
            )
        ]

    rows = []
    for ltv in ltv_grid:
        dc = find_max_debt_ceiling(
            price_paths=price_paths,
            ltv=ltv,
            config=config,
            base_borrower_population=base_borrower_population,
            oracle_anchor_price=oracle_anchor_price,
            flex_price_paths=flex_price_paths,
            min_scale=min_scale,
            max_scale=max_scale,
            max_iter=max_iter,
            rel_tol=rel_tol,
        )
        m = dc["metrics"]
        is_feasible = dc["status"] != "INFEASIBLE"
        rows.append(
            {
                "LTV": float(ltv),
                "LT": float(config.liquidation_threshold),
                "LB": float(config.liquidation_bonus),
                "Status": dc["status"],
                "Feasible": is_feasible,
                "Optimal Scale": float(dc["optimal_scale"]),
                "Debt Ceiling (USD)": float(dc["debt_ceiling_usd"]),
                "Debt Ceiling (FLEX)": float(dc["debt_ceiling_flex"]),
                "At Upper Bound": bool(dc["at_upper_bound"]),
                "Peak Liquidation Slippage": float(m["Peak Liquidation Slippage"]),
                "P(HF Breach)": float(m["P(HF Breach)"]),
                "P(Liquidation)": float(m["P(Liquidation)"]),
                "P(Bad Debt)": float(m["P(Bad Debt)"]),
                "Expected Loss": float(m["Expected Loss"]),
                "Expected Closeout Shortfall": float(m["Expected Closeout Shortfall"]),
                "CVaR99": float(m["CVaR99"]),
                "CVaR99/InitialDebt": float(m["CVaR99/InitialDebt"]),
                "Binding Constraints": dc["binding_constraints"],
            }
        )

    if not rows:
        return pd.DataFrame(columns=_DEBT_CEILING_CURVE_COLUMNS)
    return pd.DataFrame(rows, columns=_DEBT_CEILING_CURVE_COLUMNS).sort_values("LTV").reset_index(drop=True)


_HIER_WORKER_STATE: dict = {}


def _init_hierarchical_worker(
    price_paths: np.ndarray,
    config: ModelConfig,
    base_borrower_population: dict,
    oracle_anchor_price: float | None,
    flex_price_paths: np.ndarray | None,
    min_scale: float,
    max_scale: float | None,
    max_iter: int,
    rel_tol: float,
    precomputed_context: dict,
) -> None:
    """Initialize per-process read-only state for Windows-safe ProcessPoolExecutor."""
    global _HIER_WORKER_STATE
    _HIER_WORKER_STATE = {
        "price_paths": price_paths,
        "config": config,
        "base_borrower_population": base_borrower_population,
        "oracle_anchor_price": oracle_anchor_price,
        "flex_price_paths": flex_price_paths,
        "min_scale": float(min_scale),
        "max_scale": max_scale,
        "max_iter": int(max_iter),
        "rel_tol": float(rel_tol),
        "precomputed_context": precomputed_context,
    }


def _eval_hierarchical_bundle(bundle: tuple[float, float, float]) -> tuple[tuple[float, float, float], dict]:
    """Evaluate one (LTV, LT, LB) bundle inside worker process without touching UI."""
    ltv, lt, lb = bundle
    st = _HIER_WORKER_STATE
    bundle_cfg = replace(st["config"], liquidation_threshold=lt, liquidation_bonus=lb)
    dc_res = find_max_debt_ceiling(
        price_paths=st["price_paths"],
        ltv=ltv,
        config=bundle_cfg,
        base_borrower_population=st["base_borrower_population"],
        oracle_anchor_price=st["oracle_anchor_price"],
        flex_price_paths=st["flex_price_paths"],
        min_scale=st["min_scale"],
        max_scale=st["max_scale"],
        max_iter=st["max_iter"],
        rel_tol=st["rel_tol"],
        precomputed_context=st["precomputed_context"],
        hf_breach_prune_threshold=None,
    )
    return (float(ltv), float(lt), float(lb)), dc_res


def optimize_hierarchical_ltv_debt_ceiling(
    price_paths: np.ndarray,
    config: ModelConfig,
    base_borrower_population: dict,
    ltv_values: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.78, 0.80, 0.82),
    lt_values: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90),
    lb_values: tuple[float, ...] = (0.04, 0.05, 0.06, 0.08, 0.10),
    oracle_anchor_price: float | None = None,
    flex_price_paths: np.ndarray | None = None,
    min_scale: float = 1.0,
    max_scale: float | None = None,
    max_iter: int = 10,
    rel_tol: float = 0.02,
    progress_callback=None,
    n_jobs: int | None = None,
    prune_hf_breach_threshold: float | None = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Two-step hierarchical optimization for (LTV, Max Debt Ceiling*) with endogenous (LT*, LB*).

    Step 1 (Micro-optimization per LTV):
        For each LTV, evaluate every structurally valid (LT, LB) pair satisfying
        LT - LTV >= min_lt_ltv_buffer and LT * (1 + LB) <= max_lt_lb_product under
        Common Random Numbers (CRN) and Aave V3 HF-only Dynamic Close Factor.
        Solve Max Debt Ceiling (USD) via log-space binary search under all 4 risk
        limits, then pick (LT*, LB*) maximizing Debt Ceiling (USD) (tie-breaking on
        lowest CVaR99/InitialDebt, lowest P(Bad Debt), lowest Peak Liquidation
        Slippage, lowest LB, and lowest LT).

    Step 2 (Macro frontier):
        Assemble the 1-row-per-LTV frontier DataFrame `(LTV, LT*, LB*, Max Debt Ceiling*)`
        sorted by LTV ascending, together with the full micro candidate table and
        deterministic operating-point summary (`highest_ltv`, `max_capacity`).
    """
    config.validate()

    valid_bundles, total_raw = generate_valid_parameter_bundles(
        ltv_values=ltv_values,
        lt_values=lt_values,
        lb_values=lb_values,
        min_lt_ltv_buffer=config.min_lt_ltv_buffer,
        max_lt_lb_product=config.max_lt_lb_product,
    )
    if not valid_bundles:
        empty_cols = [
            "LTV",
            "LT*",
            "LB*",
            "Debt Ceiling (USD)",
            "Debt Ceiling (FLEX)",
            "Optimal Scale",
            "Debt Ceiling Status",
            "At Upper Bound",
            "Peak Liquidation Slippage",
            "P(HF Breach)",
            "P(Liquidation)",
            "P(Bad Debt)",
            "Expected Loss",
            "Expected Closeout Shortfall",
            "Expected Unhealthy Closeout Shortfall",
            "Expected Healthy Closeout Shortfall",
            "CVaR99",
            "CVaR99/InitialDebt",
            "CVaR99/InitialDebt CI95 Low",
            "CVaR99/InitialDebt CI95 High",
            "Feasible",
            "Binding Constraints",
            "Violated Metrics",
            "Feasible Pairs at LTV",
            "Tested Pairs at LTV",
        ]
        empty_df = pd.DataFrame(columns=empty_cols)
        return empty_df, empty_df.copy(), {
            "status": "NO_VALID_BUNDLES",
            "highest_ltv": None,
            "max_capacity": None,
            "feasible_ltv_count": 0,
            "evaluated_ltv_count": 0,
            "feasible_bundle_count": 0,
            "valid_bundle_count": 0,
            "total_raw_bundles": total_raw,
            "filtered_out_bundles": total_raw,
            "min_scale_metrics_by_ltv": {},
            "optimal_scale_metrics_by_ltv": {},
            "min_scale_candidates_df": pd.DataFrame(),
            "liquidity_crunch_rate": 0.0,
            "effective_liquidity_history": [],
            "optimal_crunch_by_ltv": {},
            "min_scale_crunch_by_ltv": {},
        }

    candidate_rows = []
    min_metrics_by_bundle = {}
    optimal_metrics_by_bundle = {}
    min_crunch_by_bundle = {}
    optimal_crunch_by_bundle = {}
    effective_liquidity_history: list[float] = []
    total_valid = len(valid_bundles)

    ctx = precompute_simulation_context(
        price_paths=price_paths,
        config=config,
        oracle_anchor_price=oracle_anchor_price,
        flex_price_paths=flex_price_paths,
    )

    # Upgrade 1: Exact P(HF Breach) invariance pre-screening per unique (LTV, LT)
    hf_cache: dict[tuple[float, float], tuple[bool, dict]] = {}
    if prune_hf_breach_threshold is not None and config.max_hf_breach_probability is not None:
        effective_prune_limit = max(float(config.max_hf_breach_probability), float(prune_hf_breach_threshold))
        for ltv, lt, _ in valid_bundles:
            pair = (float(ltv), float(lt))
            if pair not in hf_cache:
                hf_inv = evaluate_hf_breach_invariance(
                    ltv=float(ltv),
                    lt=float(lt),
                    config=config,
                    base_borrower_population=base_borrower_population,
                    precomputed_context=ctx,
                )
                hf_val = hf_inv["p_hf_breach_ci95_high"] if config.use_ci_upper_bound else hf_inv["p_hf_breach"]
                hf_cache[pair] = (hf_val > effective_prune_limit, hf_inv)

    bundle_results: dict[tuple[float, float, float], dict] = {}
    bundles_to_sim: list[tuple[float, float, float]] = []
    completed_count = 0

    for ltv, lt, lb in valid_bundles:
        pair = (float(ltv), float(lt))
        if pair in hf_cache and hf_cache[pair][0]:
            bundle_key_loop = (float(ltv), float(lt), float(lb))
            bundle_cfg = replace(config, liquidation_threshold=lt, liquidation_bonus=lb)
            bundle_results[bundle_key_loop] = _build_hf_breach_pruned_result(
                ltv=float(ltv),
                lt=float(lt),
                lb=float(lb),
                config=bundle_cfg,
                base_borrower_population=base_borrower_population,
                min_scale=float(min_scale),
                precomputed_context=ctx,
                hf_inv=hf_cache[pair][1],
            )
            completed_count += 1
            if progress_callback is not None:
                progress_callback(completed_count, total_valid, f"LTV {ltv:.0%} · LT {lt:.0%} · LB {lb:.0%} (lọc nhanh)")
        else:
            bundles_to_sim.append((float(ltv), float(lt), float(lb)))

    # Upgrade 2: Multi-core ProcessPoolExecutor for remaining (LTV, LT, LB) bundles
    if bundles_to_sim:
        if n_jobs is not None:
            workers = max(1, int(n_jobs))
        elif len(bundles_to_sim) >= 4 and int(price_paths.shape[1]) >= 1000:
            workers = min(max(1, (os.cpu_count() or 2) - 1), 8, len(bundles_to_sim))
        else:
            workers = 1

        main_mod = sys.modules.get("__main__")
        main_file = getattr(main_mod, "__file__", None)
        can_spawn = bool(main_file) and os.path.isfile(str(main_file))
        use_parallel = workers > 1 and len(bundles_to_sim) >= 2 and can_spawn
        if use_parallel:
            try:
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_init_hierarchical_worker,
                    initargs=(
                        price_paths,
                        config,
                        base_borrower_population,
                        oracle_anchor_price,
                        flex_price_paths,
                        min_scale,
                        max_scale,
                        max_iter,
                        rel_tol,
                        ctx,
                    ),
                ) as executor:
                    futures = {executor.submit(_eval_hierarchical_bundle, b): b for b in bundles_to_sim}
                    for fut in as_completed(futures):
                        b_key, dc_res = fut.result()
                        bundle_results[b_key] = dc_res
                        completed_count += 1
                        if progress_callback is not None:
                            progress_callback(
                                completed_count,
                                total_valid,
                                f"LTV {b_key[0]:.0%} · LT {b_key[1]:.0%} · LB {b_key[2]:.0%}",
                            )
            except (PermissionError, OSError, RuntimeError):
                use_parallel = False

        if not use_parallel:
            for ltv, lt, lb in bundles_to_sim:
                b_key = (float(ltv), float(lt), float(lb))
                if b_key in bundle_results:
                    continue
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(completed_count, total_valid, f"LTV {ltv:.0%} · LT {lt:.0%} · LB {lb:.0%}")
                bundle_cfg = replace(config, liquidation_threshold=lt, liquidation_bonus=lb)
                bundle_results[b_key] = find_max_debt_ceiling(
                    price_paths=price_paths,
                    ltv=ltv,
                    config=bundle_cfg,
                    base_borrower_population=base_borrower_population,
                    oracle_anchor_price=oracle_anchor_price,
                    flex_price_paths=flex_price_paths,
                    min_scale=min_scale,
                    max_scale=max_scale,
                    max_iter=max_iter,
                    rel_tol=rel_tol,
                    precomputed_context=ctx,
                    hf_breach_prune_threshold=None,
                )

    for ltv, lt, lb in valid_bundles:
        bundle_key_loop = (float(ltv), float(lt), float(lb))
        dc_res = bundle_results[bundle_key_loop]
        min_metrics_by_bundle[bundle_key_loop] = dc_res["min_scale_metrics"]
        optimal_metrics_by_bundle[bundle_key_loop] = dc_res["metrics"]
        min_crunch_by_bundle[bundle_key_loop] = dc_res.get("min_scale_crunch_regimes")
        optimal_crunch_by_bundle[bundle_key_loop] = dc_res.get("crunch_regimes")
        if not effective_liquidity_history:
            effective_liquidity_history = list(dc_res.get("effective_liquidity_history", ()))
        m = dc_res["metrics"]
        is_feasible = dc_res["status"] != "INFEASIBLE"
        candidate_rows.append(
            {
                "LTV": float(ltv),
                "LT": float(lt),
                "LB": float(lb),
                "Debt Ceiling (USD)": float(dc_res["debt_ceiling_usd"]),
                "Debt Ceiling (FLEX)": float(dc_res["debt_ceiling_flex"]),
                "Optimal Scale": float(dc_res["optimal_scale"]),
                "Debt Ceiling Status": str(dc_res["status"]),
                "At Upper Bound": bool(dc_res["at_upper_bound"]),
                "Binary Search Iterations": int(dc_res["iterations"]),
                "Peak Liquidation Slippage": float(m["Peak Liquidation Slippage"]),
                "P(HF Breach)": float(m["P(HF Breach)"]),
                "P(Liquidation)": float(m["P(Liquidation)"]),
                "P(Bad Debt)": float(m["P(Bad Debt)"]),
                "Expected Loss": float(m["Expected Loss"]),
                "Expected Closeout Shortfall": float(m["Expected Closeout Shortfall"]),
                "Expected Unhealthy Closeout Shortfall": float(m.get("Expected Unhealthy Closeout Shortfall", 0.0)),
                "Expected Healthy Closeout Shortfall": float(m.get("Expected Healthy Closeout Shortfall", 0.0)),
                "Expected Realized Loss": float(m["Expected Realized Loss"]),
                "CVaR99": float(m["CVaR99"]),
                "CVaR99/InitialDebt": float(m["CVaR99/InitialDebt"]),
                "CVaR99/InitialDebt CI95 Low": float(m.get("CVaR99/InitialDebt CI95 Low", m["CVaR99/InitialDebt"])),
                "CVaR99/InitialDebt CI95 High": float(m.get("CVaR99/InitialDebt CI95 High", m["CVaR99/InitialDebt"])),
                "Average Liquidation Events": float(m["Average Liquidation Events"]),
                "Average Full Liquidation Events": float(m.get("Average Full Liquidation Events", 0.0)),
                "Feasible": bool(is_feasible),
                "Binding Constraints": str(dc_res["binding_constraints"]),
                "Violated Metrics": tuple(dc_res.get("violated_metrics", ())),
            }
        )

    candidates_df = pd.DataFrame(candidate_rows).sort_values(["LTV", "LT", "LB"]).reset_index(drop=True)

    frontier_rows = []
    min_scale_metrics_by_ltv = {}
    optimal_scale_metrics_by_ltv = {}
    min_scale_crunch_by_ltv = {}
    optimal_crunch_by_ltv = {}
    for _, grp in candidates_df.groupby("LTV", sort=True):
        feas_grp = grp[grp["Feasible"]]
        if not feas_grp.empty:
            best_row = (
                feas_grp.sort_values(
                    by=[
                        "Debt Ceiling (USD)",
                        "CVaR99/InitialDebt",
                        "P(Bad Debt)",
                        "Peak Liquidation Slippage",
                        "LB",
                        "LT",
                    ],
                    ascending=[False, True, True, True, True, True],
                )
                .iloc[0]
                .to_dict()
            )
            best_row["Feasible Pairs at LTV"] = int(len(feas_grp))
            best_row["Tested Pairs at LTV"] = int(len(grp))
        else:
            best_row = (
                grp.sort_values(
                    by=["CVaR99/InitialDebt", "P(Bad Debt)", "P(Liquidation)", "LB", "LT"],
                    ascending=[True, True, True, True, True],
                )
                .iloc[0]
                .to_dict()
            )
            best_row["Feasible Pairs at LTV"] = 0
            best_row["Tested Pairs at LTV"] = int(len(grp))

        best_row["LT*"] = float(best_row["LT"])
        best_row["LB*"] = float(best_row["LB"])
        ltv_float = float(best_row["LTV"])
        bundle_key = (ltv_float, float(best_row["LT*"]), float(best_row["LB*"]))
        min_scale_metrics_by_ltv[ltv_float] = min_metrics_by_bundle[bundle_key]
        optimal_scale_metrics_by_ltv[ltv_float] = optimal_metrics_by_bundle[bundle_key]
        min_scale_crunch_by_ltv[ltv_float] = min_crunch_by_bundle[bundle_key]
        optimal_crunch_by_ltv[ltv_float] = optimal_crunch_by_bundle[bundle_key]
        frontier_rows.append(best_row)

    frontier_df = pd.DataFrame(frontier_rows).sort_values("LTV").reset_index(drop=True)
    feasible_frontier = frontier_df[frontier_df["Feasible"]]
    min_scale_candidates_df = (
        pd.DataFrame(list(min_metrics_by_bundle.values()))
        .sort_values(["LTV", "LT", "LB"])
        .reset_index(drop=True)
    )
    crunch_rate = float(next(iter(min_metrics_by_bundle.values())).get("Liquidity Crunch Rate", 0.0))

    if feasible_frontier.empty:
        summary = {
            "status": "NO_FEASIBLE_LTV",
            "highest_ltv": None,
            "max_capacity": None,
            "feasible_ltv_count": 0,
            "evaluated_ltv_count": int(len(frontier_df)),
            "feasible_bundle_count": int(candidates_df["Feasible"].sum()),
            "valid_bundle_count": total_valid,
            "total_raw_bundles": total_raw,
            "filtered_out_bundles": max(0, total_raw - total_valid),
            "min_scale_metrics_by_ltv": min_scale_metrics_by_ltv,
            "optimal_scale_metrics_by_ltv": optimal_scale_metrics_by_ltv,
            "min_scale_candidates_df": min_scale_candidates_df,
            "liquidity_crunch_rate": crunch_rate,
            "effective_liquidity_history": effective_liquidity_history,
            "optimal_crunch_by_ltv": optimal_crunch_by_ltv,
            "min_scale_crunch_by_ltv": min_scale_crunch_by_ltv,
        }
    else:
        highest_ltv = (
            feasible_frontier.sort_values(
                by=["LTV", "Debt Ceiling (USD)"],
                ascending=[False, False],
            )
            .iloc[0]
            .to_dict()
        )
        max_capacity = (
            feasible_frontier.sort_values(
                by=["Debt Ceiling (USD)", "LTV", "CVaR99/InitialDebt"],
                ascending=[False, False, True],
            )
            .iloc[0]
            .to_dict()
        )
        summary = {
            "status": "OPTIMAL_FOUND",
            "highest_ltv": highest_ltv,
            "max_capacity": max_capacity,
            "feasible_ltv_count": int(len(feasible_frontier)),
            "evaluated_ltv_count": int(len(frontier_df)),
            "feasible_bundle_count": int(candidates_df["Feasible"].sum()),
            "valid_bundle_count": total_valid,
            "total_raw_bundles": total_raw,
            "filtered_out_bundles": max(0, total_raw - total_valid),
            "min_scale_metrics_by_ltv": min_scale_metrics_by_ltv,
            "optimal_scale_metrics_by_ltv": optimal_scale_metrics_by_ltv,
            "min_scale_candidates_df": min_scale_candidates_df,
            "liquidity_crunch_rate": crunch_rate,
            "effective_liquidity_history": effective_liquidity_history,
            "optimal_crunch_by_ltv": optimal_crunch_by_ltv,
            "min_scale_crunch_by_ltv": min_scale_crunch_by_ltv,
        }

    return frontier_df, candidates_df, summary


def compare_close_factor_regimes(
    price_paths: np.ndarray,
    ltv: float,
    lt: float,
    lb: float,
    config: ModelConfig,
    base_borrower_population: dict,
    oracle_anchor_price: float | None = None,
    flex_price_paths: np.ndarray | None = None,
    comparison_scale: float | None = None,
    min_scale: float = 1.0,
    max_scale: float | None = None,
    max_iter: int = 10,
    rel_tol: float = 0.02,
) -> dict:
    """Compare Fixed vs. Dynamic Close Factor (Aave V3) both apples-to-apples and on Debt Ceiling."""
    fixed_cfg = replace(
        config,
        liquidation_threshold=float(lt),
        liquidation_bonus=float(lb),
        enable_dynamic_close_factor=False,
    )
    dynamic_cfg = replace(
        config,
        liquidation_threshold=float(lt),
        liquidation_bonus=float(lb),
        enable_dynamic_close_factor=True,
    )
    fixed_cfg.validate()
    dynamic_cfg.validate()

    fixed_dc = find_max_debt_ceiling(
        price_paths=price_paths,
        ltv=ltv,
        config=fixed_cfg,
        base_borrower_population=base_borrower_population,
        oracle_anchor_price=oracle_anchor_price,
        flex_price_paths=flex_price_paths,
        min_scale=min_scale,
        max_scale=max_scale,
        max_iter=max_iter,
        rel_tol=rel_tol,
    )
    dynamic_dc = find_max_debt_ceiling(
        price_paths=price_paths,
        ltv=ltv,
        config=dynamic_cfg,
        base_borrower_population=base_borrower_population,
        oracle_anchor_price=oracle_anchor_price,
        flex_price_paths=flex_price_paths,
        min_scale=min_scale,
        max_scale=max_scale,
        max_iter=max_iter,
        rel_tol=rel_tol,
    )

    if comparison_scale is not None:
        eval_scale = float(comparison_scale)
        if not math.isfinite(eval_scale) or eval_scale <= 0.0:
            raise ValueError("comparison_scale phải là số hữu hạn > 0.")
    elif fixed_dc["optimal_scale"] > 0.0:
        eval_scale = float(fixed_dc["optimal_scale"])
    elif dynamic_dc["optimal_scale"] > 0.0:
        eval_scale = float(dynamic_dc["optimal_scale"])
    else:
        eval_scale = max(float(min_scale), float(config.borrower_collateral_scale))

    common_pop = scale_borrower_population(base_borrower_population, eval_scale)
    fixed_eval_cfg = replace(fixed_cfg, borrower_collateral_scale=eval_scale)
    dynamic_eval_cfg = replace(dynamic_cfg, borrower_collateral_scale=eval_scale)

    fixed_res = simulate_agent_based_portfolio(
        price_paths=price_paths,
        ltv=ltv,
        config=fixed_eval_cfg,
        borrower_population=common_pop,
        oracle_anchor_price=oracle_anchor_price,
        flex_price_paths=flex_price_paths,
    )
    dynamic_res = simulate_agent_based_portfolio(
        price_paths=price_paths,
        ltv=ltv,
        config=dynamic_eval_cfg,
        borrower_population=common_pop,
        oracle_anchor_price=oracle_anchor_price,
        flex_price_paths=flex_price_paths,
    )

    fixed_common = summarize_portfolio_simulation(fixed_res, ltv, fixed_eval_cfg)
    dynamic_common = summarize_portfolio_simulation(dynamic_res, ltv, dynamic_eval_cfg)

    comparison_rows = [
        {
            "Chỉ tiêu": "Initial Debt USD (Cùng quy mô)",
            "Fixed Close Factor": float(fixed_common["Initial Debt USD"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["Initial Debt USD"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["Initial Debt USD"] - fixed_common["Initial Debt USD"]
            ),
        },
        {
            "Chỉ tiêu": "Expected Closeout Shortfall ($)",
            "Fixed Close Factor": float(fixed_common["Expected Closeout Shortfall"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["Expected Closeout Shortfall"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["Expected Closeout Shortfall"] - fixed_common["Expected Closeout Shortfall"]
            ),
        },
        {
            "Chỉ tiêu": "Expected Realized Loss ($)",
            "Fixed Close Factor": float(fixed_common["Expected Realized Loss"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["Expected Realized Loss"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["Expected Realized Loss"] - fixed_common["Expected Realized Loss"]
            ),
        },
        {
            "Chỉ tiêu": "Expected Loss / Total Bad Debt ($)",
            "Fixed Close Factor": float(fixed_common["Expected Loss"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["Expected Loss"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["Expected Loss"] - fixed_common["Expected Loss"]
            ),
        },
        {
            "Chỉ tiêu": "CVaR99 ($)",
            "Fixed Close Factor": float(fixed_common["CVaR99"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["CVaR99"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["CVaR99"] - fixed_common["CVaR99"]
            ),
        },
        {
            "Chỉ tiêu": "P(Bad Debt)",
            "Fixed Close Factor": float(fixed_common["P(Bad Debt)"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["P(Bad Debt)"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["P(Bad Debt)"] - fixed_common["P(Bad Debt)"]
            ),
        },
        {
            "Chỉ tiêu": "Average Liquidation Events",
            "Fixed Close Factor": float(fixed_common["Average Liquidation Events"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["Average Liquidation Events"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["Average Liquidation Events"] - fixed_common["Average Liquidation Events"]
            ),
        },
        {
            "Chỉ tiêu": "Average Full Liquidation Events (100% CF)",
            "Fixed Close Factor": float(fixed_common["Average Full Liquidation Events"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_common["Average Full Liquidation Events"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_common["Average Full Liquidation Events"] - fixed_common["Average Full Liquidation Events"]
            ),
        },
        {
            "Chỉ tiêu": "Max Safe Debt Ceiling ($)",
            "Fixed Close Factor": float(fixed_dc["debt_ceiling_usd"]),
            "Dynamic Close Factor (Aave V3)": float(dynamic_dc["debt_ceiling_usd"]),
            "Chênh lệch (Dynamic - Fixed)": float(
                dynamic_dc["debt_ceiling_usd"] - fixed_dc["debt_ceiling_usd"]
            ),
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)

    return {
        "eval_scale": eval_scale,
        "fixed_common": fixed_common,
        "dynamic_common": dynamic_common,
        "fixed_debt_ceiling": fixed_dc,
        "dynamic_debt_ceiling": dynamic_dc,
        "comparison_df": comparison_df,
    }


def build_unified_ltv_results_table(
    frontier_df: pd.DataFrame,
    metrics_by_ltv: dict,
    config: ModelConfig,
) -> pd.DataFrame:
    """Build a unified per-LTV risk table from hierarchical optimizer scale metrics."""
    if frontier_df.empty:
        return pd.DataFrame()

    rows = []
    for _, row in frontier_df.sort_values("LTV").iterrows():
        ltv_key = float(row["LTV"])
        m = metrics_by_ltv[ltv_key]
        rec = {
            "LTV": ltv_key,
            "LT*": float(row["LT*"]),
            "LB*": float(row["LB*"]),
            "Max Debt Ceiling* ($)": float(row["Debt Ceiling (USD)"]),
            "Optimal Scale": float(row["Optimal Scale"]),
            "Initial Debt USD": float(m.get("Initial Debt USD", 0.0)),
            "Collateral Scale": float(m.get("Collateral Scale", config.borrower_collateral_scale)),
        }
        for col in _V2_LEGACY_COLUMNS:
            if col != "LTV":
                rec[col] = m[col]
        rec["CVaR99/InitialDebt CI95 Low"] = float(
            m.get("CVaR99/InitialDebt CI95 Low", m["CVaR99/InitialDebt"])
        )
        rec["CVaR99/InitialDebt CI95 High"] = float(
            m.get("CVaR99/InitialDebt CI95 High", m["CVaR99/InitialDebt"])
        )
        rec["Expected Unhealthy Closeout Shortfall"] = float(
            m.get("Expected Unhealthy Closeout Shortfall", 0.0)
        )
        rec["Expected Healthy Closeout Shortfall"] = float(
            m.get("Expected Healthy Closeout Shortfall", 0.0)
        )
        rows.append(rec)

    return apply_feasibility(pd.DataFrame(rows).sort_values("LTV").reset_index(drop=True), config)


def get_offline_demo_snapshot() -> dict:
    """Return a deterministic Mainnet-calibrated offline demo market & on-chain snapshot."""
    spot_price = 2_650.0
    oracle_price = 2_648.50
    demo_sqrt_price_x96 = int(round(math.sqrt((10 ** 12) / spot_price) * (1 << 96)))
    eth_sizes = (10.0, 50.0, 200.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0, 50000.0)
    notionals = tuple(float(sz * spot_price) for sz in eth_sizes)
    demo_slippage = (0.0031, 0.0036, 0.0052, 0.0088, 0.0165, 0.0420, 0.0950, 0.2100, 0.3950, 0.5000)
    demo_ticks = (1, 2, 4, 8, 14, 29, 58, 118, 240, None)
    return {
        "is_offline_demo": True,
        "market": {
            "binance_eth_price": spot_price,
            "binance_chainlink_basis_gap": abs(spot_price - oracle_price) / oracle_price,
        },
        "chainlink": {
            "oracle_price": oracle_price,
            "round_id": 110680464442257321500,
            "updated_at": 1732500000,
            "oracle_age_seconds": 420,
            "oracle_age_hours": 420.0 / 3600.0,
            "oracle_update_interval_seconds": 1800.0,
            "oracle_update_interval_hours": 0.50,
            "oracle_p90_update_interval_seconds": 3600.0,
            "oracle_p90_update_interval_hours": 1.00,
            "sampled_rounds": 40,
            "delay_is_historical_proxy": True,
        },
        "uniswap": {
            "pool_address": "0x8ad599c3A0ff1De082011EFDDc58f1908eb6e6D8",
            "token0": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
            "token1": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
            "sqrt_price_x96": demo_sqrt_price_x96,
            "tick": 197420,
            "pool_spot_usd": float(spot_price),
            "active_liquidity": 18500000000000000000,
            "usdc_balance": 48_500_000.0,
            "weth_balance": 19_200.0,
            "liquidity_usd": 48_500_000.0 + 19_200.0 * oracle_price,
            "liquidity_measure": "offline demo snapshot (Mainnet-calibrated ETH/USDC 0.30% pool)",
        },
        "uniswap_quoter": {
            "eth_sizes": eth_sizes,
            "notional_usd": notionals,
            "slippage": demo_slippage,
            "ticks_crossed": demo_ticks,
            "fee": 3000,
            "spot_price_usd": spot_price,
            "source": "offline_demo_quoter_v2",
            "error": None,
        },
        "merton": {
            "mu": 0.145,
            "mu_diffusion_log": 0.145,
            "sigma": 0.58,
            "lam": 4.2,
            "mu_j": -0.115,
            "sigma_j": 0.045,
            "jump_count": 13,
            "observations": 1094,
            "jump_threshold_sigma": 3.0,
            "jump_threshold_daily": 0.108,
            "calibration_method": "offline demo snapshot (Mainnet-calibrated 3-year Merton + GARCH(1,1))",
            "garch": {
                "omega": 4.6e-5,
                "alpha": 0.075,
                "beta": 0.880,
                "long_run_annual_vol": math.sqrt((4.6e-5 / (1.0 - 0.955)) * 365.0),
                "current_annual_vol": math.sqrt(0.00105 * 365.0),
                "current_daily_var": 0.00105,
                "persistence": 0.955,
            },
        },
    }


def fetch_market_and_onchain_snapshot() -> dict:
    """Fetch live Binance, Chainlink, Uniswap V3, and calibrated Merton inputs without running MC."""
    current_price = fetch_realtime_price("ETHUSDT")
    oracle_data = fetch_chainlink_oracle_data()
    price_basis_gap = abs(current_price - oracle_data["oracle_price"]) / oracle_data["oracle_price"]
    dex_data = fetch_uniswap_liquidity(oracle_data["oracle_price"])
    quoter_spot_usd = float(dex_data.get("pool_spot_usd") or oracle_data["oracle_price"])
    try:
        quoter_curve = build_uniswap_v3_slippage_curve(
            quoter_spot_usd,
            fallback_liquidity_usd=dex_data["liquidity_usd"],
        )
    except Exception as exc:
        quoter_curve = build_uniswap_v3_slippage_curve(
            quoter_spot_usd,
            fallback_liquidity_usd=dex_data["liquidity_usd"],
            w3=False,
        )
        quoter_curve["error"] = str(exc)
    historical_df = fetch_historical_data("ETHUSDT", days=1095)
    merton_params = calibrate_merton_parameters(historical_df, jump_threshold_sigma=3.0)
    return {
        "is_offline_demo": False,
        "market": {
            "binance_eth_price": float(current_price),
            "binance_chainlink_basis_gap": float(price_basis_gap),
        },
        "chainlink": oracle_data,
        "uniswap": dex_data,
        "uniswap_quoter": quoter_curve,
        "merton": merton_params,
    }


def run_v2_onchain_analysis_with_inputs(config: ModelConfig | None = None):
    config = config or ModelConfig()
    config.validate()
    print("=== BƯỚC 1: DỮ LIỆU THỊ TRƯỜNG VÀ ON-CHAIN ===")

    current_price = fetch_realtime_price("ETHUSDT")
    print(f"Binance ETH/USDT: ${current_price:,.2f}")

    oracle_data = fetch_chainlink_oracle_data()
    # Use a conservative historical update-interval proxy. Latest oracle age is
    # kept separately as an observed freshness metric, not confused with lag.
    config.oracle_delay_hours = oracle_data["oracle_p90_update_interval_hours"]
    price_basis_gap = abs(current_price - oracle_data["oracle_price"]) / oracle_data["oracle_price"]
    print(f"Chainlink ETH/USD: ${oracle_data['oracle_price']:,.2f}")
    print(f"Oracle age now: {oracle_data['oracle_age_hours']:.4f} giờ")
    print(f"P90 update-interval proxy: {config.oracle_delay_hours:.4f} giờ")
    if price_basis_gap > 0.01:
        print(f"CẢNH BÁO: Binance/Chainlink price basis gap = {price_basis_gap:.2%}.")

    dex_data = fetch_uniswap_liquidity(oracle_data["oracle_price"])
    config.dex_liquidity_usd = float(dex_data["liquidity_usd"])
    print(f"Uniswap V3 pool-balance TVL proxy: ${config.dex_liquidity_usd:,.2f}")
    print("Lưu ý: TVL proxy không phải độ sâu thanh khoản có thể khớp lệnh tại mọi mức giá.")

    print("\n=== BƯỚC 2: HIỆU CHỈNH MERTON TỪ LỊCH SỬ BINANCE ===")
    historical_df = fetch_historical_data("ETHUSDT", days=1095)
    merton_params = calibrate_merton_parameters(historical_df, jump_threshold_sigma=3.0)
    print(f"mu diffusion log (annual): {merton_params['mu']:.2%}")
    print(f"sigma diffusion (annual): {merton_params['sigma']:.2%}")
    print(f"downside jump intensity: {merton_params['lam']:.3f}/năm")
    print(f"negative jump count: {merton_params['jump_count']}")
    print(f"negative jump mean: {merton_params['mu_j']:.2%}")
    print(f"negative jump std: {merton_params['sigma_j']:.2%}")
    if merton_params["jump_count"] < 5:
        print("CẢNH BÁO: Số downside jumps ít; tham số jump có độ bất định cao.")

    print(f"\n=== BƯỚC 3: MONTE CARLO - {config.n_sims:,} PATHS ===")
    price_paths = simulate_merton_jump_diffusion(current_price, merton_params, config)
    borrower_population = generate_borrower_population(config)
    print(f"Borrower agents: {config.n_borrower_agents}")
    print(f"Average collateral size: {np.mean(borrower_population['collateral_eth']):.3f} ETH")
    print(
        "Borrow utilization range: "
        f"{borrower_population['borrow_utilization'].min():.1%}–"
        f"{borrower_population['borrow_utilization'].max():.1%}"
    )

    results = []
    for apr in sorted(set(float(x) for x in config.borrow_apr_scenarios)):
        rate_config = replace(config, borrow_apr=apr)
        print(f"\n--- KỊCH BẢN BORROW APR: {apr:.0%} ---")
        for ltv in _ltv_grid(config):
            agent_result = simulate_agent_based_portfolio(
                price_paths=price_paths,
                ltv=ltv,
                config=rate_config,
                borrower_population=borrower_population,
                oracle_anchor_price=oracle_data["oracle_price"],
            )
            summary = summarize_portfolio_simulation(agent_result, ltv, rate_config)
            row = {col: summary[col] for col in _V2_LEGACY_COLUMNS}
            results.append(row)
            print(f"Hoàn thành LTV {ltv:.0%} · APR {apr:.0%}")


    # --- LTV decision: apply ALL limits, then pick the largest feasible LTV per APR ---
    df = pd.DataFrame(results).sort_values(["Borrow APR", "LTV"]).reset_index(drop=True)
    df = apply_feasibility(df, config)
    apr_list = sorted(set(float(x) for x in config.borrow_apr_scenarios))
    optimal_ltv_by_apr, decision_by_apr, limit_sensitivity_by_apr = {}, {}, {}
    comprehensive_sensitivity_by_apr = {}
    for apr in apr_list:
        rate_df = df[np.isclose(df["Borrow APR"], apr)]
        decision = select_optimal_ltv(rate_df)
        if decision["optimal_ltv"] is not None:
            best = rate_df[np.isclose(rate_df["LTV"], decision["optimal_ltv"])].iloc[0]
            share = float(best["Closeout Share of Expected Loss"])
            decision["closeout_share_at_optimal"] = None if np.isnan(share) else share
            decision["peak_liquidation_slippage_at_optimal"] = float(best["Peak Liquidation Slippage"])
            decision["binding_constraints"] = decision["next_ltv_violations"] if decision["next_ltv"] is not None else "Biên trên của lưới (max_ltv)"
        else:
            decision["binding_constraints"] = decision["lowest_tested_ltv_violations"]
        key = f"{apr:.4f}"
        decision_by_apr[key] = decision
        optimal_ltv_by_apr[key] = decision["optimal_ltv"]
        limit_sensitivity_by_apr[key] = liquidation_limit_sensitivity(rate_df, config)
        comprehensive_sensitivity_by_apr[key] = comprehensive_risk_sensitivity(rate_df, config)
    baseline_apr = min(apr_list)
    optimal_ltv = optimal_ltv_by_apr[f"{baseline_apr:.4f}"]

    input_data = {
        "asset_structure": {
            "collateral_asset": "ETH",
            "debt_asset": "FLEX",
            "numeraire": "USD",
            "flex_price_mode": config.flex_price_mode,
            "flex_initial_price_usd": config.flex_initial_price_usd,
            "flex_scenario_shock_pct": config.flex_scenario_shock_pct,
            "flex_price_source": getattr(config, "flex_price_source", "assumed"),
            "mode_description": (
                "Mode A (Pegged Debt Assumption): 1 FLEX = $1.00 cố định"
                if config.flex_price_mode == "pegged"
                else f"Mode B (FLEX Stress Scenario): shock {config.flex_scenario_shock_pct:+.1%}"
            ),
        },
        "liquidity_crunch": {
            "haircut_active": float(getattr(config, "liquidity_haircut_pct", 0.0)) > 0.0,
            "haircut_pct": float(getattr(config, "liquidity_haircut_pct", 0.0)),
            "trigger_pct": float(getattr(config, "liquidity_haircut_trigger_pct", 0.15)),
            "recovery_steps": int(getattr(config, "liquidity_haircut_recovery_steps", 0)),
            "baseline_liquidity_usd": float(config.dex_liquidity_usd),
        },
        "market": {
            "binance_eth_price": current_price,
            "binance_chainlink_basis_gap": price_basis_gap,
        },
        "chainlink": oracle_data,
        "uniswap": dex_data,
        "merton": merton_params,
        "agents": {
            "n_borrower_agents": config.n_borrower_agents,
            "borrower_size_sigma": config.borrower_size_sigma,
            "min_borrow_utilization": config.min_borrow_utilization,
            "max_borrow_utilization": config.max_borrow_utilization,
        },
        "rate_sensitivity": {
            "borrow_apr_scenarios": sorted(set(float(x) for x in config.borrow_apr_scenarios)),
            "optimal_ltv_by_apr": optimal_ltv_by_apr,
            "rates_are_illustrative_scenarios": True,
        },
        "simulation": {
            "paths": config.n_sims,
            "horizon_days": config.horizon_days,
            "steps_per_day": config.steps_per_day,
            "ltv_min": config.min_ltv,
            "ltv_max": config.max_ltv,
            "ltv_step": config.ltv_step,
            "borrow_apr_scenarios": sorted(set(float(x) for x in config.borrow_apr_scenarios)),
            "oracle_delay_hours_used": config.oracle_delay_hours,
            "max_bad_debt_probability": config.max_bad_debt_probability,
            "max_cvar_ratio": config.max_cvar_ratio,
            "max_liquidation_probability": config.max_liquidation_probability,
            "max_hf_breach_probability": config.max_hf_breach_probability,
            "use_ci_upper_bound": config.use_ci_upper_bound,
        },
        "decision": {
            "baseline_apr": baseline_apr,
            "by_apr": decision_by_apr,
            "liquidation_limit_sensitivity_by_apr": limit_sensitivity_by_apr,
            "comprehensive_sensitivity_by_apr": comprehensive_sensitivity_by_apr,
            "limits_are_study_assumptions": True,
        },
    }

    print("\n=== BẢNG RỦI RO ===")
    percentage_columns = [
        "LTV", "Borrow APR", "P(HF Breach)", "P(HF Breach) CI95 Low", "P(HF Breach) CI95 High",
        "P(Liquidation)", "P(Liquidation) CI95 Low", "P(Liquidation) CI95 High",
        "P(Bad Debt)", "P(Bad Debt) CI95 Low", "P(Bad Debt) CI95 High",
        "Expected Loss/InitialDebt", "CVaR99/InitialDebt",
    ]
    formatters = {column: (lambda x: f"{x:.2%}") for column in percentage_columns}
    formatters.update({
        "Expected Loss": lambda x: f"${x:,.2f}",
        "Expected Slippage Cost": lambda x: f"${x:,.2f}",
        "Mean Minimum HF": lambda x: f"{x:.3f}",
        "VaR99": lambda x: f"${x:,.2f}",
        "CVaR99": lambda x: f"${x:,.2f}",
        "Average Liquidation Events": lambda x: f"{x:.2f}",
        "P(Realized Shortfall)": lambda x: f"{x:.2%}",
        "Expected Realized Loss": lambda x: f"${x:,.2f}",
        "Closeout Share of Expected Loss": lambda x: "n/a" if np.isnan(x) else f"{x:.1%}",
        "Peak Liquidation Slippage": lambda x: f"{x:.2%}",
    })
    print(df.drop(columns=["Violated Constraints"]).to_string(index=False, formatters=formatters))

    print("\n=== GIỚI HẠN RỦI RO (GIẢ ĐỊNH QUẢN TRỊ RỦI RO, KHÔNG PHẢI DỮ LIỆU QUAN SÁT) ===")
    basis = "cận trên Wilson CI95" if config.use_ci_upper_bound else "ước lượng điểm"
    print(f"Các xác suất được so với giới hạn bằng: {basis}")
    if config.max_hf_breach_probability is not None:
        print(f"  P(HF Breach)         <= {config.max_hf_breach_probability:.2%}")
    print(f"  P(Liquidation)       <= {config.max_liquidation_probability:.2%}")
    print(f"  P(Bad Debt)          <= {config.max_bad_debt_probability:.2%}  (terminal close-out shortfall)")
    print(f"  CVaR99/InitialDebt   <= {config.max_cvar_ratio:.2%}  (ước lượng điểm)")
    if config.use_ci_upper_bound:
        limits_in_use = [config.max_bad_debt_probability, config.max_liquidation_probability]
        if config.max_hf_breach_probability is not None:
            limits_in_use.append(config.max_hf_breach_probability)
        needed = max(min_simulations_for_limit(x) for x in limits_in_use)
        if config.n_sims < needed:
            print(f"CẢNH BÁO: n_sims={config.n_sims:,} < {needed:,.0f}: ngay cả khi 0 sự kiện, "
                  "cận trên Wilson vẫn vượt giới hạn nhỏ nhất ⇒ sẽ không có LTV khả thi.")

    for apr in apr_list:
        key = f"{apr:.4f}"
        decision = decision_by_apr[key]
        rate_df = df[np.isclose(df["Borrow APR"], apr)]
        print(f"\n=== QUYẾT ĐỊNH LTV · APR {apr:.0%} ===")
        print(format_decision_table(rate_df, decision))
        if decision["status"] == "NO_FEASIBLE_LTV":
            print(f"Trạng thái: NO_FEASIBLE_LTV — không có LTV nào trong "
                  f"[{config.min_ltv:.0%}, {config.max_ltv:.0%}] thỏa đồng thời các giới hạn.")
            print(f"Ngay cả LTV thấp nhất ({decision['lowest_tested_ltv']:.0%}) vi phạm: "
                  f"{decision['lowest_tested_ltv_violations']}")
            continue
        print(f"Trạng thái: OPTIMAL_FOUND — Optimal LTV = {decision['optimal_ltv']:.0%}")
        best = rate_df[np.isclose(rate_df["LTV"], decision["optimal_ltv"])].iloc[0]
        share = decision.get("closeout_share_at_optimal")
        if share is None:
            print("Cấu thành tổn thất tại Optimal: không ghi nhận Bad Debt trong các kịch bản mô phỏng.")
        else:
            print(f"Cấu thành Expected Loss tại Optimal: thanh lý thực tế {1 - share:.0%} · "
                  f"giả định đóng vị thế cuối kỳ {share:.0%}")
            if share > 0.5:
                print("LƯU Ý: Bad Debt chủ yếu đến từ giả định bán nốt tài sản cuối kỳ (thường do liquidator "
                      "không thực thi, ví dụ gas cao), không phải từ thanh lý đã xảy ra.")
        peak_slip = decision["peak_liquidation_slippage_at_optimal"]
        print(f"Slippage thanh lý cao nhất ghi nhận tại Optimal: {peak_slip:.2%} "
              f"(liquidation bonus {config.liquidation_bonus:.0%}).")
        if peak_slip < 0.5 * config.liquidation_bonus:
            print("LƯU Ý: slippage còn rất thấp so với bonus nên kênh thanh khoản dùng chung chưa làm thanh lý "
                  "hết lời ở quy mô danh mục này; thay đổi thanh khoản Uniswap sẽ ít tác động đến Optimal LTV.")
        if decision["next_ltv"] is not None:
            print(f"LTV kế tiếp {decision['next_ltv']:.0%} bị loại vì: {decision['next_ltv_violations']}")
        if decision["at_grid_upper_bound"]:
            print(f"CẢNH BÁO: Optimal LTV nằm đúng biên trên của lưới ({config.max_ltv:.0%}); "
                  "kết quả bị chặn bởi lưới tìm kiếm, cần mở rộng max_ltv hoặc siết giới hạn.")
        if decision["infeasible_ltv_below_optimal"]:
            lows = ", ".join(f"{x:.0%}" for x in decision["infeasible_ltv_below_optimal"])
            print(f"CẢNH BÁO: có LTV không khả thi nằm dưới mức tối ưu ({lows}); "
                  "rủi ro không đơn điệu theo LTV — kiểm tra nhiễu Monte Carlo/seed.")

    print(f"\n=== ĐỘ NHẠY CỦA OPTIMAL LTV THEO CÁC NGƯỠNG RỦI RO ĐỘC LẬP · APR {baseline_apr:.0%} ===")
    comp_sens = comprehensive_sensitivity_by_apr[f"{baseline_apr:.4f}"]

    print("--- 1. Độ nhạy theo P(Liquidation) (các giới hạn khác giữ nguyên) ---")
    for item in comp_sens["liquidation"]:
        label = f"{item['optimal_ltv']:.0%}" if item["optimal_ltv"] is not None else "không có LTV khả thi"
        nxt_info = f" (kế tiếp {item['next_ltv']:.0%} bị loại: {item['next_ltv_violations']})" if item["next_ltv"] is not None else ""
        print(f"  P(Liquidation) <= {item['limit']:>5.1%}  ->  Optimal LTV = {label}{nxt_info}")

    print("\n--- 2. Độ nhạy theo P(HF Breach) (các giới hạn khác giữ nguyên) ---")
    for item in comp_sens["hf_breach"]:
        label = f"{item['optimal_ltv']:.0%}" if item["optimal_ltv"] is not None else "không có LTV khả thi"
        nxt_info = f" (kế tiếp {item['next_ltv']:.0%} bị loại: {item['next_ltv_violations']})" if item["next_ltv"] is not None else ""
        print(f"  P(HF Breach)   <= {item['limit']:>5.1%}  ->  Optimal LTV = {label}{nxt_info}")

    print("\n--- 3. Độ nhạy theo P(Bad Debt) (các giới hạn khác giữ nguyên) ---")
    for item in comp_sens["bad_debt"]:
        label = f"{item['optimal_ltv']:.0%}" if item["optimal_ltv"] is not None else "không có LTV khả thi"
        nxt_info = f" (kế tiếp {item['next_ltv']:.0%} bị loại: {item['next_ltv_violations']})" if item["next_ltv"] is not None else ""
        print(f"  P(Bad Debt)    <= {item['limit']:>5.1%}  ->  Optimal LTV = {label}{nxt_info}")

    print("\n--- 4. Độ nhạy theo CVaR99 / Initial Debt (các giới hạn khác giữ nguyên) ---")
    for item in comp_sens["cvar_ratio"]:
        label = f"{item['optimal_ltv']:.0%}" if item["optimal_ltv"] is not None else "không có LTV khả thi"
        nxt_info = f" (kế tiếp {item['next_ltv']:.0%} bị loại: {item['next_ltv_violations']})" if item["next_ltv"] is not None else ""
        print(f"  CVaR99/Debt    <= {item['limit']:>5.1%}  ->  Optimal LTV = {label}{nxt_info}")

    base_decision = decision_by_apr[f"{baseline_apr:.4f}"]
    print(f"\nGiới hạn rủi ro đang trực tiếp quyết định / chặn Optimal LTV tại APR {baseline_apr:.0%}:")
    print(f"  -> {base_decision['binding_constraints']}")

    return df, optimal_ltv, input_data


def run_v1_6_onchain_analysis_with_inputs(config: ModelConfig | None = None):
    """Backward-compatible alias used by the existing Streamlit dashboard."""
    return run_v2_onchain_analysis_with_inputs(config=config)


def run_v1_6_onchain_analysis():
    df, optimal_ltv, _ = run_v2_onchain_analysis_with_inputs()
    return df, optimal_ltv


if __name__ == "__main__":
    run_v2_onchain_analysis_with_inputs()
