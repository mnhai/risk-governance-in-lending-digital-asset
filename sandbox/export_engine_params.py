"""Export optimal V4 risk parameters and QuoterV2 slippage curve for Hardhat Mainnet Fork validation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent_engine import generate_borrower_population
from config import ModelConfig
from main import (
    fetch_market_and_onchain_snapshot,
    get_offline_demo_snapshot,
    optimize_hierarchical_ltv_debt_ceiling,
)
from simulation import simulate_merton_jump_diffusion


def _load_snapshot(offline: bool) -> dict:
    if offline:
        return get_offline_demo_snapshot()
    try:
        return fetch_market_and_onchain_snapshot()
    except Exception as exc:
        print(f"[WARN] Live on-chain fetch fallback to offline demo snapshot: {exc}")
        return get_offline_demo_snapshot()


def _extract_op_point(summary: dict, frontier_df) -> dict:
    hi = summary.get("highest_ltv")
    if hi is not None:
        return {
            "status": summary["status"],
            "ltv": float(hi["LTV"]),
            "lt": float(hi["LT*"]),
            "lb": float(hi["LB*"]),
            "debt_ceiling_usd": float(hi["Debt Ceiling (USD)"]),
            "peak_slippage": float(hi["Peak Liquidation Slippage"]),
            "p_bad_debt": float(hi["P(Bad Debt)"]),
            "cvar99_ratio": float(hi["CVaR99/InitialDebt"]),
            "liquidity_crunch_rate": float(summary.get("liquidity_crunch_rate", 0.0)),
        }
    return {
        "status": summary["status"],
        "ltv": 0.72,
        "lt": 0.80,
        "lb": 0.04,
        "debt_ceiling_usd": 5_000_000.0,
        "peak_slippage": 0.0,
        "p_bad_debt": 0.0,
        "cvar99_ratio": 0.0,
        "liquidity_crunch_rate": float(summary.get("liquidity_crunch_rate", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export optimal risk parameters for Hardhat sandbox")
    parser.add_argument("--n-sims", type=int, default=3000, help="Monte Carlo paths for fast sandbox export")
    parser.add_argument("--offline", action="store_true", help="Force offline calibrated Mainnet snapshot")
    args = parser.parse_args()

    snap = _load_snapshot(args.offline)
    spot_usd = float(snap["market"]["binance_eth_price"])
    oracle_usd = float(snap["chainlink"]["oracle_price"])
    pool_tvl = float(snap["uniswap"]["liquidity_usd"])
    quoter = snap.get("uniswap_quoter") or {}
    q_notionals = tuple(float(x) for x in quoter.get("notional_usd", ()))
    q_rates = tuple(float(x) for x in quoter.get("slippage", ()))
    use_quoter = len(q_notionals) >= 2 and len(q_rates) == len(q_notionals)

    base_cfg = ModelConfig(
        n_sims=int(args.n_sims),
        borrow_apr=0.05,
        enable_dynamic_close_factor=True,
        hf_full_liquidation_threshold=0.95,
        oracle_delay_hours=float(snap["chainlink"]["oracle_p90_update_interval_hours"]),
        dex_liquidity_usd=pool_tvl,
        use_truncated_downside_jumps=True,
        enable_garch_volatility=True,
        use_uniswap_v3_quoter=use_quoter,
        slippage_curve_notional_usd=q_notionals if use_quoter else (),
        slippage_curve_rates=q_rates if use_quoter else (),
        liquidity_haircut_pct=0.0,
        liquidity_haircut_trigger_pct=0.15,
    )
    base_cfg.validate()

    print(f"Running V4 CRN simulation ({base_cfg.n_sims} paths · {'Offline Demo' if snap.get('is_offline_demo') else 'Live Mainnet'})...")
    paths = simulate_merton_jump_diffusion(spot_usd, snap["merton"], base_cfg)
    base_pop = generate_borrower_population(replace(base_cfg, borrower_collateral_scale=1.0))

    ltv_grid = (0.68, 0.70, 0.72, 0.74, 0.76, 0.78)
    lt_grid = (0.80, 0.85)
    lb_grid = (0.04, 0.06)

    f_base, _, s_base = optimize_hierarchical_ltv_debt_ceiling(
        price_paths=paths,
        config=base_cfg,
        base_borrower_population=base_pop,
        ltv_values=ltv_grid,
        lt_values=lt_grid,
        lb_values=lb_grid,
        oracle_anchor_price=oracle_usd,
        max_iter=8,
        rel_tol=0.03,
    )

    hc_cfg = replace(base_cfg, liquidity_haircut_pct=0.50, liquidity_haircut_trigger_pct=0.15)
    f_hc, _, s_hc = optimize_hierarchical_ltv_debt_ceiling(
        price_paths=paths,
        config=hc_cfg,
        base_borrower_population=base_pop,
        ltv_values=ltv_grid,
        lt_values=lt_grid,
        lb_values=lb_grid,
        oracle_anchor_price=oracle_usd,
        max_iter=8,
        rel_tol=0.03,
    )

    payload = {
        "source": "offline_demo" if snap.get("is_offline_demo") else "live_mainnet",
        "eth_spot_usd": spot_usd,
        "oracle_price_usd": oracle_usd,
        "pool_tvl_usd": pool_tvl,
        "borrow_apr": float(base_cfg.borrow_apr),
        "hf_full_liquidation_threshold": float(base_cfg.hf_full_liquidation_threshold),
        "baseline": _extract_op_point(s_base, f_base),
        "haircut_50": _extract_op_point(s_hc, f_hc),
        "quoter_curve": {
            "notional_usd": list(q_notionals),
            "slippage": list(q_rates),
        },
    }

    out_path = Path(__file__).with_name("last_params.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    print(
        f"Baseline  : LTV*={payload['baseline']['ltv']:.0%}, LT*={payload['baseline']['lt']:.0%}, "
        f"LB*={payload['baseline']['lb']:.0%}, DebtCeiling*=${payload['baseline']['debt_ceiling_usd']:,.0f}"
    )
    print(
        f"Haircut50 : LTV*={payload['haircut_50']['ltv']:.0%}, LT*={payload['haircut_50']['lt']:.0%}, "
        f"LB*={payload['haircut_50']['lb']:.0%}, DebtCeiling*=${payload['haircut_50']['debt_ceiling_usd']:,.0f} "
        f"(Crunch={payload['haircut_50']['liquidity_crunch_rate']:.1%})"
    )


if __name__ == "__main__":
    main()
