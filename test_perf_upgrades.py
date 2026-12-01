"""TDD verification suite for lossless performance upgrades:
1. Exact P(HF Breach) invariance pre-screening & precomputed simulation context
2. Multi-core ProcessPoolExecutor bit-exact parity with sequential execution
3. App Baseline 0% cache key invariance (haircut-agnostic) and invalidation
"""
from __future__ import annotations

from dataclasses import replace
import py_compile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from agent_engine import (
    generate_borrower_population,
    scale_borrower_population,
    simulate_agent_based_portfolio,
)
from config import ModelConfig
from main import (
    build_unified_ltv_results_table,
    comprehensive_risk_sensitivity,
    get_offline_demo_snapshot,
    optimize_hierarchical_ltv_debt_ceiling,
    select_optimal_ltv,
)
from simulation import simulate_merton_jump_diffusion


def _make_test_fixture(n_sims: int = 800, haircut_pct: float = 0.50):
    snap = get_offline_demo_snapshot()
    q = snap["uniswap_quoter"]
    cfg = ModelConfig(
        n_sims=n_sims,
        seed=42,
        borrow_apr=0.05,
        enable_dynamic_close_factor=True,
        hf_full_liquidation_threshold=0.95,
        oracle_delay_hours=float(snap["chainlink"]["oracle_p90_update_interval_hours"]),
        dex_liquidity_usd=float(snap["uniswap"]["liquidity_usd"]),
        use_uniswap_v3_quoter=True,
        slippage_curve_notional_usd=tuple(float(x) for x in q["notional_usd"]),
        slippage_curve_rates=tuple(float(x) for x in q["slippage"]),
        liquidity_haircut_pct=haircut_pct,
        liquidity_haircut_trigger_pct=0.15,
    )
    spot = float(snap["market"]["binance_eth_price"])
    oracle = float(snap["chainlink"]["oracle_price"])
    paths = simulate_merton_jump_diffusion(spot, snap["merton"], cfg)
    base_pop = generate_borrower_population(replace(cfg, borrower_collateral_scale=1.0))
    return snap, cfg, paths, base_pop, oracle


class TestBaselineMathematicalInvariants(unittest.TestCase):
    """Pre-upgrade mathematical invariants that must hold both before and after optimization."""

    def test_p_hf_breach_is_strictly_invariant_to_lb_scale_and_haircut(self):
        _, base_cfg, paths, base_pop, oracle = _make_test_fixture(n_sims=600, haircut_pct=0.0)
        ltv, lt = 0.78, 0.85

        ref_cfg = replace(base_cfg, liquidation_threshold=lt, liquidation_bonus=0.04, liquidity_haircut_pct=0.0)
        ref_res = simulate_agent_based_portfolio(paths, ltv, ref_cfg, base_pop, oracle_anchor_price=oracle)
        ref_breach = ref_res["Health_Factor_Breach_Scenarios"]

        for lb, scale, hc in ((0.06, 1.0, 0.0), (0.08, 250.0, 0.50), (0.04, 500.0, 0.60)):
            c = replace(
                base_cfg,
                liquidation_threshold=lt,
                liquidation_bonus=lb,
                borrower_collateral_scale=scale,
                liquidity_haircut_pct=hc,
            )
            pop_s = scale_borrower_population(base_pop, scale)
            res = simulate_agent_based_portfolio(paths, ltv, c, pop_s, oracle_anchor_price=oracle)
            np.testing.assert_array_equal(
                res["Health_Factor_Breach_Scenarios"],
                ref_breach,
                err_msg=f"P(HF Breach) changed for lb={lb}, scale={scale}, hc={hc}",
            )


class TestPerformanceUpgradesParity(unittest.TestCase):
    """Verifies the 3 upgrades preserve exact outputs without altering protocol math."""

    def test_precomputed_context_and_hf_breach_invariance_helper_exact(self):
        from agent_engine import evaluate_hf_breach_invariance, precompute_simulation_context

        _, cfg, paths, base_pop, oracle = _make_test_fixture(n_sims=700, haircut_pct=0.50)
        ctx = precompute_simulation_context(paths, cfg, oracle_anchor_price=oracle)

        for ltv, lt, lb, scale in ((0.72, 0.85, 0.06, 1.0), (0.80, 0.85, 0.04, 150.0)):
            c = replace(cfg, liquidation_threshold=lt, liquidation_bonus=lb, borrower_collateral_scale=scale)
            pop_s = scale_borrower_population(base_pop, scale)
            res_raw = simulate_agent_based_portfolio(paths, ltv, c, pop_s, oracle_anchor_price=oracle)
            res_ctx = simulate_agent_based_portfolio(
                paths, ltv, c, pop_s, oracle_anchor_price=oracle, precomputed_context=ctx
            )

            for key in (
                "Bad_Debt_Scenarios",
                "Realized_Shortfall_Scenarios",
                "Closeout_Shortfall_Scenarios",
                "Peak_Liquidation_Slippage_Scenarios",
                "Minimum_Health_Factor_Scenarios",
                "Slippage_Cost_Scenarios",
            ):
                np.testing.assert_allclose(res_ctx[key], res_raw[key], rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(
                res_ctx["Health_Factor_Breach_Scenarios"], res_raw["Health_Factor_Breach_Scenarios"]
            )
            np.testing.assert_array_equal(
                res_ctx["Liquidation_Flag_Scenarios"], res_raw["Liquidation_Flag_Scenarios"]
            )

            inv = evaluate_hf_breach_invariance(ltv, lt, c, base_pop, ctx)
            np.testing.assert_array_equal(inv["breach_mask"], res_raw["Health_Factor_Breach_Scenarios"])
            self.assertAlmostEqual(
                inv["p_hf_breach"], float(np.mean(res_raw["Health_Factor_Breach_Scenarios"])), places=12
            )

    def test_parallel_and_hf_pruning_match_sequential_unpruned_exact(self):
        _, cfg, paths, base_pop, oracle = _make_test_fixture(n_sims=800, haircut_pct=0.50)
        ltv_grid = (0.68, 0.72, 0.75, 0.78, 0.82)
        lt_grid = (0.80, 0.85)
        lb_grid = (0.04, 0.06)

        # Reference: sequential, no pruning
        ref_f, ref_c, ref_s = optimize_hierarchical_ltv_debt_ceiling(
            price_paths=paths,
            config=cfg,
            base_borrower_population=base_pop,
            ltv_values=ltv_grid,
            lt_values=lt_grid,
            lb_values=lb_grid,
            oracle_anchor_price=oracle,
            min_scale=1.0,
            max_iter=5,
            rel_tol=0.03,
            n_jobs=1,
            prune_hf_breach_threshold=None,
        )

        # Parallel (2 workers), no pruning -> must match EVERY column of frontier & candidates!
        prog_calls = []
        par_f, par_c, par_s = optimize_hierarchical_ltv_debt_ceiling(
            price_paths=paths,
            config=cfg,
            base_borrower_population=base_pop,
            ltv_values=ltv_grid,
            lt_values=lt_grid,
            lb_values=lb_grid,
            oracle_anchor_price=oracle,
            min_scale=1.0,
            max_iter=5,
            rel_tol=0.03,
            progress_callback=lambda done, tot, lbl: prog_calls.append((done, tot, lbl)),
            n_jobs=2,
            prune_hf_breach_threshold=None,
        )

        self.assertEqual(len(prog_calls), len(ref_c))
        self.assertEqual(par_s["status"], ref_s["status"])
        self.assertAlmostEqual(par_s["liquidity_crunch_rate"], ref_s["liquidity_crunch_rate"], places=12)
        np.testing.assert_allclose(
            par_s["effective_liquidity_history"], ref_s["effective_liquidity_history"], rtol=1e-12, atol=1e-12
        )
        pd.testing.assert_frame_equal(par_f, ref_f, check_exact=False, rtol=1e-11, atol=1e-11)
        pd.testing.assert_frame_equal(par_c, ref_c, check_exact=False, rtol=1e-11, atol=1e-11)

        # Parallel + HF breach invariance pruning (0.20) -> feasible frontier, decisions, & full sensitivity must match!
        pruned_f, pruned_c, pruned_s = optimize_hierarchical_ltv_debt_ceiling(
            price_paths=paths,
            config=cfg,
            base_borrower_population=base_pop,
            ltv_values=ltv_grid,
            lt_values=lt_grid,
            lb_values=lb_grid,
            oracle_anchor_price=oracle,
            min_scale=1.0,
            max_iter=5,
            rel_tol=0.03,
            n_jobs=2,
            prune_hf_breach_threshold=0.20,
        )

        self.assertEqual(pruned_s["status"], ref_s["status"])
        self.assertEqual(len(pruned_f), len(ref_f))
        self.assertEqual(len(pruned_c), len(ref_c))
        self.assertEqual(pruned_s["feasible_ltv_count"], ref_s["feasible_ltv_count"])
        self.assertEqual(pruned_s["feasible_bundle_count"], ref_s["feasible_bundle_count"])

        # All feasible frontier rows must match bit-for-bit
        pd.testing.assert_frame_equal(
            pruned_f[pruned_f["Feasible"]].reset_index(drop=True),
            ref_f[ref_f["Feasible"]].reset_index(drop=True),
            check_exact=False,
            rtol=1e-11,
            atol=1e-11,
        )
        if ref_s["highest_ltv"] is not None:
            self.assertEqual(pruned_s["highest_ltv"]["LTV"], ref_s["highest_ltv"]["LTV"])
            self.assertEqual(pruned_s["highest_ltv"]["LT*"], ref_s["highest_ltv"]["LT*"])
            self.assertEqual(pruned_s["highest_ltv"]["LB*"], ref_s["highest_ltv"]["LB*"])
            self.assertAlmostEqual(
                pruned_s["highest_ltv"]["Debt Ceiling (USD)"],
                ref_s["highest_ltv"]["Debt Ceiling (USD)"],
                places=6,
            )
            self.assertAlmostEqual(
                pruned_s["max_capacity"]["Debt Ceiling (USD)"],
                ref_s["max_capacity"]["Debt Ceiling (USD)"],
                places=6,
            )

        # Unified tables & sensitivity decisions (2%..20%) must match identically!
        ref_u_opt = build_unified_ltv_results_table(ref_f, ref_s["optimal_scale_metrics_by_ltv"], cfg)
        pruned_u_opt = build_unified_ltv_results_table(pruned_f, pruned_s["optimal_scale_metrics_by_ltv"], cfg)
        self.assertEqual(select_optimal_ltv(pruned_u_opt)["optimal_ltv"], select_optimal_ltv(ref_u_opt)["optimal_ltv"])

        ref_sens = comprehensive_risk_sensitivity(ref_s["min_scale_candidates_df"], cfg)
        pruned_sens = comprehensive_risk_sensitivity(pruned_s["min_scale_candidates_df"], cfg)
        for sens_key in ("liquidation", "hf_breach", "bad_debt", "cvar_ratio", "distress_joint"):
            ref_opt_ltvs = [item["optimal_ltv"] for item in ref_sens[sens_key]]
            pruned_opt_ltvs = [item["optimal_ltv"] for item in pruned_sens[sens_key]]
            self.assertEqual(pruned_opt_ltvs, ref_opt_ltvs, msg=f"Sensitivity mismatch on {sens_key}")

    def test_baseline_cache_key_haircut_invariance_and_invalidation(self):
        from main import build_baseline_cache_key

        snap, cfg50, _, _, _ = _make_test_fixture(n_sims=1000, haircut_pct=0.50)
        cfg0 = replace(cfg50, liquidity_haircut_pct=0.0, liquidity_haircut_trigger_pct=0.15)
        cfg60 = replace(cfg50, liquidity_haircut_pct=0.60, liquidity_haircut_trigger_pct=0.10)

        ltv_g = (0.70, 0.74, 0.78)
        lt_g = (0.80, 0.85)
        lb_g = (0.04, 0.06)

        k0 = build_baseline_cache_key(snap, cfg0, ltv_g, lt_g, lb_g, min_scale=1.0, max_scale=None)
        k50 = build_baseline_cache_key(snap, cfg50, ltv_g, lt_g, lb_g, min_scale=1.0, max_scale=None)
        k60 = build_baseline_cache_key(snap, cfg60, ltv_g, lt_g, lb_g, min_scale=1.0, max_scale=None)

        # Changing ONLY haircut % or haircut trigger must produce the EXACT same Baseline 0% cache key
        self.assertEqual(k0, k50)
        self.assertEqual(k50, k60)

        # Changing ANY baseline-relevant parameter must invalidate (change) the cache key
        k_apr = build_baseline_cache_key(
            snap, replace(cfg50, borrow_apr=0.10), ltv_g, lt_g, lb_g, min_scale=1.0, max_scale=None
        )
        k_scale = build_baseline_cache_key(snap, cfg50, ltv_g, lt_g, lb_g, min_scale=500.0, max_scale=None)
        k_lt = build_baseline_cache_key(snap, cfg50, ltv_g, (0.80, 0.85, 0.90), lb_g, min_scale=1.0, max_scale=None)
        k_gas = build_baseline_cache_key(
            snap, replace(cfg50, liquidation_gas_cost_usd=50.0), ltv_g, lt_g, lb_g, min_scale=1.0, max_scale=None
        )
        snap_alt = {**snap, "market": {**snap["market"], "binance_eth_price": snap["market"]["binance_eth_price"] + 5.0}}
        k_spot = build_baseline_cache_key(snap_alt, cfg50, ltv_g, lt_g, lb_g, min_scale=1.0, max_scale=None)

        for other in (k_apr, k_scale, k_lt, k_gas, k_spot):
            self.assertNotEqual(k50, other)

    def test_determinism_and_app_syntax(self):
        app_path = Path(__file__).with_name("app.py")
        py_compile.compile(str(app_path), doraise=True)

        _, cfg, paths, base_pop, oracle = _make_test_fixture(n_sims=600, haircut_pct=0.50)
        kwargs = dict(
            price_paths=paths,
            config=cfg,
            base_borrower_population=base_pop,
            ltv_values=(0.70, 0.74, 0.78),
            lt_values=(0.80, 0.85),
            lb_values=(0.04, 0.06),
            oracle_anchor_price=oracle,
            min_scale=1.0,
            max_iter=5,
            rel_tol=0.03,
            n_jobs=2,
            prune_hf_breach_threshold=0.20,
        )
        f1, c1, s1 = optimize_hierarchical_ltv_debt_ceiling(**kwargs)
        f2, c2, s2 = optimize_hierarchical_ltv_debt_ceiling(**kwargs)
        pd.testing.assert_frame_equal(f1, f2)
        pd.testing.assert_frame_equal(c1, c2)
        self.assertEqual(s1["status"], s2["status"])
        if s1["highest_ltv"] is not None:
            self.assertEqual(s1["highest_ltv"]["Debt Ceiling (USD)"], s2["highest_ltv"]["Debt Ceiling (USD)"])
            self.assertEqual(s1["max_capacity"]["Debt Ceiling (USD)"], s2["max_capacity"]["Debt Ceiling (USD)"])


if __name__ == "__main__":
    unittest.main()
