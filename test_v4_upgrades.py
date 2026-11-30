"""Independent V4 upgrade verification suite (QuoterV2 pool spot, truncated ARJI-GARCH variance, 30-agent Pareto, E2E smoke)."""
import math
import py_compile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from agent_engine import generate_borrower_population, simulate_agent_based_portfolio
from config import ModelConfig
from main import (
    build_unified_ltv_results_table,
    comprehensive_risk_sensitivity,
    get_offline_demo_snapshot,
    optimize_hierarchical_ltv_debt_ceiling,
)
from onchain_engine import (
    USDC_ADDRESS,
    WETH_ADDRESS,
    build_uniswap_v3_slippage_curve,
    decode_uniswap_v3_pool_spot_usd,
)
from simulation import (
    _sample_truncated_negative_normal,
    _truncated_neg_normal_var,
    simulate_merton_jump_diffusion,
)


class QuoterPoolSpotReferenceTests(unittest.TestCase):
    def test_decode_uniswap_v3_pool_spot_both_token_orders(self):
        for price_usd in (1650.0, 2650.0, 4000.0):
            sqrt_p_usdc_first = int(round(math.sqrt((10 ** 12) / price_usd) * (1 << 96)))
            decoded_usdc_first = decode_uniswap_v3_pool_spot_usd(
                sqrt_p_usdc_first,
                USDC_ADDRESS,
                WETH_ADDRESS,
                usdc_decimals=6,
                weth_decimals=18,
            )
            self.assertAlmostEqual(decoded_usdc_first, price_usd, delta=price_usd * 1e-6)

            sqrt_p_weth_first = int(round(math.sqrt(price_usd / (10 ** 12)) * (1 << 96)))
            decoded_weth_first = decode_uniswap_v3_pool_spot_usd(
                sqrt_p_weth_first,
                WETH_ADDRESS,
                USDC_ADDRESS,
                usdc_decimals=6,
                weth_decimals=18,
            )
            self.assertAlmostEqual(decoded_weth_first, price_usd, delta=price_usd * 1e-6)

    def test_decode_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            decode_uniswap_v3_pool_spot_usd(0, USDC_ADDRESS, WETH_ADDRESS)
        with self.assertRaises(ValueError):
            decode_uniswap_v3_pool_spot_usd(1 << 96, USDC_ADDRESS, "0x0000000000000000000000000000000000000001")

    def test_quoter_curve_isolates_amm_fee_from_chainlink_basis(self):
        pool_spot = 2650.0

        class _MockQuoteCall:
            def __init__(self, amt_wei: int):
                self.amt_wei = amt_wei

            def call(self):
                amt_eth = self.amt_wei / 1e18
                slip = 0.0030 + 0.00001 * amt_eth
                out_usdc = int(round(amt_eth * pool_spot * (1.0 - slip) * 1e6))
                return (out_usdc, 0, 2, 110000)

        class _MockQuoter:
            class functions:
                @staticmethod
                def quoteExactInputSingle(params):
                    return _MockQuoteCall(params[2])

        class _MockEth:
            @staticmethod
            def contract(address=None, abi=None):
                return _MockQuoter()

        class _MockWeb3:
            eth = _MockEth()

        curve = build_uniswap_v3_slippage_curve(
            pool_spot,
            eth_sizes=(10.0, 50.0, 200.0, 1000.0),
            fee=3000,
            w3=_MockWeb3(),
        )
        self.assertEqual(curve["source"], "quoter_v2")
        self.assertGreaterEqual(curve["slippage"][0], 0.0030)

    def test_offline_demo_snapshot_pool_spot_and_fee_consistency(self):
        snap = get_offline_demo_snapshot()
        uni = snap["uniswap"]
        decoded = decode_uniswap_v3_pool_spot_usd(
            uni["sqrt_price_x96"],
            uni["token0"],
            uni["token1"],
        )
        self.assertAlmostEqual(decoded, uni["pool_spot_usd"], delta=1e-4)
        self.assertAlmostEqual(uni["pool_spot_usd"], snap["uniswap_quoter"]["spot_price_usd"], places=6)
        self.assertGreaterEqual(min(snap["uniswap_quoter"]["slippage"]), 0.0030)


class TruncatedArjiGarchVarianceTests(unittest.TestCase):
    def test_truncated_neg_normal_var_matches_monte_carlo_across_regimes(self):
        rng = np.random.default_rng(2026)
        regimes = [
            (-0.12, 0.04),
            (-0.05, 0.15),
            (-0.002, 0.20),
            (-1e-5, 0.50),
        ]
        for mu_j, sigma_j in regimes:
            with self.subTest(mu_j=mu_j, sigma_j=sigma_j):
                exact_var = _truncated_neg_normal_var(mu_j, sigma_j)
                samples = _sample_truncated_negative_normal(rng, mu_j, sigma_j, 200_000)
                emp_var = float(np.var(samples))
                self.assertGreater(exact_var, 0.0)
                self.assertLess(abs(exact_var - emp_var) / max(emp_var, 1e-18), 0.03)

    def test_truncated_neg_normal_var_edge_cases(self):
        self.assertEqual(_truncated_neg_normal_var(0.0, 0.10), 0.0)
        self.assertEqual(_truncated_neg_normal_var(0.05, 0.10), 0.0)
        self.assertEqual(_truncated_neg_normal_var(-0.10, 0.0), 0.0)

    def test_arji_garch_day1_variance_preserves_target_with_large_sigma_j(self):
        daily_var = 0.0030
        cfg = ModelConfig(
            horizon_days=2,
            steps_per_day=24,
            n_sims=8000,
            seed=99,
            enable_garch_volatility=True,
            use_truncated_downside_jumps=True,
        )
        params = {
            "mu": 0.0,
            "mu_diffusion_log": 0.0,
            "sigma": math.sqrt(daily_var * 365.0),
            "lam": 18.0,
            "mu_j": -0.05,
            "sigma_j": 0.15,
            "garch": {
                "omega": 2e-5,
                "alpha": 0.10,
                "beta": 0.85,
                "current_daily_var": daily_var,
            },
        }
        paths = simulate_merton_jump_diffusion(2500.0, params, cfg)
        day1_ret = np.log(paths[24] / paths[0])
        self.assertAlmostEqual(float(np.var(day1_ret)), daily_var, delta=0.00035)


class ParetoPopulationAndV4PipelineTests(unittest.TestCase):
    def test_config_defaults_and_pareto_validation(self):
        cfg = ModelConfig()
        cfg.validate()
        self.assertEqual(cfg.n_borrower_agents, 30)
        self.assertEqual(cfg.borrower_distribution, "pareto")
        self.assertAlmostEqual(cfg.borrower_pareto_alpha, 1.8)

        with self.assertRaises(ValueError):
            ModelConfig(borrower_distribution="uniform").validate()
        with self.assertRaises(ValueError):
            ModelConfig(borrower_pareto_alpha=1.0).validate()
        with self.assertRaises(ValueError):
            ModelConfig(borrower_pareto_alpha=True).validate()

    def test_pareto_30_properties_and_concentration(self):
        cfg_pareto = ModelConfig(n_borrower_agents=30, borrower_distribution="pareto", borrower_pareto_alpha=1.8, borrower_collateral_scale=2.5)
        pop_p = generate_borrower_population(cfg_pareto)
        coll_p = pop_p["collateral_eth"]
        self.assertEqual(coll_p.size, 30)
        self.assertTrue(np.all(coll_p > 0.0))
        self.assertAlmostEqual(float(np.mean(coll_p)), 2.5, places=10)
        self.assertTrue(np.all(pop_p["borrow_utilization"] >= cfg_pareto.min_borrow_utilization))
        self.assertTrue(np.all(pop_p["borrow_utilization"] <= cfg_pareto.max_borrow_utilization))

        top_20_share_p = float(np.sum(np.sort(coll_p)[-6:]) / np.sum(coll_p))
        self.assertGreater(top_20_share_p, 0.45)

        cfg_logn = ModelConfig(n_borrower_agents=30, borrower_distribution="lognormal", borrower_collateral_scale=2.5)
        coll_l = generate_borrower_population(cfg_logn)["collateral_eth"]
        top_20_share_l = float(np.sum(np.sort(coll_l)[-6:]) / np.sum(coll_l))
        self.assertGreater(top_20_share_p, top_20_share_l)

    def test_pareto_static_gas_partial_liquidation_invariants(self):
        snap = get_offline_demo_snapshot()
        cfg = ModelConfig(
            n_sims=400,
            horizon_days=3,
            steps_per_day=12,
            borrow_apr=0.05,
            enable_dynamic_close_factor=True,
            liquidation_gas_cost_usd=100.0,
            dex_liquidity_usd=snap["uniswap"]["liquidity_usd"],
            use_uniswap_v3_quoter=True,
            slippage_curve_notional_usd=tuple(snap["uniswap_quoter"]["notional_usd"]),
            slippage_curve_rates=tuple(snap["uniswap_quoter"]["slippage"]),
        )
        paths = simulate_merton_jump_diffusion(snap["market"]["binance_eth_price"], snap["merton"], cfg)
        pop = generate_borrower_population(cfg)
        res = simulate_agent_based_portfolio(paths, 0.78, cfg, pop, oracle_anchor_price=snap["chainlink"]["oracle_price"])
        self.assertGreater(res["Partial_Batch_Liquidation_Steps"], 0)
        self.assertTrue(np.allclose(
            res["Realized_Shortfall_Scenarios"] + res["Closeout_Shortfall_Scenarios"],
            res["Bad_Debt_Scenarios"],
        ))
        self.assertTrue(np.all(res["Liquidation_Flag_Scenarios"] <= res["Health_Factor_Breach_Scenarios"]))

    def test_v4_e2e_pipeline_and_app_syntax_smoke(self):
        app_path = Path(__file__).with_name("app.py")
        py_compile.compile(str(app_path), doraise=True)

        snap = get_offline_demo_snapshot()
        q = snap["uniswap_quoter"]
        cfg = ModelConfig(
            n_sims=600,
            borrow_apr=0.05,
            enable_dynamic_close_factor=True,
            oracle_delay_hours=float(snap["chainlink"]["oracle_p90_update_interval_hours"]),
            dex_liquidity_usd=float(snap["uniswap"]["liquidity_usd"]),
            use_uniswap_v3_quoter=True,
            slippage_curve_notional_usd=tuple(q["notional_usd"]),
            slippage_curve_rates=tuple(q["slippage"]),
            liquidity_haircut_pct=0.50,
            liquidity_haircut_trigger_pct=0.15,
        )
        paths = simulate_merton_jump_diffusion(snap["market"]["binance_eth_price"], snap["merton"], cfg)
        base_pop = generate_borrower_population(cfg)
        frontier_df, candidates_df, summary = optimize_hierarchical_ltv_debt_ceiling(
            price_paths=paths,
            config=cfg,
            base_borrower_population=base_pop,
            ltv_values=(0.68, 0.72, 0.76),
            lt_values=(0.80, 0.85),
            lb_values=(0.04, 0.06),
            oracle_anchor_price=float(snap["chainlink"]["oracle_price"]),
            max_iter=5,
            rel_tol=0.04,
        )
        self.assertFalse(frontier_df.empty)
        self.assertFalse(candidates_df.empty)
        self.assertIn(summary["status"], ("OPTIMAL_FOUND", "NO_FEASIBLE_LTV"))

        unified = build_unified_ltv_results_table(frontier_df, summary["optimal_scale_metrics_by_ltv"], cfg)
        self.assertEqual(len(unified), len(frontier_df))

        sens = comprehensive_risk_sensitivity(summary["min_scale_candidates_df"], cfg)
        self.assertIn("distress_joint", sens)


if __name__ == "__main__":
    unittest.main()
