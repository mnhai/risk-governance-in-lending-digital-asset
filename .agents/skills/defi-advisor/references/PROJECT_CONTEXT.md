# Project Context Map — Crypto-Collateralized Lending Risk Model (V4)

## Research Objective
Find the **Optimal LTV** and liquidity-anchored **Max Debt Ceiling\*** across a configurable LTV grid (`50%–82%`, `1%` step) with endogenous `(LT*, LB*)` selection for an ETH-collateralized DeFi lending protocol (Collateral = `ETH`, Debt = `FLEX` stablecoin, Numeraire = `USD`) over a **7-day horizon** (`24` hourly steps/day, `10,000` Common Random Numbers Monte Carlo paths).

## Codebase Map (`d:\BTL Blockchain`)
- `config.py`: `ModelConfig` dataclass + `.validate()`. Holds market simulation, borrower population (`n_borrower_agents=30`, `borrower_distribution="pareto"`, `borrower_pareto_alpha=1.8`), FLEX price mode (`pegged` / `scenario`), protocol rules (including Aave V3 HF-based Dynamic Close Factor, structural bounds `min_lt_ltv_buffer=0.03`, `max_lt_lb_product=0.98`, static `liquidation_gas_cost_usd`, `enable_greedy_liquidation=True`), oracle delay, Uniswap V3 TVL proxy, opt-in `Liquidity Haircut` (`liquidity_haircut_pct=0.0`, `liquidity_haircut_trigger_pct=0.15`, `liquidity_haircut_recovery_steps=0`), 4 risk-governance limits, and V4 quantitative engine defaults (`use_truncated_downside_jumps=True`, `enable_garch_volatility=True`, `use_uniswap_v3_quoter=True`, `slippage_curve_notional_usd`, `slippage_curve_rates`).
- `data_engine.py`:
  - `fetch_realtime_price` & `fetch_historical_data`: Binance ETH/USDT spot and **3-year daily candles** (`days=1095`, excluding the still-open daily candle).
  - `fit_garch_11`: Pure-NumPy stationary GARCH(1,1) calibration via vectorized Gaussian QMLE (Stage 1 variance-targeted 2D grid + Stage 2 multi-resolution 3D refinement, enforcing `alpha + beta <= 0.994`).
  - `calibrate_merton_parameters`: Calibrates asymmetric downside-jump diffusion (`3*sigma` left-tail threshold, non-jump diffusion drift/volatility) and attaches `"garch"` parameters.
- `simulation.py`: `simulate_merton_jump_diffusion()`:
  - Pure-NumPy/math Acklam (2003) inverse normal CDF (`_norm_ppf_array`), Laplace continued-fraction root-finding (`_calibrate_truncated_normal_loc`), exact truncated negative-normal variance (`_truncated_neg_normal_var`), and Robert (1995) deep-tail rejection sampler (`_sample_truncated_negative_normal`) for mean-preserving strictly negative jumps (`use_truncated_downside_jumps`).
  - Daily GARCH(1,1) conditional variance evolution across intraday steps (`enable_garch_volatility`) subtracting exact truncated jump variance.
  - Preserves exact legacy RNG stream when both V4 flags are `False`.
- `onchain_engine.py`:
  - `fetch_chainlink_oracle_data`: Chainlink ETH/USD (`0x5f4eC3Df9cbd43714FE2740f5E3616155c5b8419`) latest price, age, and median/P90 historical round-update intervals.
  - `fetch_uniswap_liquidity` & `decode_uniswap_v3_pool_spot_usd`: Uniswap V3 ETH/USDC (`0x8ad599c3A0ff1De082011EFDDc58f1908eb6e6D8`) pool-balance TVL proxy and decoded `pool_spot_usd` from `slot0.sqrtPriceX96`.
  - `quote_uniswap_v3_slippage` & `build_uniswap_v3_slippage_curve`: Queries Uniswap V3 `QuoterV2` (`0x61fFE014bA17989E743c5F6cB21bF9697530B21e`) using `pool_spot_usd` across `(10, 50, 200, 500, 1000, 2500, 5000, 10000, 25000, 50000)` ETH with monotonic enforcement and graceful fallback to the power-law TVL proxy.
- `agent_engine.py`: `simulate_agent_based_portfolio()`:
  - Heterogeneous borrower population (`generate_borrower_population`, `scale_borrower_population`, 30 agents default with shifted Pareto `alpha=1.8` or optional lognormal, `80%–100%` utilization).
  - Exact pre-breach path screening.
  - Lagged Chainlink oracle in log-price space, profit-gated greedy sequential liquidators (`marginal_proceeds - repay - gas > 0`), optional Dynamic Close Factor (100% CF when `HF < hf_full_liquidation_threshold`), opt-in Endogenous Liquidity Crunch (`liquidity_haircut_pct` applied compatibly to both `QuoterV2` curves via effective notional scaling and the TVL proxy), and `QuoterV2` piecewise-linear slippage interpolation (`_estimate_slippage_array`).
  - Terminal loss decomposition: `Bad Debt = Realized Shortfall + Closeout Shortfall`, with closeout further decomposed into `Unhealthy_Closeout_Shortfall_Scenarios` (`terminal_hf < 1.0`) + `Healthy_Closeout_Shortfall_Scenarios` (`terminal_hf >= 1.0`).
- `main.py`:
  - Vectorized `_bootstrap_cvar_ratio_ci` (sparse-mixture + chunked dense paths, 500 resamples) and Wilson CI95 intervals.
  - `find_max_debt_ceiling` (log-space binary search) and `optimize_hierarchical_ltv_debt_ceiling` (Step 1 micro `(LT*, LB*)`, Step 2 macro frontier), returning both `optimal_scale_metrics_by_ltv` and `min_scale_metrics_by_ltv`.
  - `compare_close_factor_regimes` (Fixed 50% vs. Dynamic Aave V3 CF A/B comparison with fallback to `dynamic_dc["optimal_scale"]`).
  - `comprehensive_risk_sensitivity` (4 independent ceteris paribus sweeps plus synchronized `distress_joint` sweep with dynamic `(LT*, LB*)` re-selection at `min_scale`).
  - `get_offline_demo_snapshot` & `fetch_market_and_onchain_snapshot`.
- `app.py`: Streamlit **Aether Risk Terminal** with **5 tabs**:
  1. `📈 Đường biên (LTV, Debt Ceiling*)`: Top `(LTV, Max Debt Ceiling*)` macro frontier bar + Peak Slippage chart & bottom 2D Risk Regime Phase Map `(LTV × Debt Scale)` partitioning Safe Zone, DEX Liquidity/Bad Debt Ceiling, and Price-Risk Wall.
  2. `📋 Điểm Vận Hành & Bảng Đường biên`: Operating-point cards, normalized comparison chart, frontier/candidate tables + CSV export.
  3. `🎯 Độ nhạy rủi ro`: Synchronized `P(HF)=P(Liq)` sweep + 4 independent *ceteris paribus* sweeps at fixed `min_scale` with dynamic `(LT*, LB*)` re-selection, `NO_FEASIBLE_LTV` violation reasons, and 5 dark-theme Plotly charts.
  4. `📊 Bảng kết quả`: 2-mode scale switch (Optimal Scale default matching Tabs 1–2; `min_scale` secondary matching Tab 3), Bootstrap CI95 for `CVaR99/InitialDebt`, and Unhealthy vs. Healthy closeout breakdown.
  5. `🔌 Dữ liệu đầu vào`: Live/Offline Demo snapshot status, Chainlink & Uniswap V3 details, Merton + GARCH(1,1) parameters, and `QuoterV2` vs. TVL-proxy depth curve chart.
- `test_connection.py`: Diagnostic utility for `.env`, Alchemy/fallback RPC, Chainlink, Uniswap V3 pool, `QuoterV2`, and Binance API mirrors.
- `stress_test_cp4.py`: Standalone CP4 terminal stress-test suite (Market Crash, Liquidity Drain + Gas, APR × Limit matrix).
- `HD_Setup.md`: Windows & macOS setup guide.
- `test_model.py`: 70 unit tests covering V2 baseline, Asset Architecture ETH/FLEX/USD, Liquidation Mechanics, Sensitivity, Endogenous Liquidity Crunch (`F1–F8`), and Greedy Liquidation.
- `test_v4_upgrades.py`: 11 independent V4 tests covering `pool_spot_usd`, truncated ARJI-GARCH variance, 30-agent Pareto, and E2E pipeline smoke test.
- `sandbox/`: Hardhat Ethereum Mainnet Fork & Remix IDE sandbox (`contracts/FlexLendingVault.sol` with `depositAndBorrow`/`repay`/`withdraw`/`liquidate`/`liquidateWithMinOut`, `test/FlexLendingVault.test.js` with 5 fork tests, `export_engine_params.py`, `scripts/validate_on_fork.js`, and Remix scripts).

## 4 Simultaneous Feasibility Limits (Risk Appetite Assumptions)
1. `P(HF Breach) <= 10%` (Wilson CI95 upper bound) — liquidator-independent distress check (prevents high-gas loophole).
2. `P(Liquidation) <= 10%` (Wilson CI95 upper bound) — avoids cascade panic.
3. `P(Bad Debt) <= 1%` (Wilson CI95 upper bound) — solvency protection.
4. `CVaR99 / Initial Debt <= 2%` (point estimate; Bootstrap CI95 reported as diagnostic) — extreme tail-risk cap for Safety Module.

## Known Scope Boundaries
- **Single-pool liquidity**: `QuoterV2` queries the Uniswap V3 ETH/USDC 0.30% pool rather than multi-DEX aggregators (1inch/Curve/CEX).
- **Single collateral asset**: ETH only; no multi-collateral correlation matrix.
- **No mid-horizon borrower collateral top-up**: Borrowers are passive (no wallet top-up before liquidation).
- **Static 7-day horizon**: Evaluates a 7-day window per configuration rather than multi-month adaptive LTV governance.
