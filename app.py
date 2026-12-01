from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent_engine import generate_borrower_population
from config import ModelConfig
from main import (
    build_baseline_cache_key,
    build_unified_ltv_results_table,
    comprehensive_risk_sensitivity,
    fetch_market_and_onchain_snapshot,
    get_offline_demo_snapshot,
    optimize_hierarchical_ltv_debt_ceiling,
    select_optimal_ltv,
)
from simulation import simulate_merton_jump_diffusion

FIXED_N_SIMS = ModelConfig().n_sims


st.set_page_config(
    page_title="Aether | Lending Risk",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink: #e8eef8; --muted: #91a0b8; --panel: #111b2b; --line: #233149; --mint: #62e6bd; }
    .stApp { background: #0a111d; color: var(--ink); font-family: 'DM Sans', sans-serif; }
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.03em; }
    .block-container { max-width: 1440px; padding-top: 1.35rem; padding-bottom: 2.5rem; }
    .brand { color: var(--mint); font: 700 0.82rem 'Space Grotesk', sans-serif; letter-spacing: .16em; text-transform: uppercase; }
    .hero { padding: 1.15rem 1.5rem; margin: .25rem 0 1rem; border: 1px solid #263650; border-radius: 16px;
            background: radial-gradient(ellipse at 90% 10%, #17384a 0, transparent 42%), linear-gradient(135deg, #121e30, #101a29); }
    .hero p { color: var(--muted); margin: .35rem 0 0; }
    .eyebrow { color: var(--mint); font-size: .76rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
    div[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); padding: 1rem 1.1rem; border-radius: 14px; }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; }
    div[data-testid="stMetricValue"] > div { color: var(--ink); }
    div[data-testid="stMetricDelta"] { font-size: .8rem; }
    .note { color: var(--muted); font-size: .86rem; }
    .empty { border: 1px dashed #31415a; border-radius: 16px; padding: 2rem; background: #101927; }
    .empty p { color: var(--muted); }
    button[kind="primary"] { background: var(--mint); color: #07131b; border: 0; font-weight: 700; }
    button[kind="primary"]:hover { background: #8af1d1; color: #07131b; }
    .opt-banner { background: var(--panel); border: 1px solid var(--line); border-left: 3px solid var(--mint);
                  border-radius: 14px; padding: 1rem 1.25rem; margin: .75rem 0 1rem; }
    .opt-banner--warn { border-left-color: #f59e0b; }
    .opt-banner-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.05rem; font-weight: 600; color: var(--ink); margin: 0; }
    .opt-banner-sub { color: var(--muted); font-size: .88rem; margin: .3rem 0 0; }
    .opt-pills { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .7rem; }
    .opt-pill { background: #0d1624; border: 1px solid var(--line); border-radius: 999px; padding: .2rem .65rem;
                font-size: .78rem; color: var(--muted); display: inline-flex; align-items: center; gap: .3rem; }
    .opt-pill strong { color: var(--ink); font-weight: 600; }
    .arch-card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%; }
    .arch-card--featured { border-color: rgba(98, 230, 189, 0.55); box-shadow: inset 0 2px 0 0 var(--mint); }
    .arch-title { font-size: .8rem; font-weight: 700; letter-spacing: .04em; color: var(--muted); text-transform: uppercase; margin-bottom: .35rem; }
    .arch-card--featured .arch-title { color: var(--mint); }
    .arch-bundle { font-family: 'Space Grotesk', sans-serif; font-size: 1.22rem; font-weight: 700; color: var(--ink); letter-spacing: -0.02em; }
    .arch-grid { display: grid; grid-template-columns: 1fr 1fr; gap: .55rem .85rem; margin: .8rem 0 .75rem; }
    .arch-k { font-size: .74rem; color: var(--muted); line-height: 1.2; }
    .arch-v { font-family: 'Space Grotesk', sans-serif; font-size: .95rem; font-weight: 600; color: var(--ink); margin-top: .12rem; }
    .arch-desc { color: var(--muted); font-size: .8rem; margin: 0; padding-top: .6rem; border-top: 1px solid var(--line); }
    .panel-head { font-family: 'Space Grotesk', sans-serif; font-size: 1rem; font-weight: 600; color: var(--ink); margin: 0 0 .2rem; }
    .panel-sub { color: var(--muted); font-size: .83rem; margin: 0 0 .6rem; line-height: 1.45; }
    .insight-note { background: #0d1624; border: 1px solid var(--line); border-left: 3px solid var(--mint);
                    border-radius: 10px; padding: .6rem .85rem; margin-top: .45rem; font-size: .82rem; color: var(--muted); line-height: 1.45; }
    .insight-note strong { color: var(--ink); }
    [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] { gap: .45rem; flex-wrap: wrap; }
    [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] label {
      background: #0d1624; border: 1px solid var(--line); border-radius: 999px; padding: .35rem .9rem;
      margin: 0 !important; transition: border-color .15s ease, background .15s ease;
    }
    [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] label:hover {
      border-color: rgba(98, 230, 189, 0.45);
    }
    [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) {
      background: rgba(98, 230, 189, 0.12); border-color: var(--mint);
    }
    [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] label > div:first-child { display: none; }
    [data-testid="stMain"] div[role="radiogroup"][aria-orientation="horizontal"] label p {
      font-size: .85rem; font-weight: 600; color: var(--ink);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _plotly_dark_layout(height: int = 380, margin_t: int = 44) -> dict:
    """Return shared dark-theme Plotly layout defaults aligned with Aether UI."""
    return dict(
        template="plotly_dark",
        paper_bgcolor="#111b2b",
        plot_bgcolor="#0a111d",
        font=dict(color="#e8eef8", family="DM Sans, sans-serif", size=12),
        height=height,
        margin=dict(l=16, r=16, t=margin_t, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor="#111b2b",
            bordercolor="#233149",
            font=dict(color="#e8eef8", family="DM Sans, sans-serif"),
        ),
    )


st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AETHER RISK TERMINAL · ETH / FLEX / USD</div>
      <h1 style="margin:.3rem 0 0">Crypto Lending Risk Engine</h1>
      <p>Tối ưu <code>(LTV, LT*, LB*)</code> và <code>Max Debt Ceiling*</code> cho tài sản thế chấp <strong>ETH</strong> · nợ <strong>FLEX</strong> (<strong>USD</strong>).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# GLOBAL PARAMETER & ACTION CONTROL PANEL (ABOVE TABS)
# ==============================================================================
with st.container(border=True):
    q_c1, q_c2, q_c3, q_c4, q_c5 = st.columns([0.9, 1.35, 1.45, 1.15, 1.05])
    with q_c1:
        opt_borrow_apr_pct = st.number_input(
            "Borrow APR (%)",
            min_value=0,
            max_value=30,
            value=5,
            step=1,
            key="opt_borrow_apr_pct",
            help="Lãi suất vay quy năm áp dụng cho toàn bộ danh mục trong kỳ 7 ngày.",
        )
    with q_c2:
        st.markdown('<div style="height:1.65rem"></div>', unsafe_allow_html=True)
        opt_enable_dyn_cf = st.toggle(
            "Dynamic CF (Aave V3)",
            value=True,
            key="opt_enable_dyn_cf",
            help="Nâng tỷ lệ thanh lý từ 50% lên 100% khi HF rơi xuống dưới ngưỡng suy kiệt sâu.",
        )
    with q_c3:
        opt_hf_full_thresh = st.slider(
            "Ngưỡng HF thanh lý 100%",
            min_value=0.85,
            max_value=0.99,
            value=0.95,
            step=0.01,
            disabled=not opt_enable_dyn_cf,
            key="opt_hf_full_thresh",
            help="Chuẩn Aave V3 là 0.95: khi HF < 0.95 cho phép thanh lý 100% khoản nợ.",
        )
    with q_c4:
        st.markdown('<div style="height:1.65rem"></div>', unsafe_allow_html=True)
        run_optimizer = st.button(
            "▶ Chạy Tối ưu",
            type="primary",
            use_container_width=True,
            key="run_optimizer_btn",
        )
    with q_c5:
        st.markdown('<div style="height:1.65rem"></div>', unsafe_allow_html=True)
        reload_onchain = st.button(
            "🔄 Tải lại On-chain",
            use_container_width=True,
            key="reload_onchain_btn",
            help="Tải lại snapshot dữ liệu Binance, Chainlink và Uniswap V3 mới nhất.",
        )

with st.expander("⚙️ Tùy chỉnh lưới (LTV, LT, LB) & Tham số nâng cao", expanded=False):
    st.caption("**Nhóm A · Lưới tìm kiếm `(LTV, LT, LB)`**")
    g_c1, g_c2, g_c3 = st.columns(3)
    with g_c1:
        opt_ltv_range_pct = st.slider(
            "Dải LTV quét (bước 1%)",
            min_value=50,
            max_value=82,
            value=(50, 82),
            step=1,
            format="%d%%",
            key="opt_ltv_range_pct",
        )
        opt_ltv_grid = [
            round(v / 100.0, 4)
            for v in range(opt_ltv_range_pct[0], opt_ltv_range_pct[1] + 1)
        ]
    with g_c2:
        opt_lt_grid = st.multiselect(
            "LT Grid",
            options=[0.75, 0.80, 0.85, 0.88, 0.90],
            default=[0.80, 0.85, 0.90],
            format_func=lambda x: f"{x:.0%}",
            key="opt_lt_grid_hier",
        )
    with g_c3:
        opt_lb_grid = st.multiselect(
            "LB Grid",
            options=[0.04, 0.05, 0.06, 0.08, 0.10],
            default=[0.04, 0.06, 0.08],
            format_func=lambda x: f"{x:.0%}",
            key="opt_lb_grid_hier",
        )

    st.caption("**Nhóm B · Ràng buộc cấu trúc, Gas & Tìm kiếm Debt Ceiling**")
    r_c1, r_c2, r_c3, r_c4, r_c5 = st.columns(5)
    with r_c1:
        opt_min_buffer = st.number_input(
            "Min Buffer (LT−LTV)",
            min_value=0.0,
            max_value=0.30,
            value=0.03,
            step=0.01,
            key="opt_min_buffer",
        )
    with r_c2:
        opt_max_lt_lb = st.number_input(
            "Max LT×(1+LB)",
            min_value=0.80,
            max_value=1.00,
            value=0.98,
            step=0.01,
            key="opt_max_lt_lb",
        )
    with r_c3:
        opt_gas_usd = st.number_input(
            "Gas thanh lý ($)",
            min_value=0.0,
            max_value=5_000.0,
            value=0.0,
            step=10.0,
            key="opt_gas_usd",
        )
    with r_c4:
        opt_max_scale_input = st.number_input(
            "Max Scale (0=tự động)",
            min_value=0.0,
            max_value=100_000.0,
            value=0.0,
            step=10.0,
            key="opt_max_scale_input",
            help="0 = tự động neo theo 1x thanh khoản DEX Uniswap V3.",
        )
    with r_c5:
        st.markdown(
            '<div style="height:1.65rem"></div>'
            '<div class="opt-pills" style="margin-top:0">'
            f'<span class="opt-pill"><strong>MC: {FIXED_N_SIMS:,} paths (cố định)</strong></span>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.caption("**Nhóm C · Chế độ giá FLEX & Quy mô Danh mục**")
    f_c1, f_c2, f_c3 = st.columns([1.45, 1.15, 1.1])
    with f_c1:
        flex_mode_choice = st.radio(
            "Chế độ giá FLEX/USD",
            options=["Mode A: Pegged ($1.00)", "Mode B: Scenario Shock"],
            index=0,
            horizontal=True,
            key="global_flex_mode_choice",
            help="Mode A: giả định 1 FLEX = $1 cố định. Mode B: giả định kịch bản giá FLEX biến động (stress test).",
        )
    is_scenario = "Mode B" in flex_mode_choice
    flex_mode = "scenario" if is_scenario else "pegged"
    with f_c2:
        if is_scenario:
            flex_shock = (
                st.slider(
                    "Cú sốc giá FLEX (%)",
                    min_value=-30.0,
                    max_value=30.0,
                    value=0.0,
                    step=5.0,
                    format="%+0.0f%%",
                    key="global_flex_shock",
                    help="Ví dụ +10%: FLEX tăng giá lên $1.10 làm nợ USD tăng và HF xấu đi; -10%: FLEX giảm giá xuống $0.90.",
                )
                / 100.0
            )
        else:
            flex_shock = 0.0
            st.markdown(
                '<div style="height:1.65rem"></div>'
                '<p class="note" style="margin:0">Cố định 1 FLEX = $1.00 (Pegged)</p>',
                unsafe_allow_html=True,
            )
    with f_c3:
        portfolio_scale = st.number_input(
            "Quy mô danh mục cơ sở (Collateral Scale)",
            min_value=0.1,
            max_value=500.0,
            value=1.0,
            step=1.0,
            key="global_portfolio_scale",
            help="Hệ số nhân quy mô vị thế borrower cơ sở (min_scale) cho bộ tối ưu hợp nhất và bảng rủi ro. Tăng lên (ví dụ 50x–100x) để kích hoạt tác động trượt giá thanh khoản.",
        )

    st.caption("**Nhóm D · Chế độ Dữ liệu, Cú sốc Thanh khoản & Giới hạn Quản trị Rủi ro**")
    d_c1, d_c2, d_c3 = st.columns([0.95, 1.25, 1.80])
    with d_c1:
        opt_offline_demo_mode = st.toggle(
            "Chế độ Demo Offline",
            value=False,
            key="opt_offline_demo_mode",
            help="Dùng snapshot chuẩn Mainnet ngoại tuyến (không cần API/RPC) để demo hoặc chạy kiểm thử độc lập.",
        )
    with d_c2:
        opt_haircut_enabled = st.toggle(
            "Stress-test Rút thanh khoản LP (Haircut)",
            value=False,
            key="opt_haircut_enabled",
            help="Nếu bật, khi ETH sập >= ngưỡng kích hoạt trong 24h hoặc từ đầu kỳ, độ sâu pool DEX bị cắt giảm tương ứng để mô phỏng LP rút thanh khoản.",
        )
    with d_c3:
        st.markdown(
            '<div class="opt-pills" style="margin-top:0.15rem">'
            '<span class="opt-pill"><strong>Động cơ mặc định:</strong> Greedy Liquidator · Truncated Downside Jumps · '
            'Uniswap V3 QuoterV2 (tự fallback TVL) · GARCH(1,1)</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    opt_haircut_pct = 0.0
    opt_haircut_trigger_pct = 15.0
    if opt_haircut_enabled:
        hc_c1, hc_c2, _ = st.columns([1.0, 1.0, 2.0])
        with hc_c1:
            opt_haircut_pct = float(
                st.slider(
                    "Mức cắt thanh khoản LP (%)",
                    min_value=5,
                    max_value=80,
                    value=50,
                    step=5,
                    format="%d%%",
                    key="opt_haircut_pct",
                    help="Tỷ lệ thanh khoản DEX bị LP rút khỏi pool khi trigger xảy ra (tham chiếu thực tế: 40–60% trong cú sập 05/08/2024).",
                )
            )
        with hc_c2:
            opt_haircut_trigger_pct = float(
                st.slider(
                    "Ngưỡng ETH sập kích hoạt (%)",
                    min_value=5,
                    max_value=40,
                    value=15,
                    step=5,
                    format="%d%%",
                    key="opt_haircut_trigger_pct",
                    help="Khi ETH giảm >= X% trong 24h trượt hoặc từ S0, cắt giảm thanh khoản DEX ngay lập tức.",
                )
            )

    st.markdown(
        """
        <div class="insight-note" style="margin-top:.35rem">
          <strong>4 giới hạn sàng lọc đồng thời:</strong>
          <code>P(HF Breach) &lt;= 10% (Wilson CI95 High)</code> ·
          <code>P(Liquidation) &lt;= 10% (Wilson CI95 High)</code> ·
          <code>P(Bad Debt) &lt;= 1% (Wilson CI95 High)</code> ·
          <code>CVaR99 / Initial Debt &lt;= 2% (Point Estimate + Bootstrap CI95 diagnostic)</code>.<br>
          <strong>Ghi chú Gas:</strong> Mức <code>$0</code> cô lập cơ chế thị trường &amp; trượt giá thuần túy; đặt <code>$50–$500</code> để stress-test tắc nghẽn mạng và hiện tượng <em>Liquidation Freeze</em>.
        </div>
        """,
        unsafe_allow_html=True,
    )

config = ModelConfig(
    n_sims=FIXED_N_SIMS,
    borrower_collateral_scale=float(portfolio_scale),
    flex_price_mode=flex_mode,
    flex_scenario_shock_pct=float(flex_shock),
    flex_price_source="stress_scenario" if is_scenario else "assumed_pegged",
)


def _fetch_and_store_market_snapshot(use_offline_demo: bool = False) -> bool:
    if use_offline_demo:
        snapshot = get_offline_demo_snapshot()
        st.session_state.market_snapshot = snapshot
        st.session_state.market_snapshot_timestamp = datetime.now().astimezone().strftime("%d/%m/%Y %H:%M:%S")
        st.session_state.pop("offline_fallback_reason", None)
        return True
    try:
        with st.spinner("Đang tải snapshot dữ liệu thị trường & on-chain (Binance, Chainlink, Uniswap V3)..."):
            snapshot = fetch_market_and_onchain_snapshot()
        st.session_state.market_snapshot = snapshot
        st.session_state.market_snapshot_timestamp = datetime.now().astimezone().strftime("%d/%m/%Y %H:%M:%S")
        st.session_state.pop("offline_fallback_reason", None)
        return True
    except Exception as error:
        snapshot = get_offline_demo_snapshot()
        st.session_state.market_snapshot = snapshot
        st.session_state.market_snapshot_timestamp = datetime.now().astimezone().strftime("%d/%m/%Y %H:%M:%S")
        st.session_state.offline_fallback_reason = str(error)
        st.warning(
            f"Không thể tải dữ liệu live ({error}). Hệ thống đã tự động chuyển sang **Chế độ Demo Offline**."
        )
        return True


if reload_onchain:
    _fetch_and_store_market_snapshot(use_offline_demo=bool(opt_offline_demo_mode))

if run_optimizer:
    if not opt_lt_grid or not opt_lb_grid:
        st.warning("Vui lòng chọn ít nhất một giá trị cho cả LT Grid và LB Grid.")
    else:
        opt_min_scale = float(portfolio_scale)
        opt_max_scale = None if opt_max_scale_input <= 0.0 else float(opt_max_scale_input)
        if opt_max_scale is not None and opt_max_scale < opt_min_scale:
            st.error(
                f"Max Scale phải >= Quy mô danh mục cơ sở ({opt_min_scale:,.1f}x) "
                "(hoặc để 0 để tự động neo theo 2x DEX TVL)."
            )
        else:
            if "market_snapshot" not in st.session_state:
                snapshot_ready = _fetch_and_store_market_snapshot(use_offline_demo=bool(opt_offline_demo_mode))
            elif opt_offline_demo_mode and not st.session_state.market_snapshot.get("is_offline_demo", False):
                snapshot_ready = _fetch_and_store_market_snapshot(use_offline_demo=True)
            elif (
                not opt_offline_demo_mode
                and st.session_state.market_snapshot.get("is_offline_demo", False)
                and not st.session_state.get("offline_fallback_reason")
            ):
                snapshot_ready = _fetch_and_store_market_snapshot(use_offline_demo=False)
            else:
                if opt_offline_demo_mode:
                    st.session_state.pop("offline_fallback_reason", None)
                snapshot_ready = True

            if snapshot_ready and "market_snapshot" in st.session_state:
                try:
                    snapshot = st.session_state.market_snapshot
                    opt_market = snapshot["market"]
                    opt_oracle = snapshot["chainlink"]
                    opt_dex = snapshot["uniswap"]
                    opt_merton = snapshot["merton"]
                    quoter_data = snapshot.get("uniswap_quoter") or {}
                    q_notionals = tuple(float(x) for x in quoter_data.get("notional_usd", ()))
                    q_rates = tuple(float(x) for x in quoter_data.get("slippage", ()))
                    has_valid_quoter = len(q_notionals) >= 2 and len(q_notionals) == len(q_rates)
                    use_quoter_curve = bool(has_valid_quoter)

                    opt_cfg = replace(
                        config,
                        n_sims=FIXED_N_SIMS,
                        borrow_apr=float(opt_borrow_apr_pct) / 100.0,
                        enable_dynamic_close_factor=bool(opt_enable_dyn_cf),
                        hf_full_liquidation_threshold=float(opt_hf_full_thresh),
                        min_lt_ltv_buffer=float(opt_min_buffer),
                        max_lt_lb_product=float(opt_max_lt_lb),
                        liquidation_gas_cost_usd=float(opt_gas_usd),
                        enable_greedy_liquidation=True,
                        oracle_delay_hours=float(opt_oracle["oracle_p90_update_interval_hours"]),
                        dex_liquidity_usd=float(opt_dex["liquidity_usd"]),
                        min_ltv=float(opt_ltv_grid[0]),
                        max_ltv=float(opt_ltv_grid[-1]),
                        ltv_step=0.01,
                        borrower_collateral_scale=opt_min_scale,
                        use_truncated_downside_jumps=True,
                        enable_garch_volatility=True,
                        use_uniswap_v3_quoter=use_quoter_curve,
                        slippage_curve_notional_usd=q_notionals if use_quoter_curve else (),
                        slippage_curve_rates=q_rates if use_quoter_curve else (),
                        liquidity_haircut_pct=(opt_haircut_pct / 100.0) if opt_haircut_enabled else 0.0,
                        liquidity_haircut_trigger_pct=(opt_haircut_trigger_pct / 100.0) if opt_haircut_enabled else 0.15,
                    )
                    opt_cfg.validate()

                    progress_bar = st.progress(
                        0.0,
                        text=f"Đang tạo quỹ đạo giá CRN ({FIXED_N_SIMS:,} paths) và danh mục borrower...",
                    )
                    opt_price_paths = simulate_merton_jump_diffusion(
                        float(opt_market["binance_eth_price"]),
                        opt_merton,
                        opt_cfg,
                    )
                    opt_base_pop = generate_borrower_population(replace(opt_cfg, borrower_collateral_scale=1.0))

                    has_haircut_run = opt_cfg.liquidity_haircut_pct > 0.0
                    baseline_cache = st.session_state.setdefault("baseline_opt_cache", {})
                    baseline_cache_key = build_baseline_cache_key(
                        snapshot=snapshot,
                        config=opt_cfg,
                        ltv_values=tuple(opt_ltv_grid),
                        lt_values=tuple(opt_lt_grid),
                        lb_values=tuple(opt_lb_grid),
                        min_scale=opt_min_scale,
                        max_scale=opt_max_scale,
                        max_iter=10,
                        rel_tol=0.025,
                    )
                    baseline_cache_hit = has_haircut_run and (baseline_cache_key in baseline_cache)

                    def _on_progress(done_idx: int, total_items: int, label: str) -> None:
                        frac = min(max(done_idx / max(total_items, 1), 0.0), 1.0)
                        if has_haircut_run and not baseline_cache_hit:
                            progress_bar.progress(
                                frac * 0.52,
                                text=f"[1/2 · LP Haircut -{opt_cfg.liquidity_haircut_pct:.0%}] {done_idx}/{total_items}: {label}",
                            )
                        elif has_haircut_run:
                            progress_bar.progress(
                                frac * 0.95,
                                text=f"[LP Haircut -{opt_cfg.liquidity_haircut_pct:.0%} · Dùng cache Baseline 0%] {done_idx}/{total_items}: {label}",
                            )
                        else:
                            progress_bar.progress(
                                frac * 0.95,
                                text=f"Bước 1 (Tối ưu vi mô · {FIXED_N_SIMS:,} paths) {done_idx}/{total_items}: {label}",
                            )

                    frontier_df, candidates_df, opt_summary = optimize_hierarchical_ltv_debt_ceiling(
                        price_paths=opt_price_paths,
                        config=opt_cfg,
                        base_borrower_population=opt_base_pop,
                        ltv_values=tuple(opt_ltv_grid),
                        lt_values=tuple(opt_lt_grid),
                        lb_values=tuple(opt_lb_grid),
                        oracle_anchor_price=float(opt_oracle["oracle_price"]),
                        min_scale=opt_min_scale,
                        max_scale=opt_max_scale,
                        max_iter=10,
                        rel_tol=0.025,
                        progress_callback=_on_progress,
                    )

                    baseline_frontier_df = None
                    baseline_summary = None
                    if has_haircut_run:
                        if baseline_cache_hit:
                            baseline_frontier_df, baseline_summary = baseline_cache[baseline_cache_key]
                        else:
                            baseline_cfg = replace(opt_cfg, liquidity_haircut_pct=0.0)

                            def _on_baseline_progress(done_idx: int, total_items: int, label: str) -> None:
                                frac = min(max(done_idx / max(total_items, 1), 0.0), 1.0)
                                progress_bar.progress(
                                    0.52 + frac * 0.44,
                                    text=f"[2/2 · Baseline 0% đối chứng] {done_idx}/{total_items}: {label}",
                                )

                            baseline_frontier_df, _, baseline_summary = optimize_hierarchical_ltv_debt_ceiling(
                                price_paths=opt_price_paths,
                                config=baseline_cfg,
                                base_borrower_population=opt_base_pop,
                                ltv_values=tuple(opt_ltv_grid),
                                lt_values=tuple(opt_lt_grid),
                                lb_values=tuple(opt_lb_grid),
                                oracle_anchor_price=float(opt_oracle["oracle_price"]),
                                min_scale=opt_min_scale,
                                max_scale=opt_max_scale,
                                max_iter=10,
                                rel_tol=0.025,
                                progress_callback=_on_baseline_progress,
                            )
                            if len(baseline_cache) >= 16:
                                oldest_key = next(iter(baseline_cache))
                                baseline_cache.pop(oldest_key, None)
                            baseline_cache[baseline_cache_key] = (baseline_frontier_df, baseline_summary)
                    else:
                        if len(baseline_cache) >= 16:
                            oldest_key = next(iter(baseline_cache))
                            baseline_cache.pop(oldest_key, None)
                        baseline_cache[baseline_cache_key] = (frontier_df, opt_summary)

                    progress_bar.progress(0.98, text="Đang tổng hợp bảng rủi ro & độ nhạy (0 mô phỏng thêm)...")

                    unified_optimal_df = build_unified_ltv_results_table(
                        frontier_df,
                        opt_summary.get("optimal_scale_metrics_by_ltv", {}),
                        opt_cfg,
                    )
                    unified_min_scale_df = build_unified_ltv_results_table(
                        frontier_df,
                        opt_summary.get("min_scale_metrics_by_ltv", {}),
                        opt_cfg,
                    )

                    def _empty_decision_dict() -> dict:
                        return {
                            "status": "NO_FEASIBLE_LTV",
                            "optimal_ltv": None,
                            "next_ltv": None,
                            "next_ltv_violations": None,
                            "lowest_tested_ltv": None,
                            "lowest_tested_ltv_violations": None,
                            "at_grid_upper_bound": False,
                            "infeasible_ltv_below_optimal": [],
                        }

                    decision_optimal = (
                        select_optimal_ltv(unified_optimal_df)
                        if not unified_optimal_df.empty
                        else _empty_decision_dict()
                    )
                    decision_min_scale = (
                        select_optimal_ltv(unified_min_scale_df)
                        if not unified_min_scale_df.empty
                        else _empty_decision_dict()
                    )
                    min_scale_cand_df = opt_summary.get("min_scale_candidates_df", pd.DataFrame())
                    sens_source_df = (
                        min_scale_cand_df
                        if isinstance(min_scale_cand_df, pd.DataFrame) and not min_scale_cand_df.empty
                        else unified_min_scale_df
                    )
                    unified_sensitivity = (
                        comprehensive_risk_sensitivity(sens_source_df, opt_cfg)
                        if not sens_source_df.empty
                        else {
                            "liquidation": [],
                            "hf_breach": [],
                            "bad_debt": [],
                            "cvar_ratio": [],
                            "distress_joint": [],
                        }
                    )
                    progress_bar.empty()

                    st.session_state.optimizer_results = {
                        "frontier_df": frontier_df,
                        "candidates_df": candidates_df,
                        "summary": opt_summary,
                        "unified_optimal_df": unified_optimal_df,
                        "unified_min_scale_df": unified_min_scale_df,
                        "decision_optimal": decision_optimal,
                        "decision_min_scale": decision_min_scale,
                        "sensitivity": unified_sensitivity,
                        "snapshot": snapshot,
                        "config": opt_cfg,
                        "price_paths": opt_price_paths,
                        "base_pop": opt_base_pop,
                        "oracle_price": float(opt_oracle["oracle_price"]),
                        "min_scale": opt_min_scale,
                        "max_scale": opt_max_scale,
                        "baseline_frontier_df": baseline_frontier_df,
                        "baseline_summary": baseline_summary,
                        "baseline_cache_hit": bool(baseline_cache_hit),
                        "timestamp": datetime.now().astimezone().strftime("%d/%m/%Y %H:%M:%S"),
                    }
                except Exception as opt_err:
                    st.error(f"Không thể chạy tối ưu phân cấp: {opt_err}")
                    st.exception(opt_err)

_REQUIRED_OPT_KEYS = {
    "frontier_df",
    "candidates_df",
    "summary",
    "unified_optimal_df",
    "unified_min_scale_df",
    "decision_optimal",
    "decision_min_scale",
    "sensitivity",
    "snapshot",
    "config",
    "price_paths",
    "base_pop",
    "oracle_price",
    "min_scale",
    "max_scale",
    "timestamp",
}
_raw_opt_state = st.session_state.get("optimizer_results")
if not isinstance(_raw_opt_state, dict) or not _REQUIRED_OPT_KEYS.issubset(_raw_opt_state.keys()):
    if "optimizer_results" in st.session_state:
        st.session_state.pop("optimizer_results", None)
    if "market_snapshot" in st.session_state:
        snap = st.session_state.market_snapshot
        snap_ts = st.session_state.get("market_snapshot_timestamp", "—")
        demo_pill = (
            '<span class="opt-pill" style="border-color:#f59e0b;color:#fbbf24">'
            '<strong>⚠️ DỮ LIỆU DEMO OFFLINE (Không phải dữ liệu live)</strong></span>'
            if snap.get("is_offline_demo")
            else ""
        )
        st.markdown(
            '<div class="opt-pills" style="margin:.25rem 0 .85rem">'
            f"{demo_pill}"
            f'<span class="opt-pill">Snapshot On-chain: <strong>{snap_ts}</strong></span>'
            f'<span class="opt-pill">ETH Spot: <strong>${snap["market"]["binance_eth_price"]:,.0f}</strong></span>'
            f'<span class="opt-pill">Chainlink ETH/USD: <strong>${snap["chainlink"]["oracle_price"]:,.0f}</strong></span>'
            f'<span class="opt-pill">Uniswap V3 TVL: <strong>${snap["uniswap"]["liquidity_usd"]:,.0f}</strong></span>'
            "</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        f"""
        <div class="empty">
          <div class="eyebrow">SẴN SÀNG · UNIFIED {FIXED_N_SIMS:,}-PATH ENGINE</div>
          <h3 style="margin:.5rem 0">Bắt đầu phiên tối ưu phân cấp hợp nhất</h3>
          <p>Nhấn <b>▶ Chạy Tối ưu</b> ở thanh điều khiển phía trên để tải dữ liệu Binance, Chainlink, Uniswap V3
          và chạy một đường ống <strong>{FIXED_N_SIMS:,} quỹ đạo Monte Carlo (CRN)</strong> duy nhất (bước LTV 1%, Dynamic CF Aave V3)
          đồng bộ 100% số liệu trên cả 5 Tab
          (hoặc nhấn <b>🔄 Tải lại On-chain</b> để chỉ làm mới snapshot thị trường).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()
    raise SystemExit(0)

opt_state = st.session_state.optimizer_results
frontier_df = opt_state["frontier_df"]
candidates_df = opt_state["candidates_df"]
opt_summary = opt_state["summary"]
unified_optimal_df = opt_state["unified_optimal_df"]
unified_min_scale_df = opt_state["unified_min_scale_df"]
decision_optimal = opt_state["decision_optimal"]
decision_min_scale = opt_state["decision_min_scale"]
sens_dict = opt_state["sensitivity"]
opt_cfg_used = opt_state["config"]
snapshot = opt_state["snapshot"]
market_data = snapshot["market"]
oracle_data = snapshot["chainlink"]
dex_data = snapshot["uniswap"]
merton_params = snapshot["merton"]
timestamp = opt_state["timestamp"]
hi_ltv = opt_summary.get("highest_ltv")
max_cap = opt_summary.get("max_capacity")

feasible_count = int(unified_optimal_df["Feasible"].sum()) if not unified_optimal_df.empty else 0
optimal_ltv = decision_optimal.get("optimal_ltv")
optimal_ltv_min_scale = decision_min_scale.get("optimal_ltv")

# --- Unified Top Context Pill Strip Above Tabs ---
opt_ltv_label = f"{optimal_ltv:.0%}" if optimal_ltv is not None else "Không có"
max_cap_label = f"${max_cap['Debt Ceiling (USD)']:,.0f}" if max_cap is not None else "—"
offline_pill_html = (
    '<span class="opt-pill" style="border-color:#f59e0b;color:#fbbf24">'
    '<strong>⚠️ DỮ LIỆU DEMO OFFLINE (Không phải dữ liệu live)</strong></span>'
    if snapshot.get("is_offline_demo")
    else ""
)
haircut_pct_used = float(getattr(opt_cfg_used, "liquidity_haircut_pct", 0.0))
haircut_trig_used = float(getattr(opt_cfg_used, "liquidity_haircut_trigger_pct", 0.15))
crunch_rate_used = float(opt_summary.get("liquidity_crunch_rate", 0.0))
haircut_pill_html = (
    '<span class="opt-pill" style="border-color:#f59e0b;color:#fbbf24">'
    f'<strong>LP Haircut: -{haircut_pct_used:.0%} (ETH ≤ -{haircut_trig_used:.0%}) · Kích hoạt {crunch_rate_used:.1%} paths</strong></span>'
    if haircut_pct_used > 0.0
    else ""
)
st.markdown(
    '<div class="opt-pills" style="margin:.15rem 0 .85rem">'
    f"{offline_pill_html}"
    f"{haircut_pill_html}"
    f'<span class="opt-pill">ETH Spot: <strong>${market_data["binance_eth_price"]:,.0f}</strong></span>'
    f'<span class="opt-pill">Pool TVL: <strong>${dex_data["liquidity_usd"]:,.0f}</strong></span>'
    f'<span class="opt-pill">Optimal LTV*: <strong>{opt_ltv_label}</strong> ({feasible_count}/{len(unified_optimal_df)} đạt ngưỡng)</span>'
    f'<span class="opt-pill">Max Debt Ceiling*: <strong>{max_cap_label}</strong></span>'
    "</div>",
    unsafe_allow_html=True,
)

frontier_tab, op_table_tab, sensitivity_tab, table_tab, inputs_tab = st.tabs(
    [
        "📈 Đường biên (LTV, Debt Ceiling*)",
        "📋 Điểm Vận Hành & Bảng Đường biên",
        "🎯 Độ nhạy rủi ro",
        "📊 Bảng kết quả",
        "🔌 Dữ liệu đầu vào",
    ]
)

# ==============================================================================
# TAB 1: Hierarchical Optimizer — Macro & Micro Frontier
# ==============================================================================
with frontier_tab:
    st.subheader("Tối ưu Phân cấp · (LTV, Max Debt Ceiling*)")
    st.caption("Đường biên (LTV, Max Debt Ceiling*) với (LT*, LB*) tối ưu theo từng LTV và Bản đồ Pha Rủi ro 2D.")

    baseline_frontier_df = opt_state.get("baseline_frontier_df")
    baseline_summary = opt_state.get("baseline_summary")
    has_baseline_cmp = (
        haircut_pct_used > 0.0
        and isinstance(baseline_summary, dict)
        and isinstance(baseline_frontier_df, pd.DataFrame)
        and not baseline_frontier_df.empty
    )

    def _fmt_usd_delta(diff_usd: float, base_usd: float) -> tuple[str, str]:
        if abs(diff_usd) < 1.0:
            return "Không đổi vs Baseline", "off"
        sign = "-" if diff_usd < 0 else "+"
        pct_part = f" ({diff_usd / base_usd:+.1%})" if base_usd > 0.0 else ""
        return f"{sign}${abs(diff_usd):,.0f}{pct_part} vs Baseline", "normal"

    base_hi_ltv = baseline_summary.get("highest_ltv") if has_baseline_cmp else None
    base_max_cap = baseline_summary.get("max_capacity") if has_baseline_cmp else None

    k_c1, k_c2, k_c3, k_c4 = st.columns(4)
    with k_c1:
        ltv_cur_txt = f"{hi_ltv['LTV']:.0%}" if hi_ltv is not None else "Không có"
        if has_baseline_cmp:
            if hi_ltv is not None and base_hi_ltv is not None:
                d_ltv_pp = (float(hi_ltv["LTV"]) - float(base_hi_ltv["LTV"])) * 100.0
                if abs(d_ltv_pp) < 1e-6:
                    ltv_delta_txt, ltv_delta_col = f"Giữ nguyên vs Baseline {base_hi_ltv['LTV']:.0%}", "off"
                else:
                    ltv_delta_txt, ltv_delta_col = f"{d_ltv_pp:+.0f} đ% (Baseline {base_hi_ltv['LTV']:.0%})", "normal"
            elif hi_ltv is None and base_hi_ltv is not None:
                ltv_delta_txt, ltv_delta_col = f"-{base_hi_ltv['LTV']:.0%} · Mất khả thi (Baseline {base_hi_ltv['LTV']:.0%})", "normal"
            elif hi_ltv is not None:
                ltv_delta_txt, ltv_delta_col = "Baseline không khả thi", "normal"
            else:
                ltv_delta_txt, ltv_delta_col = "Baseline cũng không khả thi", "off"
        else:
            if hi_ltv is not None:
                ltv_delta_txt, ltv_delta_col = f"LT* {hi_ltv['LT*']:.0%} · LB* {hi_ltv['LB*']:.0%}", "off"
            else:
                ltv_delta_txt, ltv_delta_col = "Ngoài vùng khả thi", "off"
        st.metric("Optimal LTV* tối đa", ltv_cur_txt, delta=ltv_delta_txt, delta_color=ltv_delta_col)

    with k_c2:
        cur_max_dc = float(max_cap["Debt Ceiling (USD)"]) if max_cap is not None else 0.0
        if has_baseline_cmp:
            base_max_dc = float(base_max_cap["Debt Ceiling (USD)"]) if base_max_cap is not None else 0.0
            dc_delta_txt, dc_delta_col = (
                _fmt_usd_delta(cur_max_dc - base_max_dc, base_max_dc)
                if (max_cap is not None or base_max_cap is not None)
                else ("Cả hai không khả thi", "off")
            )
        else:
            dc_delta_txt = f"tại LTV {max_cap['LTV']:.0%}" if max_cap is not None else "—"
            dc_delta_col = "off"
        st.metric("Max Debt Ceiling* toàn lưới", f"${cur_max_dc:,.0f}", delta=dc_delta_txt, delta_color=dc_delta_col)

    with k_c3:
        if has_baseline_cmp:
            ref_ltv = (
                float(hi_ltv["LTV"])
                if hi_ltv is not None
                else (float(base_hi_ltv["LTV"]) if base_hi_ltv is not None else None)
            )
            if ref_ltv is not None:
                cur_ref_rows = frontier_df[np.isclose(frontier_df["LTV"].astype(float), ref_ltv)]
                base_ref_rows = baseline_frontier_df[np.isclose(baseline_frontier_df["LTV"].astype(float), ref_ltv)]
                cur_ref_dc = (
                    float(cur_ref_rows.iloc[0]["Debt Ceiling (USD)"])
                    if (not cur_ref_rows.empty and bool(cur_ref_rows.iloc[0]["Feasible"]))
                    else 0.0
                )
                base_ref_dc = (
                    float(base_ref_rows.iloc[0]["Debt Ceiling (USD)"])
                    if (not base_ref_rows.empty and bool(base_ref_rows.iloc[0]["Feasible"]))
                    else 0.0
                )
                ref_title = f"Debt Ceiling* tại LTV {ref_ltv:.0%}"
                ref_val_txt = f"${cur_ref_dc:,.0f}" if (hi_ltv is not None) else "INFEASIBLE"
                if cur_ref_dc > 0.0 or base_ref_dc > 0.0:
                    ref_delta_txt, ref_delta_col = _fmt_usd_delta(cur_ref_dc - base_ref_dc, base_ref_dc)
                else:
                    ref_delta_txt, ref_delta_col = "Không khả thi", "off"
            else:
                ref_title, ref_val_txt, ref_delta_txt, ref_delta_col = (
                    "Debt Ceiling* tại LTV*",
                    "$0",
                    "Không có LTV tham chiếu",
                    "off",
                )
            st.metric(ref_title, ref_val_txt, delta=ref_delta_txt, delta_color=ref_delta_col)
        else:
            st.metric(
                "Debt Ceiling* tại LTV*",
                f"${hi_ltv['Debt Ceiling (USD)']:,.0f}" if hi_ltv is not None else "$0",
                delta=(
                    f"Peak Slippage {hi_ltv['Peak Liquidation Slippage']:.2%}"
                    if hi_ltv is not None
                    else "—"
                ),
                delta_color="off",
            )

    with k_c4:
        if hi_ltv is not None:
            st.metric(
                "CVaR99 / Dư nợ",
                f"{hi_ltv['CVaR99/InitialDebt']:.2%}",
                delta=f"P(Bad Debt) {hi_ltv['P(Bad Debt)']:.2%}",
                delta_color="off",
            )
        else:
            base_feas_cnt = int(baseline_summary.get("feasible_ltv_count", 0)) if has_baseline_cmp else 0
            feas_delta = f"Baseline {base_feas_cnt} mốc khả thi" if has_baseline_cmp else "Không có LTV khả thi"
            st.metric(
                "LTV khả thi",
                f"0/{int(opt_summary['evaluated_ltv_count'])}",
                delta=feas_delta,
                delta_color="normal" if (has_baseline_cmp and base_feas_cnt > 0) else "off",
            )

    if has_baseline_cmp:
        if hi_ltv is not None and base_hi_ltv is not None and max_cap is not None and base_max_cap is not None:
            ltv_shift_txt = (
                f"giữ nguyên ở <strong>{hi_ltv['LTV']:.0%}</strong>"
                if np.isclose(float(hi_ltv["LTV"]), float(base_hi_ltv["LTV"]))
                else f"hạ từ <strong>{base_hi_ltv['LTV']:.0%} → {hi_ltv['LTV']:.0%}</strong>"
            )
            dc_diff_val = float(max_cap["Debt Ceiling (USD)"]) - float(base_max_cap["Debt Ceiling (USD)"])
            dc_pct_val = dc_diff_val / max(float(base_max_cap["Debt Ceiling (USD)"]), 1e-9)
            st.markdown(
                f'<div class="insight-note"><strong>Đối chứng LP Haircut (-{haircut_pct_used:.0%}, kích hoạt {crunch_rate_used:.1%} paths):</strong> '
                f'LTV* {ltv_shift_txt} · Max Debt Ceiling* <strong>{dc_diff_val:+,.0f} USD ({dc_pct_val:+.1%})</strong> vs. Baseline 0%.</div>',
                unsafe_allow_html=True,
            )
        elif hi_ltv is None and base_hi_ltv is not None and base_max_cap is not None:
            st.markdown(
                f'<div class="insight-note"><strong>Đối chứng LP Haircut (-{haircut_pct_used:.0%}, kích hoạt {crunch_rate_used:.1%} paths):</strong> '
                f'Đẩy toàn bộ lưới khỏi vùng khả thi (Baseline đạt LTV* <strong>{base_hi_ltv["LTV"]:.0%}</strong> · Max Debt Ceiling* <strong>${float(base_max_cap["Debt Ceiling (USD)"]):,.0f}</strong>).</div>',
                unsafe_allow_html=True,
            )
    elif opt_summary["status"] != "OPTIMAL_FOUND":
        st.warning("Chưa tìm thấy mức LTV khả thi trên lưới hiện tại — hãy hạ dải LTV hoặc bật Dynamic Close Factor.")

    st.markdown('<div style="height:.65rem"></div>', unsafe_allow_html=True)

    # --- Full-Width Vertically Stacked Charts: Đường biên (LTV, Max Debt Ceiling*) TOP → Bản đồ Pha Rủi ro 2D BOTTOM ---
    st.markdown('<p class="panel-head">Đường biên (LTV, Max Debt Ceiling*)</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="panel-sub">Mỗi cột LTV tự động mang cặp (LT*, LB*) cho Max Debt Ceiling lớn nhất thỏa 4 ràng buộc an toàn.</p>',
        unsafe_allow_html=True,
    )
    if not frontier_df.empty:
        bar_colors = [
            "#62e6bd" if bool(f) else "#334155" for f in frontier_df["Feasible"]
        ]
        bar_line_colors = [
            "#fbbf24"
            if (hi_ltv is not None and np.isclose(float(r["LTV"]), float(hi_ltv["LTV"])))
            else ("#62e6bd" if bool(r["Feasible"]) else "#475569")
            for _, r in frontier_df.iterrows()
        ]
        bar_line_widths = [
            2.5 if (hi_ltv is not None and np.isclose(float(r["LTV"]), float(hi_ltv["LTV"]))) else 0.8
            for _, r in frontier_df.iterrows()
        ]
        bar_labels = [
            f"LT* {r['LT*']:.0%}<br>LB* {r['LB*']:.0%}" if bool(r["Feasible"]) else "N/A"
            for _, r in frontier_df.iterrows()
        ]
        show_bar_labels = len(frontier_df) <= 12
        base_by_ltv = (
            {round(float(r["LTV"]), 6): r for _, r in baseline_frontier_df.iterrows()}
            if has_baseline_cmp
            else {}
        )
        frontier_hover = []
        for _, r in frontier_df.iterrows():
            ltv_k = round(float(r["LTV"]), 6)
            base_line = ""
            if has_baseline_cmp and ltv_k in base_by_ltv:
                br = base_by_ltv[ltv_k]
                b_dc = float(br["Debt Ceiling (USD)"])
                c_dc = float(r["Debt Ceiling (USD)"])
                diff_dc = c_dc - b_dc
                diff_pct_txt = f" ({diff_dc / b_dc:+.1%})" if b_dc > 0.0 else ""
                base_line = f"<br>Baseline (0% Haircut): ${b_dc:,.0f} · Δ {diff_dc:+,.0f} USD{diff_pct_txt}"
            frontier_hover.append(
                f"<b>LTV {r['LTV']:.0%} · LT* {r['LT*']:.0%} · LB* {r['LB*']:.0%}</b><br>"
                f"Max Debt Ceiling*: ${r['Debt Ceiling (USD)']:,.0f}{base_line}<br>"
                f"Scale: {r['Optimal Scale']:,.1f}x · Peak Slippage: {r['Peak Liquidation Slippage']:.2%}<br>"
                f"P(Bad Debt): {r['P(Bad Debt)']:.2%} · CVaR99/Debt: {r['CVaR99/InitialDebt']:.2%}<br>"
                f"Trạng thái: {r['Debt Ceiling Status']}"
            )

        fig_frontier = go.Figure()
        fig_frontier.add_trace(
            go.Bar(
                x=frontier_df["LTV"] * 100.0,
                y=frontier_df["Debt Ceiling (USD)"],
                name="Max Debt Ceiling* ($)",
                marker=dict(
                    color=bar_colors,
                    opacity=0.88,
                    line=dict(color=bar_line_colors, width=bar_line_widths),
                ),
                text=bar_labels if show_bar_labels else None,
                textposition="outside" if show_bar_labels else "none",
                textfont=dict(size=10, color="#cbd5e1"),
                yaxis="y",
                customdata=frontier_hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
        if has_baseline_cmp:
            base_ordered = baseline_frontier_df.sort_values("LTV").reset_index(drop=True)
            cur_by_ltv = {round(float(r["LTV"]), 6): r for _, r in frontier_df.iterrows()}
            base_hover = []
            for _, br in base_ordered.iterrows():
                ltv_k = round(float(br["LTV"]), 6)
                b_dc = float(br["Debt Ceiling (USD)"])
                cr = cur_by_ltv.get(ltv_k)
                c_dc = float(cr["Debt Ceiling (USD)"]) if cr is not None else 0.0
                diff_dc = c_dc - b_dc
                diff_pct_txt = f" ({diff_dc / b_dc:+.1%})" if b_dc > 0.0 else ""
                base_hover.append(
                    f"<b>Baseline 0% Haircut · LTV {br['LTV']:.0%}</b><br>"
                    f"Baseline Debt Ceiling*: ${b_dc:,.0f}<br>"
                    f"Sau Haircut (-{haircut_pct_used:.0%}): ${c_dc:,.0f}<br>"
                    f"Chênh lệch: {diff_dc:+,.0f} USD{diff_pct_txt}"
                )
            fig_frontier.add_trace(
                go.Scatter(
                    x=base_ordered["LTV"] * 100.0,
                    y=base_ordered["Debt Ceiling (USD)"],
                    name="Baseline Debt Ceiling* (0% Haircut)",
                    mode="lines+markers",
                    line=dict(color="#38bdf8", width=2.4, dash="dash"),
                    marker=dict(
                        color="#38bdf8",
                        size=7,
                        symbol="diamond-open",
                        line=dict(width=2, color="#38bdf8"),
                    ),
                    yaxis="y",
                    customdata=base_hover,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
            base_hi_ltv_line = baseline_summary.get("highest_ltv")
            if base_hi_ltv_line is not None and (
                hi_ltv is None or not np.isclose(float(base_hi_ltv_line["LTV"]), float(hi_ltv["LTV"]))
            ):
                fig_frontier.add_vline(
                    x=float(base_hi_ltv_line["LTV"]) * 100.0,
                    line_dash="dot",
                    line_color="#38bdf8",
                    line_width=2.0,
                    annotation_text=f"Baseline LTV* {base_hi_ltv_line['LTV']:.0%}",
                    annotation_position="top right",
                    annotation_font=dict(size=10, color="#38bdf8"),
                )
        fig_frontier.add_trace(
            go.Scatter(
                x=frontier_df["LTV"] * 100.0,
                y=frontier_df["Peak Liquidation Slippage"] * 100.0,
                name="Peak Slippage (%)",
                mode="lines+markers",
                line=dict(color="#f59e0b", width=2.4, dash="dash"),
                marker=dict(color="#f59e0b", size=8),
                yaxis="y2",
                hovertemplate="LTV: %{x:.0f}%<br>Peak Slippage: %{y:.2f}%<extra></extra>",
            )
        )
        fig_frontier.update_layout(**_plotly_dark_layout(height=440, margin_t=48))
        fig_frontier.update_layout(
            xaxis=dict(
                title="LTV (%)",
                gridcolor="rgba(35, 49, 73, 0.55)",
                ticksuffix="%",
            ),
            yaxis=dict(
                title="Max Debt Ceiling* ($)",
                gridcolor="rgba(35, 49, 73, 0.55)",
                zerolinecolor="#233149",
                tickprefix="$",
                rangemode="tozero",
            ),
            yaxis2=dict(
                title="Peak Slippage (%)",
                overlaying="y",
                side="right",
                showgrid=False,
                ticksuffix="%",
                rangemode="tozero",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.08,
                xanchor="left",
                x=0.0,
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig_frontier, use_container_width=True, key="chart_tab1_frontier")
        baseline_note_extra = (
            " Đường nét đứt màu xanh dương là mức <strong>Baseline (0% Haircut)</strong> — khoảng hở giữa đường này và đỉnh cột chính là phần hạn mức tín dụng bị mất do LP rút thanh khoản."
            if has_baseline_cmp
            else ""
        )
        st.markdown(
            f'<div class="insight-note"><strong>Cách đọc:</strong> Cột viền vàng là <strong>Optimal LTV tối đa</strong>. Khi LTV tăng, thanh lý kích hoạt sớm hơn khiến <strong>Max Debt Ceiling*</strong> bị nén lại để giữ trượt giá DEX nằm trong ngưỡng cho phép.{baseline_note_extra}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("Không có dữ liệu đường biên để hiển thị.")

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
    st.divider()

    st.markdown('<p class="panel-head">Bản đồ Pha Rủi ro 2D · (LTV × Quy mô Dư nợ)</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="panel-sub">Phân vùng Vùng Vận hành An toàn, Trần Thanh khoản DEX / Nợ xấu và Tường Biến động Giá trên mặt phẳng (LTV, Quy mô Vay) — ranh giới vàng là đường biên Max Debt Ceiling*.</p>',
        unsafe_allow_html=True,
    )
    if not frontier_df.empty:
        ordered_f = frontier_df.sort_values("LTV").reset_index(drop=True)
        ltv_pct_vals = ordered_f["LTV"].to_numpy(dtype=float) * 100.0
        max_dc_usd = float(ordered_f["Debt Ceiling (USD)"].max())
        y_max_usd = (
            max_dc_usd * 1.30
            if max_dc_usd > 0.0
            else max(float(opt_cfg_used.dex_liquidity_usd) * 0.25, 1_000_000.0)
        )
        n_y = 48
        y_grid_usd = np.linspace(0.0, y_max_usd, n_y)
        y_grid_m = y_grid_usd / 1e6

        def _classify_violation_regime(row) -> tuple[int, str]:
            raw_metrics = row.get("Violated Metrics") if hasattr(row, "get") else None
            if isinstance(raw_metrics, (tuple, list, set)) and len(raw_metrics) > 0:
                v_metrics = {str(x) for x in raw_metrics}
            else:
                bind_s = str(row.get("Binding Constraints", ""))
                v_metrics = {
                    name
                    for name in ("P(HF Breach)", "P(Liquidation)", "P(Bad Debt)", "CVaR99/InitialDebt")
                    if name in bind_s
                }
            has_price = bool(v_metrics & {"P(HF Breach)", "P(Liquidation)"})
            has_liq_bd = bool(v_metrics & {"P(Bad Debt)", "CVaR99/InitialDebt"})
            if has_price and has_liq_bd:
                return 3, "Vi phạm Kép (Giá + Nợ xấu/DEX)"
            if has_price:
                return 2, "Tường Biến động Giá (P(HF) / P(Liq) > 10%)"
            return 1, "Trần Thanh khoản DEX / Nợ xấu (P(BD) > 1% / CVaR99 > 2%)"

        n_x = len(ordered_f)
        z_matrix = np.zeros((n_y, n_x), dtype=float)
        hover_matrix = [["" for _ in range(n_x)] for _ in range(n_y)]
        codes_present = set()

        for j, (_, row) in enumerate(ordered_f.iterrows()):
            is_feas = bool(row["Feasible"])
            dc_usd = float(row["Debt Ceiling (USD)"])
            status_str = str(row.get("Debt Ceiling Status", ""))
            lt_star = float(row["LT*"])
            lb_star = float(row["LB*"])
            ltv_pct_j = float(row["LTV"]) * 100.0
            bind_txt = str(row.get("Binding Constraints", "") or "Chạm biên trên tìm kiếm")
            breach_code, breach_label = _classify_violation_regime(row)

            for i, debt_val in enumerate(y_grid_usd):
                debt_m = float(y_grid_m[i])
                if is_feas and debt_val <= dc_usd + 1e-6:
                    code = 0
                    phase_label = "Vùng Vận hành An toàn (≤ Max Debt Ceiling*)"
                    headroom_txt = f"Dư địa còn lại tới trần: ${max(dc_usd - debt_val, 0.0):,.0f}"
                elif is_feas and status_str == "AT_UPPER_BOUND":
                    code = 4
                    phase_label = "Ngoài biên trên tìm kiếm (> Max Scale)"
                    headroom_txt = "Giới hạn bởi tham số Max Scale đang đặt"
                else:
                    code = breach_code
                    phase_label = breach_label
                    headroom_txt = f"Ràng buộc chặn: {bind_txt}"

                z_matrix[i, j] = float(code)
                codes_present.add(code)
                hover_matrix[i][j] = (
                    f"<b>LTV {ltv_pct_j:.0f}% · Quy mô Vay ${debt_m:,.2f}M</b><br>"
                    f"Pha: <b>{phase_label}</b><br>"
                    f"Max Debt Ceiling*: ${dc_usd:,.0f} (LT* {lt_star:.0%} · LB* {lb_star:.0%})<br>"
                    f"{headroom_txt}"
                )

        phase_colorscale = [
            [0.00, "#103f38"], [0.20, "#103f38"],
            [0.20, "#541f2f"], [0.40, "#541f2f"],
            [0.40, "#523c15"], [0.60, "#523c15"],
            [0.60, "#3f1f54"], [0.80, "#3f1f54"],
            [0.80, "#1e293b"], [1.00, "#1e293b"],
        ]

        fig_phase = go.Figure()
        fig_phase.add_trace(
            go.Heatmap(
                x=ltv_pct_vals,
                y=y_grid_m,
                z=z_matrix,
                zmin=0.0,
                zmax=4.0,
                zsmooth=False,
                colorscale=phase_colorscale,
                showscale=False,
                xgap=1,
                customdata=hover_matrix,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

        # Discrete regime legend swatches
        regime_legends = [
            (0, "🟢 Vùng An toàn", "#103f38"),
            (1, "🔴 Trần Thanh khoản DEX / Nợ xấu", "#541f2f"),
            (2, "🟡 Tường Biến động Giá", "#523c15"),
            (3, "🟣 Vi phạm Kép (Giá + DEX)", "#3f1f54"),
            (4, "⚪ Ngoài biên tìm kiếm", "#1e293b"),
        ]
        for code, lbl, clr in regime_legends:
            if code in codes_present or code in (0, 1, 2):
                fig_phase.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        name=lbl,
                        marker=dict(
                            symbol="square",
                            size=11,
                            color=clr,
                            line=dict(color="#475569", width=1),
                        ),
                        hoverinfo="skip",
                    )
                )

        feas_df = ordered_f[ordered_f["Feasible"]]
        if not feas_df.empty:
            fig_phase.add_trace(
                go.Scatter(
                    x=feas_df["LTV"] * 100.0,
                    y=feas_df["Debt Ceiling (USD)"] / 1e6,
                    mode="lines+markers",
                    name="Đường biên Max Debt Ceiling*",
                    line=dict(color="#fbbf24", width=3.0),
                    marker=dict(color="#fbbf24", size=6),
                    hovertemplate=(
                        "<b>Đường biên Max Debt Ceiling*</b><br>"
                        "LTV %{x:.0f}% · Trần $%{y:,.2f}M<extra></extra>"
                    ),
                )
            )

        if hi_ltv is not None:
            fig_phase.add_trace(
                go.Scatter(
                    x=[float(hi_ltv["LTV"]) * 100.0],
                    y=[float(hi_ltv["Debt Ceiling (USD)"]) / 1e6],
                    mode="markers",
                    name=f"★ Optimal LTV ({hi_ltv['LTV']:.0%})",
                    marker=dict(
                        color="#fbbf24",
                        size=15,
                        symbol="star",
                        line=dict(color="#0a111d", width=1.5),
                    ),
                    hovertemplate=(
                        "<b>★ Optimal LTV tối đa</b><br>"
                        f"LTV {hi_ltv['LTV']:.0%} · LT* {hi_ltv['LT*']:.0%} · LB* {hi_ltv['LB*']:.0%}<br>"
                        "Max Debt Ceiling*: $%{y:,.2f}M<extra></extra>"
                    ),
                )
            )
            has_higher_infeasible = bool(
                (ordered_f["LTV"] > float(hi_ltv["LTV"]) + 1e-9).any()
                and (~ordered_f.loc[ordered_f["LTV"] > float(hi_ltv["LTV"]) + 1e-9, "Feasible"]).all()
            )
            if has_higher_infeasible:
                fig_phase.add_vline(
                    x=(float(hi_ltv["LTV"]) + 0.005) * 100.0,
                    line_dash="dash",
                    line_color="#f59e0b",
                    line_width=1.8,
                    annotation_text="Tường Biến động Giá",
                    annotation_position="top right",
                    annotation_font=dict(size=10, color="#fbbf24"),
                )

        if max_cap is not None and (
            hi_ltv is None or not np.isclose(float(max_cap["LTV"]), float(hi_ltv["LTV"]))
        ):
            fig_phase.add_trace(
                go.Scatter(
                    x=[float(max_cap["LTV"]) * 100.0],
                    y=[float(max_cap["Debt Ceiling (USD)"]) / 1e6],
                    mode="markers",
                    name=f"◆ Max Capacity (${max_cap['Debt Ceiling (USD)']/1e6:,.2f}M @ {max_cap['LTV']:.0%})",
                    marker=dict(
                        color="#38bdf8",
                        size=11,
                        symbol="diamond",
                        line=dict(color="#0a111d", width=1.4),
                    ),
                    hovertemplate=(
                        "<b>◆ Max Debt Ceiling* lớn nhất</b><br>"
                        f"LTV {max_cap['LTV']:.0%} · LT* {max_cap['LT*']:.0%} · LB* {max_cap['LB*']:.0%}<br>"
                        "Max Debt Ceiling*: $%{y:,.2f}M<extra></extra>"
                    ),
                )
            )

        fig_phase.update_layout(**_plotly_dark_layout(height=450, margin_t=56))
        fig_phase.update_layout(
            xaxis=dict(
                title="LTV (%)",
                ticksuffix="%",
                gridcolor="rgba(35, 49, 73, 0.35)",
            ),
            yaxis=dict(
                title="Quy mô Dư nợ ($M USD)",
                tickprefix="$",
                ticksuffix="M",
                rangemode="tozero",
                gridcolor="rgba(35, 49, 73, 0.35)",
                zerolinecolor="#233149",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.05,
                xanchor="left",
                x=0.0,
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig_phase, use_container_width=True, key="chart_tab1_phase_map")
        st.markdown(
            '<div class="insight-note"><strong>Hai bức tường vật lý của DeFi Lending:</strong> '
            '<strong>Tường đứng bên phải</strong> do biến động giá ETH &amp; độ trễ oracle vượt ngưỡng <code>P(HF)/P(Liq) &lt;= 10%</code> (muốn nới phải giảm LTV hoặc tăng bộ đệm <code>LT</code>); '
            '<strong>Trần cong phía trên</strong> do trượt giá thanh khoản đa-tick Uniswap V3 (<code>QuoterV2</code>) vượt <code>P(Bad Debt) &lt;= 1%</code> / <code>CVaR99 &lt;= 2%</code> (muốn mở rộng phải tăng độ sâu DEX).</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("Không có dữ liệu pha rủi ro để hiển thị.")

# ==============================================================================
# TAB 2: Operating Points, Normalized Comparison Chart & Frontier Tables
# ==============================================================================
with op_table_tab:
    # 1. Two Side-by-Side Operating-Point Cards
    hl_c1, hl_c2 = st.columns(2, gap="medium")
    highlight_cards = [
        (
            "🎯 LTV Tối đa khả thi — Ưu tiên đòn bẩy",
            hi_ltv,
            "Mức LTV cao nhất thỏa 4 ràng buộc an toàn, đi kèm cặp (LT*, LB*) tối đa hóa Debt Ceiling.",
            True,
        ),
        (
            "🏦 Max Debt Ceiling* lớn nhất — Ưu tiên quy mô",
            max_cap,
            "Điểm trên đường biên đạt hạn mức vay USD cao nhất theo độ sâu thanh khoản DEX hiện tại.",
            False,
        ),
    ]
    for col, (title, item, desc, is_featured) in zip((hl_c1, hl_c2), highlight_cards):
        with col:
            card_cls = "arch-card arch-card--featured" if is_featured else "arch-card"
            if item is not None:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                      <div class="arch-title">{title}</div>
                      <div class="arch-bundle">LTV {item['LTV']:.0%} · LT* {item['LT*']:.0%} · LB* {item['LB*']:.0%}</div>
                      <div class="note" style="margin-top:.2rem">Tại trần Max Debt Ceiling* · Scale {item['Optimal Scale']:,.1f}x</div>
                      <div class="arch-grid">
                        <div>
                          <div class="arch-k">Max Debt Ceiling*</div>
                          <div class="arch-v">${item['Debt Ceiling (USD)']:,.0f}</div>
                        </div>
                        <div>
                          <div class="arch-k">Peak Slippage</div>
                          <div class="arch-v">{item['Peak Liquidation Slippage']:.2%}</div>
                        </div>
                        <div>
                          <div class="arch-k">P(Bad Debt)</div>
                          <div class="arch-v">{item['P(Bad Debt)']:.2%}</div>
                        </div>
                        <div>
                          <div class="arch-k">CVaR99 / Dư nợ</div>
                          <div class="arch-v">{item['CVaR99/InitialDebt']:.2%}</div>
                        </div>
                      </div>
                      <p class="arch-desc">{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                      <div class="arch-title">{title}</div>
                      <div class="arch-bundle" style="color:var(--muted)">—</div>
                      <p class="arch-desc" style="margin-top:.75rem">Không có điểm khả thi trên lưới hiện tại.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 2. Normalized 0-100% Grouped Horizontal Bar Comparison Chart (inside collapsible expander)
    if hi_ltv is not None and max_cap is not None:
        st.markdown('<div style="height:.5rem"></div>', unsafe_allow_html=True)
        if np.isclose(float(hi_ltv["LTV"]), float(max_cap["LTV"])):
            st.markdown(
                (
                    '<div class="insight-note"><strong>Điểm hội tụ không đánh đổi:</strong> '
                    f'Cả hai mục tiêu hội tụ tại <strong>LTV {hi_ltv["LTV"]:.0%} · LT* {hi_ltv["LT*"]:.0%} · LB* {hi_ltv["LB*"]:.0%}</strong> '
                    f'(Max Debt Ceiling* <strong>${hi_ltv["Debt Ceiling (USD)"]:,.0f}</strong>).</div>'
                ),
                unsafe_allow_html=True,
            )
        else:
            ltv_drop_pp = (float(hi_ltv["LTV"]) - float(max_cap["LTV"])) * 100.0
            cap_gain_usd = float(max_cap["Debt Ceiling (USD)"]) - float(hi_ltv["Debt Ceiling (USD)"])
            cap_gain_pct = (
                (cap_gain_usd / float(hi_ltv["Debt Ceiling (USD)"])) * 100.0
                if float(hi_ltv["Debt Ceiling (USD)"]) > 1e-12
                else 0.0
            )
            cvar_delta_pp = (
                float(max_cap["CVaR99/InitialDebt"]) - float(hi_ltv["CVaR99/InitialDebt"])
            ) * 100.0
            st.markdown(
                (
                    '<div class="insight-note"><strong>Đánh đổi Đòn bẩy vs. Quy mô:</strong> '
                    f'Giảm <strong>{ltv_drop_pp:.1f} đ% LTV</strong> ({hi_ltv["LTV"]:.0%} → {max_cap["LTV"]:.0%}) '
                    f'mở rộng trần vay thêm <strong>+${cap_gain_usd:,.0f} ({cap_gain_pct:+.1f}%)</strong> '
                    f'(CVaR99/Dư nợ {cvar_delta_pp:+.2f} đ%).</div>'
                ),
                unsafe_allow_html=True,
            )

        with st.expander("📊 Xem biểu đồ so sánh chuẩn hóa 2 điểm vận hành", expanded=False):
            op_metrics = [
                ("LTV (%)", "LTV", lambda v: f"{v:.0%}"),
                ("Max Debt Ceiling* ($)", "Debt Ceiling (USD)", lambda v: f"${v:,.0f}"),
                ("Peak Slippage (%)", "Peak Liquidation Slippage", lambda v: f"{v:.2%}"),
                ("P(Bad Debt) (%)", "P(Bad Debt)", lambda v: f"{v:.2%}"),
                ("CVaR99 / Dư nợ (%)", "CVaR99/InitialDebt", lambda v: f"{v:.2%}"),
            ]
            y_labels = [m[0] for m in op_metrics]
            hi_norm_vals, cap_norm_vals = [], []
            hi_raw_texts, cap_raw_texts = [], []
            for _, col_key, fmt_fn in op_metrics:
                v_hi = float(hi_ltv[col_key])
                v_cap = float(max_cap[col_key])
                denom = max(abs(v_hi), abs(v_cap))
                if denom <= 1e-12:
                    hi_norm_vals.append(0.0)
                    cap_norm_vals.append(0.0)
                else:
                    hi_norm_vals.append((v_hi / denom) * 100.0)
                    cap_norm_vals.append((v_cap / denom) * 100.0)
                hi_raw_texts.append(fmt_fn(v_hi))
                cap_raw_texts.append(fmt_fn(v_cap))

            fig_op_cmp = go.Figure()
            fig_op_cmp.add_trace(
                go.Bar(
                    y=y_labels,
                    x=hi_norm_vals,
                    orientation="h",
                    name="🎯 LTV Tối đa khả thi",
                    marker=dict(color="#62e6bd", opacity=0.9),
                    text=hi_raw_texts,
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color="#e8eef8"),
                    customdata=hi_raw_texts,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "🎯 LTV Tối đa khả thi: <b>%{customdata}</b><br>"
                        "Tỷ lệ so với đỉnh cặp: %{x:.1f}%<extra></extra>"
                    ),
                )
            )
            fig_op_cmp.add_trace(
                go.Bar(
                    y=y_labels,
                    x=cap_norm_vals,
                    orientation="h",
                    name="🏦 Max Debt Ceiling* lớn nhất",
                    marker=dict(color="#38bdf8", opacity=0.9),
                    text=cap_raw_texts,
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color="#e8eef8"),
                    customdata=cap_raw_texts,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "🏦 Max Debt Ceiling* lớn nhất: <b>%{customdata}</b><br>"
                        "Tỷ lệ so với đỉnh cặp: %{x:.1f}%<extra></extra>"
                    ),
                )
            )
            fig_op_cmp.update_layout(**_plotly_dark_layout(height=340, margin_t=42))
            fig_op_cmp.update_layout(
                barmode="group",
                bargap=0.26,
                bargroupgap=0.10,
                xaxis=dict(
                    title="Tỷ lệ so với mức cao nhất trong cặp (%)",
                    range=[0, 124],
                    ticksuffix="%",
                    gridcolor="rgba(35, 49, 73, 0.55)",
                    zerolinecolor="#233149",
                ),
                yaxis=dict(
                    autorange="reversed",
                    showgrid=False,
                ),
            )
            st.plotly_chart(fig_op_cmp, use_container_width=True, key="chart_tab2_op_cmp")

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    # 3. Frontier / All-Candidates Table Switch + CSV Export
    tb_c1, tb_c2 = st.columns([2.6, 1.0])
    with tb_c1:
        table_mode = st.radio(
            "Chế độ bảng",
            options=["Đường biên (LTV, LT*, LB*)", "Toàn bộ cặp (LTV, LT, LB) đã thử"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key="hier_table_mode",
        )
    with tb_c2:
        export_df = frontier_df if table_mode == "Đường biên (LTV, LT*, LB*)" else candidates_df
        if not export_df.empty:
            st.download_button(
                "⬇ Tải CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="ltv-debt-ceiling-frontier.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_frontier_csv",
            )

    if table_mode == "Đường biên (LTV, LT*, LB*)":
        show_cols = [
            "LTV",
            "LT*",
            "LB*",
            "Debt Ceiling (USD)",
            "Peak Liquidation Slippage",
            "P(Bad Debt)",
            "CVaR99/InitialDebt",
            "Feasible",
        ]
        active_df = frontier_df
    else:
        show_cols = [
            "LTV",
            "LT",
            "LB",
            "Debt Ceiling (USD)",
            "Peak Liquidation Slippage",
            "P(Bad Debt)",
            "CVaR99/InitialDebt",
            "Feasible",
        ]
        active_df = candidates_df

    if not active_df.empty:
        valid_show_cols = [c for c in show_cols if c in active_df.columns]
        st.dataframe(
            active_df[valid_show_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "LTV": st.column_config.NumberColumn("LTV", format="percent"),
                "LT*": st.column_config.NumberColumn("LT*", format="percent"),
                "LB*": st.column_config.NumberColumn("LB*", format="percent"),
                "LT": st.column_config.NumberColumn("LT", format="percent"),
                "LB": st.column_config.NumberColumn("LB", format="percent"),
                "Debt Ceiling (USD)": st.column_config.NumberColumn("Max Debt Ceiling* ($)", format="$%.0f"),
                "Optimal Scale": st.column_config.NumberColumn("Scale", format="%.1fx"),
                "Peak Liquidation Slippage": st.column_config.NumberColumn("Peak Slippage", format="percent"),
                "P(Bad Debt)": st.column_config.NumberColumn("P(Bad Debt)", format="percent"),
                "CVaR99/InitialDebt": st.column_config.NumberColumn("CVaR99/Debt", format="percent"),
                "Feasible": st.column_config.CheckboxColumn("Khả thi"),
            },
        )
    else:
        st.caption("Không có dữ liệu bảng để hiển thị.")

# ==============================================================================
# TAB 3: Independent & Synchronized Risk Sensitivity (Ceteris Paribus at Fixed min_scale)
# ==============================================================================
with sensitivity_tab:
    st.subheader("Phân tích độ nhạy các ngưỡng rủi ro")
    st.caption(
        f"Quét khẩu vị rủi ro tại min_scale = {opt_state['min_scale']:,.1f}x và tự động tái chọn (LT*, LB*) tối ưu trên toàn lưới (0 mô phỏng thêm)."
    )

    joint_sens = sens_dict.get("distress_joint", [])
    liq_sens = sens_dict.get("liquidation", [])
    hf_sens = sens_dict.get("hf_breach", [])
    bd_sens = sens_dict.get("bad_debt", [])
    cvar_sens = sens_dict.get("cvar_ratio", [])

    curr_opt = optimal_ltv_min_scale
    summary_series = joint_sens or liq_sens
    joint_feasible = [item["optimal_ltv"] for item in summary_series if item["optimal_ltv"] is not None]
    highest_joint_opt = max(joint_feasible) if joint_feasible else None

    def _extract_short_bottleneck(viol_str: str | None) -> str:
        if not viol_str:
            return "—"
        names = [
            n
            for n in ("P(HF Breach)", "P(Liquidation)", "P(Bad Debt)", "CVaR99/InitialDebt")
            if n in viol_str
        ]
        return " · ".join(names) if names else viol_str

    if decision_min_scale.get("next_ltv_violations"):
        bottleneck_txt = _extract_short_bottleneck(decision_min_scale.get("next_ltv_violations"))
        bottleneck_delta = f"Chặn LTV {decision_min_scale['next_ltv']:.0%}"
    elif decision_min_scale.get("at_grid_upper_bound"):
        bottleneck_txt = "Chạm biên max_ltv"
        bottleneck_delta = "Đỉnh lưới hiện tại"
    elif decision_min_scale.get("lowest_tested_ltv_violations"):
        bottleneck_txt = _extract_short_bottleneck(decision_min_scale.get("lowest_tested_ltv_violations"))
        bottleneck_delta = f"Chặn ngay từ {decision_min_scale['lowest_tested_ltv']:.0%}"
    else:
        bottleneck_txt = "—"
        bottleneck_delta = None

    p1, p2, p3 = st.columns(3)
    with p1:
        st.metric(
            f"Optimal LTV hiện tại (min_scale {opt_state['min_scale']:,.1f}x)",
            f"{curr_opt:.0%}" if curr_opt is not None else "Không có",
        )
    with p2:
        if highest_joint_opt is not None:
            delta_str = (
                f"{(highest_joint_opt - curr_opt) * 100:+.1f} điểm %"
                if curr_opt is not None
                else "Khả thi khi nới ngưỡng"
            )
            st.metric(
                "Optimal LTV khi nới P(HF)=P(Liq) tới 20%",
                f"{highest_joint_opt:.0%}",
                delta=delta_str,
            )
        else:
            st.metric(
                "Optimal LTV khi nới P(HF)=P(Liq) tới 20%",
                "Không có LTV khả thi",
            )
    with p3:
        st.metric("Nút thắt hiện tại (Binding)", bottleneck_txt, delta=bottleneck_delta)

    st.divider()

    def _render_sens_table(items, limit_name):
        records = []
        for it in items:
            if it["optimal_ltv"] is not None:
                opt_str = f"{it['optimal_ltv']:.0%}"
                lt_lb_str = (
                    f"{it['optimal_lt']:.0%} / {it['optimal_lb']:.0%}"
                    if (it.get("optimal_lt") is not None and it.get("optimal_lb") is not None)
                    else "—"
                )
                reason_str = it["next_ltv_violations"] or "Đạt biên max_ltv"
            else:
                opt_str = "Không khả thi"
                lt_lb_str = "—"
                reason_str = it.get("lowest_tested_ltv_violations") or "Vi phạm ở mọi LTV"

            records.append({
                f"Ngưỡng {limit_name}": f"{it['limit']:.1%}",
                "Optimal LTV": opt_str,
                "LT* / LB*": lt_lb_str,
                "Lý do chặn": reason_str,
            })
        return pd.DataFrame(records)

    def _render_sens_plotly(
        items,
        x_title: str,
        line_color: str,
        trace_name: str,
        current_limit: float | None = None,
        chart_height: int = 260,
    ):
        pts = [
            (float(it["limit"]) * 100.0, float(it["optimal_ltv"]) * 100.0)
            for it in items
            if it["optimal_ltv"] is not None
        ]
        if not pts:
            st.info("Không có mức LTV khả thi trên bất kỳ ngưỡng nào trong dải quét hiện tại.")
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=trace_name,
                line=dict(color=line_color, width=2.4),
                marker=dict(color=line_color, size=8),
                hovertemplate=f"{x_title}: %{{x:.1f}}%<br>Optimal LTV: %{{y:.0f}}%<extra></extra>",
            )
        )
        if curr_opt is not None:
            fig_s.add_hline(
                y=float(curr_opt) * 100.0,
                line_dash="dash",
                line_color="#94a3b8",
                line_width=1.2,
                annotation_text=f"Hiện tại {curr_opt:.0%}",
                annotation_position="top left",
                annotation_font=dict(size=10, color="#94a3b8"),
            )
        if current_limit is not None:
            fig_s.add_vline(
                x=float(current_limit) * 100.0,
                line_dash="dot",
                line_color="#64748b",
                line_width=1.2,
                annotation_text=f"Ngưỡng gốc {current_limit:.1%}",
                annotation_position="bottom right",
                annotation_font=dict(size=10, color="#94a3b8"),
            )
        y_layout = dict(
            title="Optimal LTV (%)",
            ticksuffix="%",
            gridcolor="rgba(35, 49, 73, 0.55)",
            zerolinecolor="#233149",
        )
        if max(ys) - min(ys) < 2.0:
            y_layout["range"] = [max(0.0, min(ys) - 4.0), min(100.0, max(ys) + 4.0)]

        fig_s.update_layout(**_plotly_dark_layout(height=chart_height, margin_t=28))
        fig_s.update_layout(
            showlegend=False,
            xaxis=dict(
                title=x_title,
                ticksuffix="%",
                gridcolor="rgba(35, 49, 73, 0.55)",
            ),
            yaxis=y_layout,
        )
        st.plotly_chart(fig_s, use_container_width=True, key=f"chart_tab4_sens_{trace_name}")

    st.markdown("#### Độ nhạy đồng bộ Tần suất Thanh lý · P(HF Breach) = P(Liquidation)")
    st.caption("Thay đổi đồng thời cả hai ngưỡng (giữ nguyên P(Bad Debt) ≤ 1% và CVaR99/Debt ≤ 2%) để thấy đường đánh đổi LTV.")
    if joint_sens:
        j_col_chart, j_col_tbl = st.columns([1.2, 1.0], gap="medium")
        with j_col_chart:
            _render_sens_plotly(
                joint_sens,
                "Giới hạn đồng bộ P(HF) = P(Liq) (%)",
                "#a78bfa",
                "Độ nhạy đồng bộ P(HF)=P(Liq)",
                current_limit=opt_cfg_used.max_liquidation_probability,
                chart_height=310,
            )
        with j_col_tbl:
            st.dataframe(_render_sens_table(joint_sens, "P(HF)=P(Liq)"), use_container_width=True, hide_index=True)

    with st.expander("🔍 Chi tiết 4 chiều ceteris paribus độc lập (P(Liq), P(HF), P(Bad Debt), CVaR99)", expanded=False):
        ind_panels = [
            ("1. Theo P(Liquidation)", liq_sens, "P(Liquidation)", "Giới hạn P(Liq) (%)", "#f59e0b", "Độ nhạy P(Liq)", opt_cfg_used.max_liquidation_probability),
            ("2. Theo P(HF Breach)", hf_sens, "P(HF Breach)", "Giới hạn P(HF) (%)", "#38bdf8", "Độ nhạy P(HF)", opt_cfg_used.max_hf_breach_probability),
            ("3. Theo P(Bad Debt)", bd_sens, "P(Bad Debt)", "Giới hạn P(Bad Debt) (%)", "#f43f5e", "Độ nhạy P(BD)", opt_cfg_used.max_bad_debt_probability),
            ("4. Theo CVaR99 / Dư nợ", cvar_sens, "CVaR99 Ratio", "Giới hạn CVaR99/Debt (%)", "#62e6bd", "Độ nhạy CVaR99", opt_cfg_used.max_cvar_ratio),
        ]
        for row_start in range(0, len(ind_panels), 2):
            row_cols = st.columns(2, gap="medium")
            for col_box, (p_title, p_items, lim_name, x_lbl, color_hex, t_name, cur_lim) in zip(
                row_cols, ind_panels[row_start : row_start + 2]
            ):
                with col_box:
                    st.markdown(f"**{p_title}**")
                    if p_items:
                        _render_sens_plotly(
                            p_items,
                            x_lbl,
                            color_hex,
                            t_name,
                            current_limit=cur_lim,
                            chart_height=240,
                        )
                        st.dataframe(_render_sens_table(p_items, lim_name), use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="insight-note" style="margin-top:.55rem">'
            '<strong>Lưu ý tại min_scale:</strong> Ở quy mô nhỏ (trượt giá thấp), <code>P(Bad Debt)</code> và <code>CVaR99/Debt</code> '
            'hiếm khi chạm ngưỡng trước <code>P(HF Breach) &lt;= 10%</code>; ở quy mô vận hành lớn (Tab 1), hai giới hạn này quyết định trực tiếp <strong>Max Debt Ceiling*</strong>.'
            "</div>",
            unsafe_allow_html=True,
        )

# ==============================================================================
# TAB 4: Unified Results — 2-Mode Scale Switch, KPIs, Plotly & Bootstrap CI95
# ==============================================================================
with table_tab:
    tab5_scale_mode = st.radio(
        "Chế độ quy mô đánh giá",
        options=[
            "Tại trần Max Debt Ceiling* (Optimal Scale)",
            "Tại quy mô cơ sở (min_scale)",
        ],
        index=0,
        horizontal=True,
        key="tab5_scale_mode",
        help="Mặc định dùng Optimal Scale khớp 100% với Tab 1–2; chọn min_scale để khớp với Tab 3 Độ nhạy.",
    )
    use_optimal_scale_view = tab5_scale_mode.startswith("Tại trần Max Debt Ceiling*")
    view_df = unified_optimal_df if use_optimal_scale_view else unified_min_scale_df
    current_decision = decision_optimal if use_optimal_scale_view else decision_min_scale
    active_optimal_ltv = current_decision.get("optimal_ltv")
    active_feasible_count = int(view_df["Feasible"].sum()) if not view_df.empty else 0
    optimal_row = (
        view_df[np.isclose(view_df["LTV"], active_optimal_ltv)].iloc[0]
        if (active_optimal_ltv is not None and not view_df.empty)
        else None
    )
    active_scale_desc = (
        "Optimal Scale (tại trần Max Debt Ceiling*)"
        if use_optimal_scale_view
        else f"min_scale = {opt_state['min_scale']:,.1f}x"
    )

    st.subheader(
        f"Bảng kết quả Hợp nhất tại APR {opt_cfg_used.borrow_apr:.0%} "
        f"({active_scale_desc} · {opt_cfg_used.n_sims:,} paths)"
    )

    # 1. Four Unified KPI Metrics
    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.metric(
            f"Optimal LTV ({'Optimal Scale' if use_optimal_scale_view else 'min_scale'})",
            f"{active_optimal_ltv:.0%}" if active_optimal_ltv is not None else "Không có",
            delta=(
                f"LT* {optimal_row['LT*']:.0%} · LB* {optimal_row['LB*']:.0%}"
                if optimal_row is not None
                else None
            ),
        )
    with metric_cols[1]:
        st.metric(
            "P(Bad Debt) tại tối ưu",
            f"{optimal_row['P(Bad Debt)']:.2%}" if optimal_row is not None else "—",
            help=(
                f"Xác suất phát sinh nợ xấu ({active_scale_desc}). Wilson 95% CI: "
                f"{optimal_row['P(Bad Debt) CI95 Low']:.2%}–{optimal_row['P(Bad Debt) CI95 High']:.2%}."
            ) if optimal_row is not None else "Xác suất phát sinh nợ xấu tại mức LTV tối ưu.",
        )
    with metric_cols[2]:
        st.metric(
            f"CVaR99 / Dư nợ ({'Optimal Scale' if use_optimal_scale_view else 'min_scale'})",
            f"{optimal_row['CVaR99/InitialDebt']:.2%}" if optimal_row is not None else "—",
            help=(
                f"Bootstrap 95% CI (500 lần tái lấy mẫu): "
                f"[{optimal_row['CVaR99/InitialDebt CI95 Low']:.2%}, {optimal_row['CVaR99/InitialDebt CI95 High']:.2%}]."
            ) if optimal_row is not None else "Tỷ lệ tổn thất đuôi 1% xấu nhất trên dư nợ ban đầu.",
        )
    with metric_cols[3]:
        st.metric("LTV đạt ngưỡng", f"{active_feasible_count} / {len(view_df)}")

    # Compact Governance Decision Insight Note
    ordered_view = view_df.sort_values("LTV") if not view_df.empty else view_df
    if optimal_row is not None:
        next_rows = ordered_view[ordered_view["LTV"] > active_optimal_ltv + 1e-9]
        if not next_rows.empty:
            nxt = next_rows.iloc[0]
            block_txt = f"Chặn ở LTV {nxt['LTV']:.0%}: <strong>{nxt['Violated Constraints']}</strong>."
        else:
            block_txt = "Đạt biên trên <code>max_ltv</code>."
        decision_html = (
            f"<strong>Tóm tắt tối ưu ({opt_cfg_used.borrow_apr:.0%} APR):</strong> "
            f"LTV* <strong>{active_optimal_ltv:.0%}</strong> "
            f"(LT* {optimal_row['LT*']:.0%} · LB* {optimal_row['LB*']:.0%} · Max Debt Ceiling* ${optimal_row['Max Debt Ceiling* ($)']:,.0f}). {block_txt}"
        )
    elif not ordered_view.empty:
        lowest = ordered_view.iloc[0]
        decision_html = (
            f"<strong>Không có LTV khả thi ({active_scale_desc}):</strong> "
            f"Mức thấp nhất ({lowest['LTV']:.0%}) vi phạm <strong>{lowest['Violated Constraints']}</strong>."
        )
    else:
        decision_html = "<strong>Không có dữ liệu kết quả</strong> cho cấu hình hiện tại."

    if current_decision.get("infeasible_ltv_below_optimal"):
        lows = ", ".join(f"{x:.0%}" for x in current_decision["infeasible_ltv_below_optimal"])
        decision_html += (
            f" <span style=\"color:#f59e0b\"><strong>Cảnh báo:</strong> "
            f"Có mức LTV không khả thi dưới tối ưu ({lows}).</span>"
        )
    st.markdown(f'<div class="insight-note">{decision_html}</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    # 2. Side-by-Side Dark-Theme Plotly Visual Summary
    if not ordered_view.empty:
        ltv_pct_x = ordered_view["LTV"] * 100.0
        p_c1, p_c2 = st.columns(2, gap="medium")

        with p_c1:
            st.markdown('<p class="panel-head">Xác suất Rủi ro theo LTV (%)</p>', unsafe_allow_html=True)
            fig_base_prob = go.Figure()
            fig_base_prob.add_trace(
                go.Scatter(
                    x=ltv_pct_x,
                    y=ordered_view["P(HF Breach)"] * 100.0,
                    mode="lines+markers",
                    name="P(HF Breach)",
                    line=dict(color="#38bdf8", width=2.2),
                    marker=dict(color="#38bdf8", size=6),
                    hovertemplate="LTV %{x:.0f}%<br>P(HF Breach): %{y:.2f}%<extra></extra>",
                )
            )
            fig_base_prob.add_trace(
                go.Scatter(
                    x=ltv_pct_x,
                    y=ordered_view["P(Liquidation)"] * 100.0,
                    mode="lines+markers",
                    name="P(Liquidation)",
                    line=dict(color="#f59e0b", width=2.2),
                    marker=dict(color="#f59e0b", size=6),
                    hovertemplate="LTV %{x:.0f}%<br>P(Liquidation): %{y:.2f}%<extra></extra>",
                )
            )
            fig_base_prob.add_trace(
                go.Scatter(
                    x=ltv_pct_x,
                    y=ordered_view["P(Bad Debt)"] * 100.0,
                    mode="lines+markers",
                    name="P(Bad Debt)",
                    line=dict(color="#f43f5e", width=2.2),
                    marker=dict(color="#f43f5e", size=6),
                    hovertemplate="LTV %{x:.0f}%<br>P(Bad Debt): %{y:.2f}%<extra></extra>",
                )
            )
            fig_base_prob.add_hline(
                y=opt_cfg_used.max_liquidation_probability * 100.0,
                line_dash="dash",
                line_color="#f59e0b",
                line_width=1.4,
                annotation_text=f"Ngưỡng P(Liq) {opt_cfg_used.max_liquidation_probability:.1%}",
                annotation_position="top left",
                annotation_font=dict(size=10, color="#f59e0b"),
            )
            fig_base_prob.add_hline(
                y=opt_cfg_used.max_bad_debt_probability * 100.0,
                line_dash="dash",
                line_color="#f43f5e",
                line_width=1.4,
                annotation_text=f"Ngưỡng P(BD) {opt_cfg_used.max_bad_debt_probability:.1%}",
                annotation_position="top right",
                annotation_font=dict(size=10, color="#f43f5e"),
            )
            if (
                opt_cfg_used.max_hf_breach_probability is not None
                and not np.isclose(opt_cfg_used.max_hf_breach_probability, opt_cfg_used.max_liquidation_probability)
            ):
                fig_base_prob.add_hline(
                    y=opt_cfg_used.max_hf_breach_probability * 100.0,
                    line_dash="dot",
                    line_color="#38bdf8",
                    line_width=1.4,
                    annotation_text=f"Ngưỡng P(HF) {opt_cfg_used.max_hf_breach_probability:.1%}",
                    annotation_position="bottom left",
                    annotation_font=dict(size=10, color="#38bdf8"),
                )
            if active_optimal_ltv is not None:
                fig_base_prob.add_vline(
                    x=active_optimal_ltv * 100.0,
                    line_dash="dash",
                    line_color="#62e6bd",
                    line_width=1.8,
                    annotation_text=f"LTV* {active_optimal_ltv:.0%}",
                    annotation_position="top",
                    annotation_font=dict(size=10, color="#62e6bd"),
                )
            fig_base_prob.update_layout(**_plotly_dark_layout(height=350, margin_t=44))
            fig_base_prob.update_layout(
                xaxis=dict(
                    title="LTV (%)",
                    ticksuffix="%",
                    gridcolor="rgba(35, 49, 73, 0.55)",
                ),
                yaxis=dict(
                    title="Xác suất (%)",
                    ticksuffix="%",
                    rangemode="tozero",
                    gridcolor="rgba(35, 49, 73, 0.55)",
                    zerolinecolor="#233149",
                ),
            )
            st.plotly_chart(fig_base_prob, use_container_width=True, key="chart_tab5_prob")

        with p_c2:
            st.markdown('<p class="panel-head">Rủi ro Đuôi CVaR99 / Dư nợ (%) &amp; Expected Loss ($)</p>', unsafe_allow_html=True)
            fig_base_tail = go.Figure()
            fig_base_tail.add_trace(
                go.Bar(
                    x=ltv_pct_x,
                    y=ordered_view["Expected Loss"],
                    name="Expected Loss ($)",
                    marker=dict(
                        color="rgba(245, 158, 11, 0.42)",
                        line=dict(color="#f59e0b", width=1.2),
                    ),
                    yaxis="y2",
                    hovertemplate="LTV %{x:.0f}%<br>Expected Loss: $%{y:,.2f}<extra></extra>",
                )
            )
            fig_base_tail.add_trace(
                go.Scatter(
                    x=ltv_pct_x,
                    y=ordered_view["CVaR99/InitialDebt"] * 100.0,
                    mode="lines+markers",
                    fill="tozeroy",
                    name="CVaR99 / Dư nợ (%)",
                    line=dict(color="#62e6bd", width=2.4),
                    marker=dict(color="#62e6bd", size=6),
                    fillcolor="rgba(98, 230, 189, 0.14)",
                    yaxis="y",
                    hovertemplate="LTV %{x:.0f}%<br>CVaR99 / Dư nợ: %{y:.2f}%<extra></extra>",
                )
            )
            fig_base_tail.add_hline(
                y=opt_cfg_used.max_cvar_ratio * 100.0,
                line_dash="dash",
                line_color="#f43f5e",
                line_width=1.5,
                annotation_text=f"Ngưỡng CVaR99 {opt_cfg_used.max_cvar_ratio:.1%}",
                annotation_position="top left",
                annotation_font=dict(size=10, color="#f43f5e"),
            )
            if active_optimal_ltv is not None:
                fig_base_tail.add_vline(
                    x=active_optimal_ltv * 100.0,
                    line_dash="dash",
                    line_color="#62e6bd",
                    line_width=1.8,
                    annotation_text=f"LTV* {active_optimal_ltv:.0%}",
                    annotation_position="top",
                    annotation_font=dict(size=10, color="#62e6bd"),
                )
            fig_base_tail.update_layout(**_plotly_dark_layout(height=350, margin_t=44))
            fig_base_tail.update_layout(
                xaxis=dict(
                    title="LTV (%)",
                    ticksuffix="%",
                    gridcolor="rgba(35, 49, 73, 0.55)",
                ),
                yaxis=dict(
                    title="CVaR99 / Dư nợ (%)",
                    ticksuffix="%",
                    rangemode="tozero",
                    gridcolor="rgba(35, 49, 73, 0.55)",
                    zerolinecolor="#233149",
                ),
                yaxis2=dict(
                    title="Expected Loss ($)",
                    overlaying="y",
                    side="right",
                    tickprefix="$",
                    showgrid=False,
                    rangemode="tozero",
                ),
            )
            st.plotly_chart(fig_base_tail, use_container_width=True, key="chart_tab5_tail")

    if haircut_pct_used > 0.0:
        st.divider()
        st.markdown(
            '<p class="panel-head">Giải phẫu Rút thanh khoản LP · Normal vs. Liquidity Crunch</p>',
            unsafe_allow_html=True,
        )

        crunch_map_key = "optimal_crunch_by_ltv" if use_optimal_scale_view else "min_scale_crunch_by_ltv"
        crunch_by_ltv = opt_summary.get(crunch_map_key, {})
        selected_crunch_ltv = None
        if isinstance(crunch_by_ltv, dict) and crunch_by_ltv:
            ltv_options = sorted(float(k) for k in crunch_by_ltv.keys())
            default_idx = 0
            if active_optimal_ltv is not None:
                for idx_opt, ltv_opt in enumerate(ltv_options):
                    if np.isclose(ltv_opt, float(active_optimal_ltv)):
                        default_idx = idx_opt
                        break
            col_sel, _ = st.columns([1.2, 2.8])
            with col_sel:
                selected_crunch_ltv = st.selectbox(
                    "Chọn mức LTV để giải phẫu kịch bản",
                    options=ltv_options,
                    index=default_idx,
                    format_func=lambda x: f"LTV {x:.0%}",
                    key="tab4_crunch_ltv_select",
                )

        col_tbl, col_chart = st.columns([1.05, 1.25], gap="medium")
        with col_tbl:
            reg = crunch_by_ltv.get(float(selected_crunch_ltv)) if selected_crunch_ltv is not None else None
            if isinstance(reg, dict):
                norm_g = reg["normal"]
                crunch_g = reg["crunch"]
                all_g = reg["all"]

                def _fmt_reg_pct(g: dict, field: str) -> str:
                    if int(g.get("count", 0)) == 0:
                        return "—"
                    val = float(g.get(field, 0.0))
                    return "∞" if not np.isfinite(val) else f"{val:.2%}"

                regime_df = pd.DataFrame(
                    [
                        {
                            "Chỉ tiêu": "Số kịch bản (% tổng)",
                            "Normal": f"{norm_g['count']:,} ({norm_g['share']:.1%})",
                            "Crunch (Rút LP)": f"{crunch_g['count']:,} ({crunch_g['share']:.1%})",
                            "Toàn bộ MC": f"{all_g['count']:,} ({all_g['share']:.1%})",
                        },
                        {
                            "Chỉ tiêu": "P(Liquidation)",
                            "Normal": _fmt_reg_pct(norm_g, "p_liquidation"),
                            "Crunch (Rút LP)": _fmt_reg_pct(crunch_g, "p_liquidation"),
                            "Toàn bộ MC": _fmt_reg_pct(all_g, "p_liquidation"),
                        },
                        {
                            "Chỉ tiêu": "P(Bad Debt)",
                            "Normal": _fmt_reg_pct(norm_g, "p_bad_debt"),
                            "Crunch (Rút LP)": _fmt_reg_pct(crunch_g, "p_bad_debt"),
                            "Toàn bộ MC": _fmt_reg_pct(all_g, "p_bad_debt"),
                        },
                        {
                            "Chỉ tiêu": "Đỉnh Trượt giá P99",
                            "Normal": _fmt_reg_pct(norm_g, "p99_peak_slippage"),
                            "Crunch (Rút LP)": _fmt_reg_pct(crunch_g, "p99_peak_slippage"),
                            "Toàn bộ MC": _fmt_reg_pct(all_g, "p99_peak_slippage"),
                        },
                        {
                            "Chỉ tiêu": "CVaR99 / Dư nợ (%)",
                            "Normal": _fmt_reg_pct(norm_g, "cvar99_ratio"),
                            "Crunch (Rút LP)": _fmt_reg_pct(crunch_g, "cvar99_ratio"),
                            "Toàn bộ MC": _fmt_reg_pct(all_g, "cvar99_ratio"),
                        },
                        {
                            "Chỉ tiêu": "Tỷ trọng Tổng Nợ xấu (%)",
                            "Normal": _fmt_reg_pct(norm_g, "share_of_total_bad_debt"),
                            "Crunch (Rút LP)": _fmt_reg_pct(crunch_g, "share_of_total_bad_debt"),
                            "Toàn bộ MC": _fmt_reg_pct(all_g, "share_of_total_bad_debt"),
                        },
                    ]
                )
                st.dataframe(regime_df, use_container_width=True, hide_index=True)

                if int(crunch_g["count"]) > 0:
                    st.markdown(
                        f'<div class="insight-note"><strong>Wrong-Way Risk (LTV {float(selected_crunch_ltv):.0%}):</strong> '
                        f'Chiếm <strong>{crunch_g["share"]:.1%}</strong> quỹ đạo nhưng nhóm <strong>Crunch</strong> '
                        f'đóng góp <strong>{crunch_g["share_of_total_bad_debt"]:.1%}</strong> tổng Nợ xấu (Slippage P99: '
                        f'<strong>{crunch_g["p99_peak_slippage"]:.2%}</strong> vs <strong>{norm_g["p99_peak_slippage"]:.2%}</strong>).</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.info(
                        f"Chưa có kịch bản nào chạm ngưỡng ETH giảm >= {haircut_trig_used:.0%} trong tập quỹ đạo hiện tại."
                    )

        with col_chart:
            eff_liq_hist = opt_summary.get("effective_liquidity_history", [])
            price_paths_state = opt_state.get("price_paths")
            if (
                isinstance(price_paths_state, np.ndarray)
                and price_paths_state.ndim == 2
                and len(eff_liq_hist) == price_paths_state.shape[0]
            ):
                hours_x = np.arange(len(eff_liq_hist), dtype=float) * (
                    24.0 / max(int(opt_cfg_used.steps_per_day), 1)
                )
                s0_val = float(price_paths_state[0, 0])
                eth_p5 = np.quantile(price_paths_state, 0.05, axis=1)
                eth_p1 = np.quantile(price_paths_state, 0.01, axis=1)
                trigger_price = s0_val * (1.0 - haircut_trig_used)
                eff_liq_m = np.asarray(eff_liq_hist, dtype=float) / 1e6
                base_liq_m = float(opt_cfg_used.dex_liquidity_usd) / 1e6
                floor_liq_m = base_liq_m * (1.0 - haircut_pct_used)

                fig_liq_time = go.Figure()
                fig_liq_time.add_trace(
                    go.Scatter(
                        x=hours_x,
                        y=eth_p5,
                        name="ETH P5",
                        mode="lines",
                        line=dict(color="#38bdf8", width=2.0),
                        yaxis="y",
                        hovertemplate="Giờ %{x:.0f}<br>ETH P5: $%{y:,.0f}<extra></extra>",
                    )
                )
                fig_liq_time.add_trace(
                    go.Scatter(
                        x=hours_x,
                        y=eth_p1,
                        name="ETH P1",
                        mode="lines",
                        line=dict(color="#f43f5e", width=2.0),
                        yaxis="y",
                        hovertemplate="Giờ %{x:.0f}<br>ETH P1: $%{y:,.0f}<extra></extra>",
                    )
                )
                fig_liq_time.add_hline(
                    y=trigger_price,
                    line_dash="dash",
                    line_color="#fbbf24",
                    line_width=1.4,
                    annotation_text=f"Trigger (-{haircut_trig_used:.0%}: ${trigger_price:,.0f})",
                    annotation_position="bottom left",
                    annotation_font=dict(size=10, color="#fbbf24"),
                )
                fig_liq_time.add_trace(
                    go.Scatter(
                        x=hours_x,
                        y=eff_liq_m,
                        name="Effective DEX Liquidity ($M)",
                        mode="lines",
                        fill="tozeroy",
                        line=dict(color="#62e6bd", width=2.5),
                        fillcolor="rgba(98, 230, 189, 0.14)",
                        yaxis="y2",
                        hovertemplate="Giờ %{x:.0f}<br>Thanh khoản TB: $%{y:,.2f}M<extra></extra>",
                    )
                )
                y2_lo = max(0.0, min(float(eff_liq_m.min()), floor_liq_m) * 0.92)
                y2_hi = max(base_liq_m * 1.05, 0.1)
                fig_liq_time.update_layout(**_plotly_dark_layout(height=340, margin_t=44))
                fig_liq_time.update_layout(
                    xaxis=dict(
                        title="Giờ mô phỏng (168h)",
                        ticksuffix="h",
                        gridcolor="rgba(35, 49, 73, 0.55)",
                    ),
                    yaxis=dict(
                        title="Giá ETH ($)",
                        tickprefix="$",
                        gridcolor="rgba(35, 49, 73, 0.55)",
                        zerolinecolor="#233149",
                    ),
                    yaxis2=dict(
                        title="Thanh khoản TB ($M)",
                        overlaying="y",
                        side="right",
                        tickprefix="$",
                        ticksuffix="M",
                        showgrid=False,
                        range=[y2_lo, y2_hi],
                    ),
                )
                st.plotly_chart(fig_liq_time, use_container_width=True, key="chart_tab4_liquidity_timeline")
                final_liq_m = float(eff_liq_m[-1])
                liq_drop_pct = (final_liq_m - base_liq_m) / max(base_liq_m, 1e-9)
                st.caption(
                    f"Thanh khoản ${base_liq_m:,.2f}M → Cuối kỳ TB ${final_liq_m:,.2f}M ({liq_drop_pct:+.1%}) · Sàn 1 path crunch: ${floor_liq_m:,.2f}M."
                )

    st.divider()
    tbl_ctrl_1, tbl_ctrl_2 = st.columns([2.6, 1.0])
    with tbl_ctrl_1:
        show_full_tab4_cols = st.checkbox(
            "Hiển thị toàn bộ chỉ số mở rộng (CI95, Closeout, VaR99, Scale...)",
            value=False,
            key="tab4_show_full_cols",
        )
    with tbl_ctrl_2:
        if not view_df.empty:
            st.download_button(
                "⬇ Tải kết quả CSV",
                data=view_df.to_csv(index=False).encode("utf-8"),
                file_name="lending-risk-results.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_unified_csv",
            )

    core_tab4_cols = [
        "LTV",
        "LT*",
        "LB*",
        "Max Debt Ceiling* ($)",
        "P(Liquidation)",
        "P(Bad Debt)",
        "CVaR99/InitialDebt",
        "Peak Liquidation Slippage",
        "Feasible",
    ]
    display_view_df = (
        view_df.drop(columns=["Expected Healthy Closeout Shortfall"], errors="ignore")
        if (show_full_tab4_cols or view_df.empty)
        else view_df[[c for c in core_tab4_cols if c in view_df.columns]]
    )
    st.dataframe(
        display_view_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "LTV": st.column_config.NumberColumn("LTV", format="percent"),
            "LT*": st.column_config.NumberColumn("LT*", format="percent"),
            "LB*": st.column_config.NumberColumn("LB*", format="percent"),
            "Max Debt Ceiling* ($)": st.column_config.NumberColumn("Max Debt Ceiling* ($)", format="$%.0f"),
            "Optimal Scale": st.column_config.NumberColumn("Optimal Scale", format="%.1fx"),
            "Collateral Scale": st.column_config.NumberColumn("Eval Scale", format="%.1fx"),
            "Initial Debt USD": st.column_config.NumberColumn("Initial Debt ($)", format="$%.0f"),
            "Borrow APR": st.column_config.NumberColumn("Borrow APR", format="percent"),
            "P(HF Breach)": st.column_config.NumberColumn(
                "P(HF Breach)",
                format="percent",
                help="Xác suất HF < 1.0 (ước lượng điểm; kiểm định khả thi dùng cận trên Wilson CI95).",
            ),
            "P(HF Breach) CI95 Low": st.column_config.NumberColumn("P(HF) CI95 Low", format="percent"),
            "P(HF Breach) CI95 High": st.column_config.NumberColumn("P(HF) CI95 High", format="percent"),
            "P(Liquidation)": st.column_config.NumberColumn(
                "P(Liquidation)",
                format="percent",
                help="Xác suất xảy ra thanh lý (ước lượng điểm; kiểm định khả thi dùng cận trên Wilson CI95).",
            ),
            "P(Liquidation) CI95 Low": st.column_config.NumberColumn("P(Liq) CI95 Low", format="percent"),
            "P(Liquidation) CI95 High": st.column_config.NumberColumn("P(Liq) CI95 High", format="percent"),
            "P(Bad Debt)": st.column_config.NumberColumn(
                "P(Bad Debt)",
                format="percent",
                help="Xác suất phát sinh nợ xấu (ước lượng điểm; kiểm định khả thi dùng cận trên Wilson CI95).",
            ),
            "P(Bad Debt) CI95 Low": st.column_config.NumberColumn("P(BD) CI95 Low", format="percent"),
            "P(Bad Debt) CI95 High": st.column_config.NumberColumn("P(BD) CI95 High", format="percent"),
            "Expected Loss": st.column_config.NumberColumn("Expected Loss", format="$%.2f"),
            "Expected Realized Loss": st.column_config.NumberColumn("Expected Realized Loss", format="$%.2f"),
            "Expected Unhealthy Closeout Shortfall": st.column_config.NumberColumn("Unhealthy Closeout ($)", format="$%.2f"),
            "Expected Slippage Cost": st.column_config.NumberColumn("Expected Slippage Cost", format="$%.2f"),
            "Peak Liquidation Slippage": st.column_config.NumberColumn("Peak Slippage", format="percent"),
            "Mean Minimum HF": st.column_config.NumberColumn("Mean Minimum HF", format="%.3f"),
            "VaR99": st.column_config.NumberColumn("VaR99", format="$%.2f"),
            "CVaR99": st.column_config.NumberColumn("CVaR99", format="$%.2f"),
            "CVaR99/InitialDebt": st.column_config.NumberColumn("CVaR99 / dư nợ", format="percent"),
            "CVaR99/InitialDebt CI95 Low": st.column_config.NumberColumn("CVaR99/Debt CI95 Low", format="percent"),
            "CVaR99/InitialDebt CI95 High": st.column_config.NumberColumn("CVaR99/Debt CI95 High", format="percent"),
            "Feasible": st.column_config.CheckboxColumn("Đạt ngưỡng"),
        },
    )

# ==============================================================================
# TAB 5: Live Market, Chainlink, Uniswap V3 QuoterV2, GARCH(1,1) & Merton Inputs
# ==============================================================================
with inputs_tab:
    st.subheader("Dữ liệu thị trường & đầu vào cốt lõi")
    if snapshot.get("is_offline_demo"):
        fallback_reason = st.session_state.get("offline_fallback_reason")
        extra_reason = f" Lý do fallback: {fallback_reason}" if fallback_reason else ""
        st.warning(
            f"⚠️ DỮ LIỆU DEMO OFFLINE (Không phải dữ liệu live) — Đang dùng bộ dữ liệu hiệu chỉnh chuẩn Mainnet ngoại tuyến.{extra_reason}"
        )
    if haircut_pct_used > 0.0:
        st.warning(
            f"⚠️ **LP Haircut đang bật:** Cắt giảm **{haircut_pct_used:.0%}** độ sâu thanh khoản DEX "
            f"khi ETH giảm **≥ {haircut_trig_used:.0%}** (kích hoạt trên **{crunch_rate_used:.1%}** paths)."
        )

    flex_mode_desc = (
        "Mode A (Pegged $1.00)"
        if opt_cfg_used.flex_price_mode == "pegged"
        else f"Mode B (Shock {opt_cfg_used.flex_scenario_shock_pct:+.1%})"
    )
    cf_mode_desc = (
        f"Dynamic CF (HF < {opt_cfg_used.hf_full_liquidation_threshold:.2f} → 100%)"
        if opt_cfg_used.enable_dynamic_close_factor
        else "Fixed CF (50%)"
    )

    input_cols = st.columns(4)
    with input_cols[0]:
        st.metric("ETH · Binance", f"${market_data['binance_eth_price']:,.2f}")
    with input_cols[1]:
        st.metric("ETH/USD · Chainlink", f"${oracle_data['oracle_price']:,.2f}")
    with input_cols[2]:
        st.metric("Oracle Delay (P90)", f"{oracle_data['oracle_p90_update_interval_hours']:.2f} giờ")
    with input_cols[3]:
        st.metric("Uniswap V3 · Pool TVL", f"${dex_data['liquidity_usd']:,.0f}")

    quoter_snap = snapshot.get("uniswap_quoter") or {}
    q_notionals_arr = np.asarray(quoter_snap.get("notional_usd", ()), dtype=float)
    q_slips_arr = np.asarray(quoter_snap.get("slippage", ()), dtype=float)
    if q_notionals_arr.size >= 2 and q_slips_arr.size == q_notionals_arr.size:
        st.divider()
        q_source = str(quoter_snap.get("source", "tvl_proxy_fallback"))
        st.markdown(f'<p class="panel-head">Đường cong Thanh khoản Uniswap V3 (QuoterV2 · <code>{q_source}</code>)</p>', unsafe_allow_html=True)
        tvl_denom = max(float(dex_data.get("liquidity_usd", opt_cfg_used.dex_liquidity_usd)), 1.0)
        proxy_curve = np.clip(
            float(opt_cfg_used.slippage_coefficient)
            * np.power(q_notionals_arr / tvl_denom, float(opt_cfg_used.slippage_exponent)),
            0.0,
            float(opt_cfg_used.max_slippage),
        )
        fig_quoter = go.Figure()
        fig_quoter.add_trace(
            go.Scatter(
                x=q_notionals_arr / 1e6,
                y=q_slips_arr * 100.0,
                mode="lines+markers",
                name=f"QuoterV2 ({q_source})",
                line=dict(color="#62e6bd", width=2.4),
                marker=dict(color="#62e6bd", size=7),
                hovertemplate="Notional: $%{x:,.2f}M<br>Slippage: %{y:.2f}%<extra></extra>",
            )
        )
        fig_quoter.add_trace(
            go.Scatter(
                x=q_notionals_arr / 1e6,
                y=proxy_curve * 100.0,
                mode="lines+markers",
                name="Power-Law TVL Proxy",
                line=dict(color="#f59e0b", width=2.0, dash="dash"),
                marker=dict(color="#f59e0b", size=6),
                hovertemplate="Notional: $%{x:,.2f}M<br>TVL Proxy Slippage: %{y:.2f}%<extra></extra>",
            )
        )
        if haircut_pct_used > 0.0:
            xp_q = np.concatenate(([0.0], q_notionals_arr)) if q_notionals_arr[0] > 0.0 else q_notionals_arr
            fp_q = np.concatenate(([0.0], q_slips_arr)) if q_notionals_arr[0] > 0.0 else q_slips_arr
            liq_scale_hc = max(1.0 - haircut_pct_used, 1e-6)
            eff_notionals_hc = q_notionals_arr / liq_scale_hc
            hc_curve = np.clip(
                np.interp(eff_notionals_hc, xp_q, fp_q, left=0.0, right=float(fp_q[-1])),
                0.0,
                0.9999,
            )
            fig_quoter.add_trace(
                go.Scatter(
                    x=q_notionals_arr / 1e6,
                    y=hc_curve * 100.0,
                    mode="lines+markers",
                    name=f"QuoterV2 sau LP Haircut (-{haircut_pct_used:.0%})",
                    line=dict(color="#f43f5e", width=2.2, dash="dot"),
                    marker=dict(color="#f43f5e", size=6),
                    hovertemplate=(
                        f"Notional: $%{{x:,.2f}}M<br>"
                        f"Slippage sau LP Haircut (-{haircut_pct_used:.0%}): %{{y:.2f}}%<extra></extra>"
                    ),
                )
            )
        fig_quoter.update_layout(**_plotly_dark_layout(height=330, margin_t=40))
        fig_quoter.update_layout(
            xaxis=dict(
                title="Quy mô lệnh bán ETH quy đổi ($M USD)",
                tickprefix="$",
                ticksuffix="M",
                gridcolor="rgba(35, 49, 73, 0.55)",
            ),
            yaxis=dict(
                title="Trượt giá thực thi (%)",
                ticksuffix="%",
                rangemode="tozero",
                gridcolor="rgba(35, 49, 73, 0.55)",
                zerolinecolor="#233149",
            ),
        )
        st.plotly_chart(fig_quoter, use_container_width=True, key="chart_tab6_quoter")

    garch_info = merton_params.get("garch") or {}
    haircut_rows = (
        [
            {
                "Thông số": "LP Haircut",
                "Giá trị": f"-{haircut_pct_used:.0%} khi ETH ≤ -{haircut_trig_used:.0%} · {crunch_rate_used:.1%} paths",
            }
        ]
        if haircut_pct_used > 0.0
        else []
    )
    core_summary_rows = [
        {"Thông số": "Merton σ (annual)", "Giá trị": f"{merton_params['sigma']:.2%}"},
        {"Thông số": "Jump λ / μj", "Giá trị": f"{merton_params['lam']:.2f} /năm · μj {merton_params['mu_j']:.2%}"},
        *(
            [
                {
                    "Thông số": "GARCH σ₀ / σ dài hạn",
                    "Giá trị": f"{float(garch_info['current_annual_vol']):.2%} / {float(garch_info['long_run_annual_vol']):.2%}",
                }
            ]
            if garch_info
            else []
        ),
        {"Thông số": "Borrow APR", "Giá trị": f"{opt_cfg_used.borrow_apr:.0%}"},
        {"Thông số": "Chế độ Close Factor", "Giá trị": cf_mode_desc},
        {"Thông số": "Chế độ giá FLEX", "Giá trị": flex_mode_desc},
        *haircut_rows,
    ]
    st.markdown('<p class="panel-head">Tham số Hiệu chỉnh &amp; Cấu hình Cốt lõi</p>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(core_summary_rows), use_container_width=True, hide_index=True)

    with st.expander("🔧 Chi tiết kỹ thuật On-chain & Hiệu chỉnh mô hình", expanded=False):
        detail_col, model_col = st.columns(2, gap="large")
        with detail_col:
            st.markdown("#### Chainlink ETH/USD & Uniswap V3 Pool")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Thông số": "Giá oracle", "Giá trị": f"${oracle_data['oracle_price']:,.4f}"},
                        {"Thông số": "Oracle age", "Giá trị": f"{oracle_data['oracle_age_hours']:.4f} giờ"},
                        {"Thông số": "Median update interval", "Giá trị": f"{oracle_data['oracle_update_interval_hours']:.4f} giờ"},
                        {"Thông số": "P90 update interval (delay proxy)", "Giá trị": f"{oracle_data['oracle_p90_update_interval_hours']:.4f} giờ"},
                        {"Thông số": "Round ID / Số rounds", "Giá trị": f"{oracle_data['round_id']:,} ({oracle_data['sampled_rounds']:,} rounds)"},
                        {"Thông số": "Pool address", "Giá trị": str(dex_data["pool_address"])},
                        {"Thông số": "Token0 / Token1", "Giá trị": f"{dex_data['token0']} / {dex_data['token1']}"},
                        {"Thông số": "Tick / Active liquidity", "Giá trị": f"{dex_data['tick']:,} / {dex_data['active_liquidity']:,}"},
                        {"Thông số": "USDC / WETH balance", "Giá trị": f"{dex_data['usdc_balance']:,.2f} USDC · {dex_data['weth_balance']:,.4f} WETH"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        with model_col:
            st.markdown("#### Chi tiết Merton, GARCH(1,1) & Cấu hình")
            garch_full_rows = []
            if garch_info:
                garch_full_rows = [
                    {"Thông số": "GARCH(1,1) ω", "Giá trị": f"{float(garch_info['omega']):.3e}"},
                    {"Thông số": "GARCH(1,1) α / β", "Giá trị": f"{float(garch_info['alpha']):.4f} / {float(garch_info['beta']):.4f}"},
                    {"Thông số": "GARCH(1,1) persistence (α+β)", "Giá trị": f"{float(garch_info['persistence']):.4f}"},
                    {"Thông số": "GARCH σ₀ / σ dài hạn", "Giá trị": f"{float(garch_info['current_annual_vol']):.2%} / {float(garch_info['long_run_annual_vol']):.2%}"},
                ]
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Thông số": "Cập nhật dữ liệu lúc", "Giá trị": timestamp},
                        {"Thông số": "μ log-drift (annual)", "Giá trị": f"{merton_params['mu']:.2%}"},
                        {"Thông số": "Merton σ (annual)", "Giá trị": f"{merton_params['sigma']:.2%}"},
                        {"Thông số": "Jump λ / μj / σj", "Giá trị": f"{merton_params['lam']:.4f} /năm · {merton_params['mu_j']:.2%} · {merton_params['sigma_j']:.2%}"},
                        {"Thông số": "Số downside jumps", "Giá trị": f"{merton_params['jump_count']:,}"},
                        *garch_full_rows,
                        {"Thông số": "Truncated Jumps / QuoterV2 / GARCH", "Giá trị": f"{'ON' if opt_cfg_used.use_truncated_downside_jumps else 'OFF'} / {'ON' if opt_cfg_used.use_uniswap_v3_quoter else 'OFF'} / {'ON' if opt_cfg_used.enable_garch_volatility else 'OFF'}"},
                        {"Thông số": "Thứ tự thanh lý", "Giá trị": "Greedy (Marginal Profit)" if opt_cfg_used.enable_greedy_liquidation else "Batch (Legacy)"},
                        {"Thông số": "Gas thanh lý", "Giá trị": f"${float(opt_cfg_used.liquidation_gas_cost_usd):,.0f}"},
                        {
                            "Thông số": "Borrowers / Base Scale",
                            "Giá trị": (
                                f"{opt_cfg_used.n_borrower_agents:,} agents ("
                                + (
                                    f"Pareto α={getattr(opt_cfg_used, 'borrower_pareto_alpha', 1.8):g}"
                                    if getattr(opt_cfg_used, "borrower_distribution", "lognormal") == "pareto"
                                    else "Lognormal"
                                )
                                + f") · {opt_cfg_used.borrower_collateral_scale:,.1f}x"
                            ),
                        },
                        {"Thông số": "Mô phỏng / Kỳ hạn", "Giá trị": f"{opt_cfg_used.n_sims:,} paths · {opt_cfg_used.horizon_days} ngày ({opt_cfg_used.steps_per_day} bước/ngày)"},
                        {"Thông số": "Khoảng LTV", "Giá trị": f"{opt_cfg_used.min_ltv:.0%}–{opt_cfg_used.max_ltv:.0%} (bước {opt_cfg_used.ltv_step:.0%})"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
