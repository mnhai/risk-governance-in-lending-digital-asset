import json
import os
import time
from pathlib import Path
from statistics import median

import numpy as np
from dotenv import load_dotenv
try:
    from web3 import Web3
except ImportError:  # Allow offline model tests without the optional RPC package.
    Web3 = None

load_dotenv(Path(__file__).with_name(".env"))
ALCHEMY_URL = os.getenv("ALCHEMY_URL", "").strip()
_w3 = None

CHAINLINK_ETH_USD_ADDRESS = "0x5f4eC3Df9cbd43714FE2740f5E3616155c5b8419"
USDC_ADDRESS = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"
WETH_ADDRESS = "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2"
UNI_V3_ETH_USDC_POOL = "0x8ad599c3A0ff1De082011EFDDc58f1908eb6e6D8"
UNISWAP_V3_QUOTER_V2_ADDRESS = "0x61fFE014bA17989E743c5F6cB21bF9697530B21e"

QUOTER_V2_ABI = json.loads(r'''[
  {
    "inputs": [
      {
        "components": [
          {"internalType": "address", "name": "tokenIn", "type": "address"},
          {"internalType": "address", "name": "tokenOut", "type": "address"},
          {"internalType": "uint256", "name": "amountIn", "type": "uint256"},
          {"internalType": "uint24", "name": "fee", "type": "uint24"},
          {"internalType": "uint160", "name": "sqrtPriceLimitX96", "type": "uint160"}
        ],
        "internalType": "struct IQuoterV2.QuoteExactInputSingleParams",
        "name": "params",
        "type": "tuple"
      }
    ],
    "name": "quoteExactInputSingle",
    "outputs": [
      {"internalType": "uint256", "name": "amountOut", "type": "uint256"},
      {"internalType": "uint160", "name": "sqrtPriceX96After", "type": "uint160"},
      {"internalType": "uint32", "name": "initializedTicksCrossed", "type": "uint32"},
      {"internalType": "uint256", "name": "gasEstimate", "type": "uint256"}
    ],
    "stateMutability": "nonpayable",
    "type": "function"
  }
]''')

CHAINLINK_ABI = json.loads(r'''[
  {"inputs":[],"name":"latestRoundData","outputs":[
    {"internalType":"uint80","name":"roundId","type":"uint80"},
    {"internalType":"int256","name":"answer","type":"int256"},
    {"internalType":"uint256","name":"startedAt","type":"uint256"},
    {"internalType":"uint256","name":"updatedAt","type":"uint256"},
    {"internalType":"uint80","name":"answeredInRound","type":"uint80"}],
    "stateMutability":"view","type":"function"},
  {"inputs":[{"internalType":"uint80","name":"_roundId","type":"uint80"}],"name":"getRoundData","outputs":[
    {"internalType":"uint80","name":"roundId","type":"uint80"},
    {"internalType":"int256","name":"answer","type":"int256"},
    {"internalType":"uint256","name":"startedAt","type":"uint256"},
    {"internalType":"uint256","name":"updatedAt","type":"uint256"},
    {"internalType":"uint80","name":"answeredInRound","type":"uint80"}],
    "stateMutability":"view","type":"function"}
]''')

ERC20_ABI = json.loads(r'''[
  {"constant":true,"inputs":[{"name":"_owner","type":"address"}],"name":"balanceOf","outputs":[{"name":"balance","type":"uint256"}],"type":"function"},
  {"constant":true,"inputs":[],"name":"decimals","outputs":[{"name":"","type":"uint8"}],"type":"function"}
]''')

UNISWAP_V3_POOL_ABI = json.loads(r'''[
  {"inputs":[],"name":"slot0","outputs":[
    {"internalType":"uint160","name":"sqrtPriceX96","type":"uint160"},
    {"internalType":"int24","name":"tick","type":"int24"},
    {"internalType":"uint16","name":"observationIndex","type":"uint16"},
    {"internalType":"uint16","name":"observationCardinality","type":"uint16"},
    {"internalType":"uint16","name":"observationCardinalityNext","type":"uint16"},
    {"internalType":"uint8","name":"feeProtocol","type":"uint8"},
    {"internalType":"bool","name":"unlocked","type":"bool"}],"stateMutability":"view","type":"function"},
  {"inputs":[],"name":"liquidity","outputs":[{"internalType":"uint128","name":"","type":"uint128"}],"stateMutability":"view","type":"function"},
  {"inputs":[],"name":"token0","outputs":[{"internalType":"address","name":"","type":"address"}],"stateMutability":"view","type":"function"},
  {"inputs":[],"name":"token1","outputs":[{"internalType":"address","name":"","type":"address"}],"stateMutability":"view","type":"function"}
]''')


FALLBACK_RPCS = [
    "https://eth.llamarpc.com",
    "https://ethereum.publicnode.com",
    "https://rpc.ankr.com/eth",
    "https://cloudflare-eth.com",
]


def _get_web3() -> Web3:
    global _w3
    if Web3 is None:
        raise RuntimeError("Thiếu package web3. Cài dependencies bằng: python -m pip install -r requirements.txt")
    
    # Reload .env dynamically so runtime changes in .env are picked up immediately
    load_dotenv(Path(__file__).with_name(".env"), override=True)
    custom_url = os.getenv("ALCHEMY_URL", "").strip()

    urls_to_try = []
    if custom_url:
        urls_to_try.append(custom_url)
    urls_to_try.extend(FALLBACK_RPCS)

    if _w3 is not None:
        try:
            if _w3.is_connected():
                return _w3
        except Exception:
            _w3 = None

    last_error = None
    for url in urls_to_try:
        try:
            candidate_w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 15}))
            if candidate_w3.is_connected():
                _w3 = candidate_w3
                if url != custom_url and custom_url:
                    print(f"CẢNH BÁO: Không thể kết nối ALCHEMY_URL ({custom_url[:35]}...), đang dùng RPC dự phòng: {url}")
                return _w3
        except Exception as e:
            last_error = e
            continue

    raise ConnectionError(
        f"Không thể kết nối tới Ethereum RPC (đã thử cả Alchemy và các RPC công khai). "
        f"Vui lòng kiểm tra lại kết nối mạng Internet. Chi tiết lỗi: {last_error}"
    )


def fetch_chainlink_oracle_data(sample_rounds: int = 40) -> dict:
    """Fetch latest ETH/USD and summarize recent Chainlink update intervals.

    oracle_age is the observed age of the latest round. Median/P90 intervals
    are historical cadence proxies; neither is a guarantee of future delay.
    """
    w3 = _get_web3()
    contract = w3.eth.contract(address=Web3.to_checksum_address(CHAINLINK_ETH_USD_ADDRESS), abi=CHAINLINK_ABI)
    latest = contract.functions.latestRoundData().call()
    round_id, answer, _, updated_at, answered_in_round = latest
    if answer <= 0 or updated_at <= 0:
        raise ValueError("Chainlink trả về giá hoặc timestamp không hợp lệ.")
    if answered_in_round < round_id:
        raise ValueError("Chainlink round chưa được xác nhận đầy đủ.")

    now = int(time.time())
    oracle_age_seconds = max(0, now - int(updated_at))
    timestamps = [int(updated_at)]
    for offset in range(1, max(2, int(sample_rounds))):
        previous_id = int(round_id) - offset
        if previous_id <= 0:
            break
        try:
            row = contract.functions.getRoundData(previous_id).call()
            ts = int(row[3])
            if ts > 0:
                timestamps.append(ts)
        except Exception:
            continue

    timestamps = sorted(set(timestamps), reverse=True)
    intervals = np.asarray(
        [timestamps[i] - timestamps[i + 1] for i in range(len(timestamps) - 1)
         if timestamps[i] > timestamps[i + 1]],
        dtype=float,
    )
    if intervals.size:
        median_interval = float(np.median(intervals))
        p90_interval = float(np.quantile(intervals, 0.90))
    else:
        median_interval = float(oracle_age_seconds)
        p90_interval = float(oracle_age_seconds)

    return {
        "oracle_price": float(answer) / 1e8,
        "round_id": int(round_id),
        "updated_at": int(updated_at),
        "oracle_age_seconds": oracle_age_seconds,
        "oracle_age_hours": oracle_age_seconds / 3600.0,
        "oracle_update_interval_seconds": median_interval,
        "oracle_update_interval_hours": median_interval / 3600.0,
        "oracle_p90_update_interval_seconds": p90_interval,
        "oracle_p90_update_interval_hours": p90_interval / 3600.0,
        "sampled_rounds": len(timestamps),
        "delay_is_historical_proxy": True,
    }


def decode_uniswap_v3_pool_spot_usd(
    sqrt_price_x96: int,
    token0: str,
    token1: str,
    usdc_decimals: int = 6,
    weth_decimals: int = 18,
) -> float:
    """Decode Uniswap V3 ETH/USDC spot price in USD from slot0.sqrtPriceX96."""
    sq_val = int(sqrt_price_x96)
    if sq_val <= 0:
        raise ValueError("sqrtPriceX96 phải là số nguyên dương.")
    t0 = str(token0).lower()
    t1 = str(token1).lower()
    usdc_l = USDC_ADDRESS.lower()
    weth_l = WETH_ADDRESS.lower()
    if {t0, t1} != {usdc_l, weth_l}:
        raise ValueError("Pool Uniswap trả về không đúng cặp USDC/WETH dự kiến.")

    dec_diff = int(weth_decimals) - int(usdc_decimals)
    q192 = 1 << 192
    sq = sq_val * sq_val
    if t0 == usdc_l:
        if dec_diff >= 0:
            pool_spot_usd = ((10 ** dec_diff) * q192) / sq
        else:
            pool_spot_usd = q192 / (sq * (10 ** (-dec_diff)))
    else:
        if dec_diff >= 0:
            pool_spot_usd = (sq * (10 ** dec_diff)) / q192
        else:
            pool_spot_usd = sq / (q192 * (10 ** (-dec_diff)))

    if not np.isfinite(pool_spot_usd) or pool_spot_usd <= 0.0:
        raise ValueError("Giá spot Uniswap V3 giải mã không hợp lệ.")
    return float(pool_spot_usd)


def fetch_uniswap_liquidity(oracle_price: float) -> dict:
    """Read V3 pool state and report pool-balance TVL as a coarse proxy.

    Token balances held by a Uniswap V3 pool are NOT the same as executable
    depth at a chosen trade size. True V3 price impact requires a swap quote or
    tick-by-tick liquidity walk; this function intentionally labels the result
    as a TVL proxy so the risk engine does not overstate its precision.
    """
    w3 = _get_web3()
    pool_address = Web3.to_checksum_address(UNI_V3_ETH_USDC_POOL)
    pool = w3.eth.contract(address=pool_address, abi=UNISWAP_V3_POOL_ABI)
    token0 = Web3.to_checksum_address(pool.functions.token0().call())
    token1 = Web3.to_checksum_address(pool.functions.token1().call())
    expected_pair = {USDC_ADDRESS.lower(), WETH_ADDRESS.lower()}
    if {token0.lower(), token1.lower()} != expected_pair:
        raise ValueError("Pool Uniswap trả về không đúng cặp USDC/WETH dự kiến.")

    slot0 = pool.functions.slot0().call()
    active_liquidity = int(pool.functions.liquidity().call())

    balances = {}
    token_decimals = {}
    for address, symbol in [(USDC_ADDRESS, "USDC"), (WETH_ADDRESS, "WETH")]:
        token = w3.eth.contract(address=Web3.to_checksum_address(address), abi=ERC20_ABI)
        decimals = int(token.functions.decimals().call())
        raw_balance = int(token.functions.balanceOf(UNI_V3_ETH_USDC_POOL).call())
        balances[symbol] = raw_balance / (10 ** decimals)
        token_decimals[symbol] = decimals

    pool_spot_usd = decode_uniswap_v3_pool_spot_usd(
        int(slot0[0]),
        token0,
        token1,
        usdc_decimals=token_decimals["USDC"],
        weth_decimals=token_decimals["WETH"],
    )

    usdc_value = balances["USDC"]
    weth_value = balances["WETH"] * float(oracle_price)
    tvl_proxy = usdc_value + weth_value
    if not np.isfinite(tvl_proxy) or tvl_proxy <= 0:
        raise ValueError("Pool TVL proxy không hợp lệ.")

    return {
        "pool_address": pool_address,
        "token0": token0,
        "token1": token1,
        "sqrt_price_x96": int(slot0[0]),
        "tick": int(slot0[1]),
        "pool_spot_usd": float(pool_spot_usd),
        "active_liquidity": active_liquidity,
        "usdc_balance": balances["USDC"],
        "weth_balance": balances["WETH"],
        "liquidity_usd": float(tvl_proxy),
        "liquidity_measure": "pool token-balance TVL proxy; not executable depth",
    }


def _checksum_address(addr: str) -> str:
    return Web3.to_checksum_address(addr) if Web3 is not None else addr


def quote_uniswap_v3_slippage(
    eth_amount: float,
    spot_price_usd: float,
    fee: int = 3000,
    w3=None,
) -> dict:
    """Query Uniswap V3 QuoterV2 for exact multi-tick ETH->USDC swap execution slippage."""
    amt = float(eth_amount)
    spot = float(spot_price_usd)
    fee_int = int(fee)
    if not np.isfinite(amt) or amt <= 0.0:
        raise ValueError("eth_amount phải là số hữu hạn > 0.")
    if not np.isfinite(spot) or spot <= 0.0:
        raise ValueError("spot_price_usd phải là số hữu hạn > 0.")
    if fee_int <= 0:
        raise ValueError("fee phải > 0.")

    conn_w3 = w3 if w3 is not None else _get_web3()
    quoter = conn_w3.eth.contract(
        address=_checksum_address(UNISWAP_V3_QUOTER_V2_ADDRESS),
        abi=QUOTER_V2_ABI,
    )
    amount_in_wei = int(round(amt * (10 ** 18)))
    quote_res = quoter.functions.quoteExactInputSingle(
        (
            _checksum_address(WETH_ADDRESS),
            _checksum_address(USDC_ADDRESS),
            amount_in_wei,
            fee_int,
            0,
        )
    ).call()
    amount_out, _sqrt_price_after, ticks_crossed, gas_estimate = quote_res
    amount_out_usdc = float(amount_out) / 1e6
    notional_usd = amt * spot
    effective_price_usd = amount_out_usdc / amt
    slippage = float(np.clip(1.0 - effective_price_usd / spot, 0.0, 0.9999))
    return {
        "eth_amount": amt,
        "notional_usd": notional_usd,
        "amount_out_usdc": amount_out_usdc,
        "effective_price_usd": effective_price_usd,
        "slippage": slippage,
        "ticks_crossed": int(ticks_crossed),
        "gas_estimate": int(gas_estimate),
    }


def build_uniswap_v3_slippage_curve(
    spot_price_usd: float,
    eth_sizes: tuple[float, ...] = (10, 50, 200, 500, 1000, 2500, 5000, 10000, 25000, 50000),
    fee: int = 3000,
    fallback_liquidity_usd: float = 2_000_000.0,
    slippage_coefficient: float = 0.10,
    slippage_exponent: float = 0.70,
    max_slippage: float = 0.50,
    w3=None,
) -> dict:
    """Build a monotonic Uniswap V3 QuoterV2 slippage curve with graceful TVL-proxy fallback."""
    spot = float(spot_price_usd)
    if not np.isfinite(spot) or spot <= 0.0:
        raise ValueError("spot_price_usd phải là số hữu hạn > 0.")

    sizes = sorted({float(x) for x in eth_sizes if np.isfinite(float(x)) and float(x) > 0.0})
    if len(sizes) < 2:
        raise ValueError("eth_sizes phải có ít nhất 2 kích thước dương.")

    notionals = [sz * spot for sz in sizes]
    slips: list[float] = []
    ticks: list[int | None] = []
    live_success_count = 0
    last_err: Exception | None = None
    depth_exhausted = False

    try:
        conn_w3 = w3 if w3 is not None else _get_web3()
        for idx, sz in enumerate(sizes):
            if depth_exhausted:
                slips.append(0.9999)
                ticks.append(None)
                continue
            try:
                q = quote_uniswap_v3_slippage(sz, spot, fee=fee, w3=conn_w3)
                slips.append(float(q["slippage"]))
                ticks.append(int(q["ticks_crossed"]))
                live_success_count += 1
            except Exception as exc:
                last_err = exc
                if live_success_count >= 3:
                    depth_exhausted = True
                    slips.append(0.9999)
                    ticks.append(None)
                else:
                    break
    except Exception as exc:
        last_err = exc

    if live_success_count >= 3 and len(slips) == len(sizes):
        mono_slips = np.maximum.accumulate(np.clip(np.asarray(slips, dtype=float), 0.0, 0.9999))
        return {
            "eth_sizes": tuple(float(x) for x in sizes),
            "notional_usd": tuple(float(x) for x in notionals),
            "slippage": tuple(float(x) for x in mono_slips),
            "ticks_crossed": tuple(ticks),
            "fee": int(fee),
            "spot_price_usd": spot,
            "source": "quoter_v2",
            "error": None,
        }

    liq_denom = max(float(fallback_liquidity_usd), 1.0)
    proxy_slips = [
        float(
            np.clip(
                float(slippage_coefficient) * ((notional / liq_denom) ** float(slippage_exponent)),
                0.0,
                float(max_slippage),
            )
        )
        for notional in notionals
    ]
    return {
        "eth_sizes": tuple(float(x) for x in sizes),
        "notional_usd": tuple(float(x) for x in notionals),
        "slippage": tuple(proxy_slips),
        "ticks_crossed": tuple(None for _ in sizes),
        "fee": int(fee),
        "spot_price_usd": spot,
        "source": "tvl_proxy_fallback",
        "error": str(last_err) if last_err is not None else "Insufficient live QuoterV2 quotes",
    }


if __name__ == "__main__":
    oracle = fetch_chainlink_oracle_data()
    print(f"Chainlink ETH/USD: ${oracle['oracle_price']:,.2f}")
    print(f"Latest oracle age: {oracle['oracle_age_seconds']} sec")
    print(f"P90 update interval proxy: {oracle['oracle_p90_update_interval_hours']:.4f} h")
    dex = fetch_uniswap_liquidity(oracle["oracle_price"])
    print(f"Uniswap V3 pool-balance TVL proxy: ${dex['liquidity_usd']:,.2f}")
    print(f"Active liquidity scalar: {dex['active_liquidity']:,}")
