# Aether — Crypto-Collateralized Lending Risk Engine (V4)

Mô hình định lượng và kiểm chứng vòng kín EVM để xác định **Optimal LTV**, cấu hình thanh lý tối ưu `(LT*, LB*)` và **Max Debt Ceiling\*** cho giao thức cho vay thế chấp **ETH**, nợ **FLEX** (định danh **USD**) trên khung thời gian **7 ngày** (`24` bước/ngày, `10,000` kịch bản Monte Carlo CRN).

---

## 1. Kiến trúc tổng thể (V4 + EVM Mainnet Fork Sandbox)

### A. Python Quantitative Risk Engine & Aether Risk Terminal (`Streamlit`)
- `config.py`: `ModelConfig` và `.validate()` — quản lý tham số mô phỏng, quần thể borrower **30 ví Pareto** (`alpha = 1.8`, chuẩn hóa trung bình `1 ETH * scale`, hỗ trợ tùy chọn `lognormal`), cơ chế `Dynamic Close Factor` kiểu Aave V3 (`HF < 0.95 -> 100%`), `Greedy Sequential Liquidation`, `liquidation_gas_cost_usd`, `Endogenous LP Haircut`, và 4 giới hạn quản trị rủi ro.
- `data_engine.py`: Thu thập giá ETH/USDT realtime và **3 năm nến ngày Binance** (loại bỏ nến ngày chưa đóng), hiệu chỉnh **Merton asymmetric downside-jump diffusion** (`3*sigma` left-tail) và **ARJI-GARCH(1,1)** thuần NumPy (`alpha + beta <= 0.994`).
- `simulation.py`: Sinh quỹ đạo giá theo **ARJI-GARCH(1,1)** + **Truncated Negative Normal jumps** (Acklam 2003 inverse CDF + Robert 1995 rejection sampler) bảo toàn chính xác kỳ vọng $\mu_j$ và phương sai cắt cụt $\operatorname{Var}(X \mid X \le 0)$ trong điều kiện ngày.
- `onchain_engine.py`: Đọc **Chainlink ETH/USD** (`0x5f4eC3Df...`, median & P90 round-update delay proxy), trạng thái pool **Uniswap V3 ETH/USDC `0.30%`** (`0x8ad5...`, giải mã `pool_spot_usd` trực tiếp từ `slot0.sqrtPriceX96`), và trích xuất đường cong trượt giá đa bậc từ **Uniswap V3 `QuoterV2`** (`0x61fFE014...`) qua 10 mức lệnh `(10..50,000 ETH)` kèm fallback TVL proxy.
- `agent_engine.py`: Mô phỏng tương tác borrower không đồng nhất (30 ví Pareto), oracle lag nội suy trong log-price space, liquidator tham lam theo lợi nhuận biên giảm dần (`marginal_proceeds - repay - gas > 0`), và phân rã `Bad Debt = Realized Shortfall + Closeout Shortfall`.
- `main.py`: Tìm **Max Debt Ceiling\*** qua log-space binary search, tối ưu phân cấp 2 bước `(LTV, LT*, LB*, Max Debt Ceiling*)`, kiểm định **Wilson CI95 upper bound**, **Bootstrap CI95** cho `CVaR99/InitialDebt`, và phân tích độ nhạy đa chiều.
- `app.py`: Dashboard **Aether Risk Terminal** gồm **5 tabs**:
  1. `📈 Đường biên (LTV, Debt Ceiling*)` & bản đồ pha rủi ro 2D `(LTV × Debt Scale)`.
  2. `📋 Điểm Vận Hành & Bảng Đường biên` + xuất CSV.
  3. `🎯 Độ nhạy rủi ro` (quét đồng bộ & 4 quét độc lập *ceteris paribus*).
  4. `📊 Bảng kết quả` (chuyển đổi Optimal Scale vs. Base Scale, Bootstrap CI95).
  5. `🔌 Dữ liệu đầu vào` (Live Mainnet / Offline Demo Snapshot, Chainlink, GARCH, QuoterV2).

### B. Hardhat Ethereum Mainnet Fork & Remix Sandbox (`sandbox/`)
- `sandbox/contracts/FlexLendingVault.sol`: Hợp đồng cho vay đầy đủ vòng đời **`depositAndBorrow` – `repay` – `withdraw` – `liquidate` / `liquidateWithMinOut`**, tích hợp khóa `nonReentrant`, kiểm tra độ tươi Chainlink (`StaleOraclePrice`), sàn trượt giá neo theo Chainlink chống MEV sandwich (`maxSwapSlippageBps` / `minUsdcOut`), và thanh lý trực tiếp qua **Uniswap V3 `SwapRouter`** thật trên Mainnet Fork.
- Xem hướng dẫn chi tiết cách chạy kiểm chứng tự động (`npm run validate`) và demo bấm nút trên Remix IDE tại **[sandbox/README.md](sandbox/README.md)**.

---

## 2. Cài đặt & Chạy nhanh

### Yêu cầu môi trường (Python + Node.js)
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```
Điền Ethereum Mainnet RPC URL vào `.env`:
```text
ALCHEMY_URL=https://eth-mainnet.g.alchemy.com/v2/your-api-key
```

### Chạy Dashboard Streamlit & Script Python
```powershell
# Chạy giao diện Aether Risk Terminal
streamlit run app.py

# Hoặc chạy pipeline CLI / stress test CP4
python -X utf8 main.py
python -X utf8 stress_test_cp4.py
```

### Chạy Kiểm thử Đơn vị (Python & Hardhat Mainnet Fork)
```powershell
# 1. Toàn bộ unit tests Python (offline, không cần RPC/API)
pytest -q

# 2. Kiểm chứng vòng kín trên Hardhat Mainnet Fork
python -X utf8 sandbox/export_engine_params.py
cd sandbox
npm install
npm run compile
npx hardhat test
npm run validate
```

---

## 3. Các giả định nghiên cứu cần công khai

- **Nguồn giá & Oracle:** ETH/USDT Binance làm đại diện spot; độ trễ Chainlink dùng phân vị P90 chu kỳ cập nhật lịch sử gần nhất (historical proxy).
- **Thanh khoản đơn pool:** `QuoterV2` đo độ sâu thực thi trên pool Uniswap V3 ETH/USDC `0.30%` (`0x8ad5...`) — đóng vai trò cận dưới thanh khoản bảo thủ so với bộ định tuyến đa pool/CEX.
- **Hành vi Borrower & Liquidator:** 30 borrower phân phối Pareto (`alpha = 1.8`), thụ động trong kỳ 7 ngày (không nạp thêm tài sản); liquidator trong ABM Python tự bỏ vốn chịu trượt giá và gas, trong khi `FlexLendingVault.sol` mô hình hóa cơ chế *Protocol-Owned Closeout* để đo trực tiếp `realizedSlippageBps` và `Bad Debt` trên AMM thật.
- **Ngưỡng quản trị rủi ro (Study Assumptions):** `P(HF Breach) <= 10%`, `P(Liquidation) <= 10%`, `P(Bad Debt) <= 1%` (đều kiểm định theo cận trên Wilson CI95), và `CVaR99 / Initial Debt <= 2%`.

## 4. Bảo mật

Không chia sẻ hoặc commit `.env`. Chỉ dùng `.env.example` làm mẫu cấu hình.
