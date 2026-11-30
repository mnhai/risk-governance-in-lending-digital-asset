# Aether Hardhat Mainnet Fork Sandbox

Thư mục này tạo môi trường **Ethereum Mainnet Fork** cục bộ bằng **Hardhat** (miễn phí, chạy trực tiếp bằng `Node.js`, không cần Docker) để kiểm chứng vòng kín giữa **Python Quantitative Risk Engine** và **Smart Contract thực thi thanh lý trên pool Uniswap V3 & Chainlink Oracle thật**.

---

## 1. Cấu trúc thư mục

- `contracts/FlexLendingVault.sol`: Hợp đồng cho vay đầy đủ vòng đời (`depositAndBorrow`, `repay`, `withdraw`, `liquidate`, `liquidateWithMinOut`), tích hợp khóa `nonReentrant`, kiểm tra độ tươi Chainlink (`StaleOraclePrice`), sàn trượt giá neo theo Chainlink (`maxSwapSlippageBps`), nhận bộ tham số `(LTV, LT*, LB*, Debt Ceiling*, Borrow APR, Dynamic Close Factor)` từ mô hình Python và gọi thẳng **Uniswap V3 `SwapRouter` (`0x8ad5...`, pool `0.30%`) thật** khi thanh lý. Đã tối ưu ngăn xếp để biên dịch trực tiếp ở cấu hình mặc định (không cần bật `viaIR`).
- `test/FlexLendingVault.test.js`: Bộ unit test Solidity độc lập trên Mainnet Fork (`repay`, `withdraw`, `StaleOraclePrice`, Chainlink-anchored slippage guard, `liquidateWithMinOut`, `OnlyOwner`).
- `export_engine_params.py`: Chạy động cơ V4 Python (Binance + Chainlink + QuoterV2 + LP Haircut + 30 ví Pareto) để xuất bộ tham số tối ưu và đường cong trượt giá ra `sandbox/last_params.json`.
- `scripts/validate_on_fork.js`: Script tự động chạy từ đầu đến cuối trên Mainnet Fork (`DebtCeilingExceeded` guard + đối chứng Kịch bản A An toàn vs. Kịch bản B Vượt trần).
- `scripts/remix_lib.js`, `scripts/setup_remix_demo.js`, `scripts/crash_remix_pool.js`: Bộ script dựng sẵn **Vault A (An toàn theo App)** + **Vault B (Vượt trần)**, bơm thanh khoản `USDC` + `WETH` và xả cá voi làm pool Uniswap V3 sập giá thật để demo trực quan trên **Remix IDE**.

---

## 2. Yêu cầu chuẩn bị (chỉ làm 1 lần trên máy mới)

1. Kiểm tra file `.env` ở thư mục gốc (`d:\BTL Blockchain\.env`) đã có biến `ALCHEMY_URL=https://eth-mainnet.g.alchemy.com/v2/...`.
2. Cài dependencies Hardhat:
   ```powershell
   cd "d:\BTL Blockchain\sandbox"
   npm install
   ```

---

## 3. Cách 1 — Chạy kiểm chứng tự động (1 lệnh, nhanh nhất)

Phù hợp để lấy số liệu đối chứng hoặc dùng làm phương án trình chiếu dự phòng trên Terminal:

```powershell
# Bước 1: Xuất bộ tham số tối ưu mới nhất từ Python
# (thêm --offline nếu mạng chặn API Binance; thêm --n-sims 5000 nếu muốn tăng số path)
cd "d:\BTL Blockchain"
python -X utf8 sandbox/export_engine_params.py

# Bước 2: Chạy kiểm thử đơn vị Smart Contract & kiểm chứng vòng kín trên Hardhat Mainnet Fork
cd "d:\BTL Blockchain\sandbox"
npm test
npm run validate
```

**Kết quả hiển thị gồm:**
- Block Mainnet đang fork, giá `Chainlink ETH/USD` và giá `Uniswap V3 Spot` tại block đó.
- `Debt Ceiling Guard: PASS` (xác nhận hợp đồng từ chối khi vay vượt trần).
- Bảng đối chứng giữa **Kịch bản A (Tuân thủ tham số App)** (`Bad Debt = $0`) và **Kịch bản B (Vượt trần `2.2x` & đòn bẩy `82%`)** (`Slippage` tăng vọt và phát sinh `Bad Debt` hàng triệu USD).

---

## 4. Cách 2 — Chạy Demo trực quan bấm từng nút trên Remix IDE

### Bước 1: Mở 2 cửa sổ PowerShell

* **PowerShell 1 — Bật mạng Ethereum Mainnet Fork (giữ nguyên mở suốt buổi demo):**
  ```powershell
  cd "d:\BTL Blockchain\sandbox"
  npx hardhat node
  ```
  Đợi khi thấy dòng `Started HTTP and WebSocket JSON-RPC server at http://127.0.0.1:8545/` cùng 20 ví (`10000 ETH` test mỗi ví).

* **PowerShell 2 — Xuất tham số Python, dựng Vault A & B và xả giá pool Uniswap V3 thật:**
  ```powershell
  # 1. Xuất tham số mới nhất từ Python (thêm --offline nếu cần)
  cd "d:\BTL Blockchain"
  python -X utf8 sandbox/export_engine_params.py

  # 2. Deploy sẵn Vault A (An toàn) & Vault B (Vượt trần), bơm 50M USDC + WETH cho ví mẫu
  cd "d:\BTL Blockchain\sandbox"
  npm run remix-setup

  # 3. Cho cá voi bán xả làm pool Uniswap V3 sập giá thật ~23% và tua 7 ngày tích lãi
  npm run remix-crash
  ```
  > **Mẹo trình bày:** Nếu muốn cho người xem thấy giá ETH **trước** khi sập trên Remix, hãy gắn Vault vào Remix ngay sau `npm run remix-setup`, bấm `getOraclePriceUsd8` / `getUniswapSpotPriceUsd8`, sau đó mới chạy `npm run remix-crash` rồi quay lại Remix bấm `liquidate`.

  Terminal sẽ in ra rõ ràng **4 địa chỉ quan trọng** dùng để copy vào Remix:
  - `Vault A` (An toàn theo App) và `Account #3` (`safeBorrower`)
  - `Vault B` (Vượt trần App) và `Account #4` (`unsafeBorrower`)
  - `Account #1` (`0x7099...`, đã cấp sẵn `WETH` đủ lớn để thử vay vượt trần bằng tay trên `Vault A`, kèm thông số `wethAmount` & `borrowUsdc6` in sẵn trên Terminal)
  - `Account #2` (`0x3C44...`, ví Liquidator dùng để bấm nút `liquidate`)

---

### Bước 2: Compile & Kết nối Remix IDE

1. Mở trình duyệt vào **[https://remix.ethereum.org](https://remix.ethereum.org)**.
2. Ở tab **File Explorer** (mép trái), tạo file `FlexLendingVault.sol` và dán toàn bộ nội dung từ `sandbox/contracts/FlexLendingVault.sol` (`Ctrl + S`).
3. Vào tab **Solidity Compiler** (icon chữ **S**):
   - Chọn **Compiler:** `0.8.24`.
   - Không cần sửa config JSON / `viaIR` $\rightarrow$ bấm **`Compile FlexLendingVault.sol`** (hiện dấu tích xanh).
4. Vào tab **Deploy & Run Transactions** (icon Ethereum):
   - Mục **ENVIRONMENT:** chọn **`Custom - External HTTP Provider`** $\rightarrow$ nhập `http://127.0.0.1:8545` $\rightarrow$ bấm **OK**.
   - *Kiểm tra thành công:* Khung Terminal đen ở đáy không còn chữ đỏ `Failed to fetch` và ô **ACCOUNT** hiển thị danh sách ví có `10000 ether`.
   - *(Nếu trình duyệt báo `Failed to fetch`: bấm biểu tượng khóa/cài đặt trước chữ `remix.ethereum.org` trên thanh URL $\rightarrow$ Site settings $\rightarrow$ bật **Allow** cho **Insecure content** và **Local network access** $\rightarrow$ F5 lại).*
   - Mục **CONTRACT:** chọn `FlexLendingVault - FlexLendingVault.sol`.

---

### Bước 3: Kịch bản bấm nút đối chứng trên Remix *(Làm Vault A TRƯỚC $\rightarrow$ Vault B SAU)*

#### 1) Gắn `Vault A` & Kiểm tra chốt chặn chủ động `DebtCeilingExceeded`
1. Dán địa chỉ **`Vault A`** vào ô trắng bên cạnh nút **`At Address`** (xanh dương) $\rightarrow$ bấm **`At Address`**.
2. Xổ xuống mục `FLEXLENDINGVAULT` vừa hiện bên dưới:
   - Bấm các nút xanh `ltvBps`, `ltBps`, `debtCeilingUsd6`, `getUniswapSpotPriceUsd8` để xem cấu hình từ App và giá pool sau cú sập.
3. Đổi **ACCOUNT** trên cùng sang **Ví 2 (`0x7099...` — `Account #1`)**.
4. Mở nút cam **`depositAndBorrow`**, copy đúng cặp `wethAmount` và `borrowUsdc6` từ dòng **`Input vuot tran Vault A`** do PowerShell vừa in ra ở bước `npm run remix-setup` (ví dụ `wethAmount` tương ứng số WETH của `Account #1` và `borrowUsdc6` vượt trần `debtCeilingUsd6` của `Vault A`).
5. Bấm **`transact`** $\rightarrow$ Terminal hiện dấu **X đỏ** kèm lỗi **`DebtCeilingExceeded`** (chứng minh chốt chặn trần vay hoạt động ngay khi mở vị thế).

#### 2) Thanh lý `Vault A` (Tuân thủ tham số App $\rightarrow$ `$0` Nợ xấu)
1. Đổi **ACCOUNT** trên cùng sang **Ví 3 (`0x3C44...` — `Account #2` Liquidator)**.
2. Mở nút cam **`liquidate`**, dán địa chỉ **`Account #3` (`safeBorrower`)** từ PowerShell $\rightarrow$ bấm **`transact`**.
3. Bấm 2 nút xanh **`totalDebtUsd6`** và **`totalBadDebtUsd6`** $\rightarrow$ cả hai đều bằng **`0`** *(thanh lý qua Uniswap V3 bật `Dynamic CF 100%`, trả sạch nợ, `Bad Debt = $0`)*.

#### 3) Gắn `Vault B` & Thanh lý kịch bản Vượt trần ($\rightarrow$ Vỡ nợ hàng triệu USD)
1. Kéo lên dán địa chỉ **`Vault B`** vào ô **`At Address`** $\rightarrow$ bấm **`At Address`**.
2. Giữ nguyên **ACCOUNT** là **Ví 3 (`0x3C44...` — `Account #2`)**.
3. Trong `FLEXLENDINGVAULT` mới của `Vault B`, mở nút **`liquidate`**, dán địa chỉ **`Account #4` (`unsafeBorrower`)** $\rightarrow$ bấm **`transact`**.
4. Mở dòng log giao dịch dưới Terminal (mục `logs` $\rightarrow$ `Liquidated`) và bấm nút xanh **`totalBadDebtUsd6`**:
   - `realizedSlippageBps`: trượt giá nhảy vọt rất cao (hàng nghìn `bps`).
   - `totalBadDebtUsd6`: phát sinh **nợ xấu hơn 10 triệu USD** do lệnh thanh lý quá lớn đập thủng độ sâu pool Uniswap V3.

---

## 5. Reset & Kết thúc

- **Chạy lại lượt demo mới:** Giữ nguyên PowerShell 1 (`npx hardhat node`), vào PowerShell 2 chạy lại:
  ```powershell
  cd "d:\BTL Blockchain\sandbox"
  npm run remix-setup
  npm run remix-crash
  ```
- **Tắt sandbox sau khi xong:** Nhấn `Ctrl + C` ở PowerShell 1 để dừng node và giải phóng RAM.

## 6. Xử lý lỗi thường gặp

- **`Missing script: "validate"` / `"remix-setup"`:** Bạn đang đứng ở `d:\BTL Blockchain` — cần chạy `cd "d:\BTL Blockchain\sandbox"` trước.
- **`Could not connect to http://127.0.0.1:8545`:** Kiểm tra PowerShell 1 xem `npx hardhat node` đã khởi động xong chưa.
- **Lỗi gọi Binance ở `export_engine_params.py`:** Dùng `python -X utf8 sandbox/export_engine_params.py --offline`.
- **Nếu sửa file Solidity `contracts/FlexLendingVault.sol`:** Chạy `npm run compile` trước khi chạy `npm run validate` hoặc `npm run remix-setup`.
