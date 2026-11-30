# Aether Hardhat Mainnet Fork Sandbox

Thư mục này tạo môi trường **Ethereum Mainnet Fork** cục bộ bằng Hardhat (miễn phí, chạy trên Node.js, không cần Docker) để kiểm chứng vòng kín giữa **Python Quantitative Risk Engine** và **Smart Contract thực thi thanh lý trên pool Uniswap V3 & Chainlink Oracle thật**.

## Cấu trúc
- `contracts/FlexLendingVault.sol`: Hợp đồng vay tối giản (thế chấp `WETH`, vay `USDC` đại diện `1 FLEX = $1`), nhận bộ tham số `(LTV, LT*, LB*, Debt Ceiling*, Dynamic Close Factor)` từ Python và gọi thẳng Uniswap V3 `SwapRouter` (`0.30%` pool) khi thanh lý.
- `export_engine_params.py`: Chạy mô hình V4 Python để xuất bộ tham số tối ưu và đường cong `QuoterV2` ra `sandbox/last_params.json`.
- `scripts/validate_on_fork.js`: Tự động fork Mainnet qua `ALCHEMY_URL` trong `.env`, kiểm tra chốt chặn `DebtCeilingExceeded`, rồi chạy 2 kịch bản đối chứng dưới cú sập giá pool Uniswap V3 thật.
- `scripts/setup_remix_demo.js` & `scripts/crash_remix_pool.js`: Dựng sẵn cặp **Vault A (An toàn theo App)** vs **Vault B (Vượt trần)** và xả giá pool thật để demo bấm từng nút trên Remix IDE.

## 1. Chạy kiểm chứng tự động (1 lệnh)
```powershell
# Xuất tham số mới nhất từ Python (thêm --offline nếu không gọi API)
cd "d:\BTL Blockchain"
python -X utf8 sandbox/export_engine_params.py

# Chạy kiểm chứng A vs B trên Hardhat Mainnet Fork (tự bật, in kết quả rồi tự tắt)
cd "d:\BTL Blockchain\sandbox"
npm run validate
```

## 2. Chạy Demo trực quan bấm nút trên Remix IDE
```powershell
# Terminal 1 (Giữ nguyên không tắt): Bật node Mainnet Fork cục bộ tại http://127.0.0.1:8545
cd "d:\BTL Blockchain\sandbox"
npx hardhat node

# Terminal 2: Dựng sẵn Vault A & Vault B, sau đó xả giá pool Uniswap V3 thật
cd "d:\BTL Blockchain\sandbox"
npm run remix-setup
npm run remix-crash
```
Sau đó mở [remix.ethereum.org](https://remix.ethereum.org), Compile `FlexLendingVault.sol` (`0.8.24`), chọn Environment `Custom - External HTTP Provider` (`http://127.0.0.1:8545`), gắn địa chỉ `Vault A` và `Vault B` vào `At Address` rồi dùng `Account #2` bấm `liquidate` để thấy trực tiếp **Vault A = `$0` nợ xấu** và **Vault B = vỡ nợ hàng triệu USD**.
