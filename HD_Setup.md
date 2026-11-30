# HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY DỰ ÁN (SETUP GUIDE · V4)

> Hỗ trợ chạy trên **macOS** và **Windows** (Yêu cầu Python >= 3.10 và Node.js >= 18 nếu chạy Hardhat Sandbox).

---

## 1. Tải dự án (Clone Repository)

Mở Terminal (macOS) hoặc Command Prompt / PowerShell (Windows) và chạy:

```bash
git clone https://github.com/mnhai/risk-governance-in-lending-digital-asset.git
cd risk-governance-in-lending-digital-asset
```

---

## 2. Tạo và kích hoạt môi trường ảo (Virtual Environment)

### Trên macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Trên Windows
* **PowerShell:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
  *(Nếu gặp lỗi script execution, chạy lệnh: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại).*

* **Command Prompt (cmd):**
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```

---

## 3. Cài đặt thư viện phụ thuộc

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Thiết lập cấu hình môi trường (.env)

Tạo file `.env` từ file mẫu:

* **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```
* **Windows (PowerShell / cmd):**
  ```cmd
  copy .env.example .env
  ```

*(Tùy chọn: Mở file `.env` và điền `ALCHEMY_URL` nếu muốn kết nối RPC Mainnet trực tiếp hoặc chạy Hardhat Mainnet Fork. Nếu không điền hoặc mạng/API bị chặn, hệ thống sẽ thử các RPC công khai dự phòng và giao diện Dashboard hỗ trợ **Chế độ Demo Offline** tự động/chủ động).*

Kiểm tra nhanh kết nối mạng, RPC, Chainlink, Uniswap V3 `QuoterV2` và Binance:
```bash
python test_connection.py
```

---

## 5. Chạy dự án

### Cách 1: Chạy giao diện tương tác (Streamlit Web App — 5 Tabs)
```bash
streamlit run app.py
```
*(Trình duyệt sẽ tự động mở tại địa chỉ `http://localhost:8501`. Bao gồm: Đường biên `(LTV, Max Debt Ceiling*)` + Bản đồ Pha Rủi ro 2D, Điểm Vận Hành & Bảng Đường biên, Độ nhạy rủi ro, Bảng kết quả hợp nhất, và Dữ liệu đầu vào).*

### Cách 2: Chạy trực tiếp từ Terminal (Simulation Pipeline)
* **macOS / Linux:**
  ```bash
  python3 main.py
  ```
* **Windows:**
  ```cmd
  python -X utf8 main.py
  ```

### Cách 3: Chạy kịch bản Stress-Test CP4
```bash
python -X utf8 stress_test_cp4.py
```

### Cách 4: Chạy toàn bộ kiểm thử đơn vị Python (Unit Tests — Offline)
```bash
pytest -q
```
*(Kết quả hiện tại: `81 passed, 8 subtests passed`, gồm `70` test trong `test_model.py` và `11` test V4 trong `test_v4_upgrades.py`).*

### Cách 5: Kiểm chứng Smart Contract trên Hardhat Mainnet Fork Sandbox
```powershell
python -X utf8 sandbox/export_engine_params.py
cd sandbox
npm install
npm run compile
npx hardhat test
npm run validate
```
*(Xem hướng dẫn chi tiết cho Terminal & Remix IDE tại `sandbox/README.md`).*
