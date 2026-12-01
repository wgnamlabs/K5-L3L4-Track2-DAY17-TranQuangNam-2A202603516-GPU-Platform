# Phân tích Thực nghiệm Cụm Worker & Autoscaler · S2

---

## 1. Dự đoán ban đầu vs Số đo thực tế (12 ô Matrix, `n_workers = 8`)

File dự đoán `submission/s2/predictions.yaml` đã được tạo và lưu **trước** khi chạy `python run.py s2 matrix` (`predictions_mtime < matrix.time`, `sha256: f64f0ded841324a2`).

| Workload | Mode | Dự đoán | Đo thực tế | Thời gian (s) | Nhận xét / Giải thích ô sai lệch |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần) | `sequential` | 1.00× | **1.00×** | 1.46s | Mốc tuần tự chuẩn |
| **W1** (Python thuần) | `threads` | 1.0× | **1.06×** | 1.38s | **Khớp:** Code Python thuần giữ **GIL**, 8 thread chỉ luân phiên chạy trên 1 core tại một thời điểm (~1×). |
| **W1** (Python thuần) | `processes` | 5.5× | **3.23×** | 0.45s | **Đoán cao hơn thực tế (5.5× → 3.23×):** Dưới `spawn` trên Windows, tạo mới 8 process con mất đáng kể thời gian khởi tạo interpreter + import module + pickle/IPC cho tổng workload chỉ ~1.46s (`0.45s` là tổng cả thời gian spawn pool, trong đó thời gian tính thuần ít hơn nhiều). |
| **W1** (Python thuần) | `async` | 1.0× | **1.02×** | 1.43s | **Khớp:** Coroutine CPU-bound chạy trong 1 event loop đơn luồng, không có `await` nhường CPU. |
| **W2** (`sha256` 160 MB) | `sequential` | 1.00× | **1.00×** | 1.30s | Mốc tuần tự chuẩn |
| **W2** (`sha256` 160 MB) | `threads` | 6.5× | **8.00×** | 0.16s | **Nhanh hơn dự đoán (6.5× → 8.00×):** Hàm C `hashlib.sha256` nhả GIL hoàn toàn khi băm mỗi block 1 MB trên máy có 24 luồng CPU, không tốn chi phí spawn process như `processes` nên gần đạt lý tưởng 8.00×. |
| **W2** (`sha256` 160 MB) | `processes` | 4.5× | **3.51×** | 0.37s | **Đoán hơi cao (4.5× → 3.51×):** Tương tự W1, thời gian xử lý thuần với 8 process chỉ ~0.16s, nhưng cộng thêm ~0.21s chi phí khởi tạo `spawn` pool 8 process nên speed-up tổng thể giảm còn 3.51×. |
| **W2** (`sha256` 160 MB) | `async` | 1.0× | **0.99×** | 1.32s | **Khớp:** Hàm đồng bộ chạy nối tiếp trong event loop. |
| **W3** (IO 60 ms) | `sequential` | 1.00× | **1.00×** | 6.93s | Mốc tuần tự chuẩn (96 task × ~72 ms) |
| **W3** (IO 60 ms) | `threads` | 7.5× | **8.51×** | 0.81s | **Nhanh hơn chút so với 8×:** Do `sequential` có overhead tạo/đóng 96 socket tuần tự (~6.93s > 5.76s), còn 8 thread chạy gối đầu chồng lấp toàn bộ thời gian chờ socket nên đạt 8.51×. |
| **W3** (IO 60 ms) | `processes` | 5.5× | **6.63×** | 1.05s | **Nhanh hơn dự đoán (5.5× → 6.63×):** Vì `W3` kéo dài 6.93s nên chi phí `spawn` (~0.23s) chỉ chiếm tỷ lệ nhỏ (~3.3% của 6.93s), giữ được speed-up khá cao. |
| **W3** (IO 60 ms) | `async` | 7.8× | **8.38×** | 0.83s | **Khớp xu hướng (~8×):** `asyncio.Semaphore(8)` cho phép 8 coroutine chờ IO đồng thời trên 1 thread với overhead cực thấp. |

### Lỗi `spawn` và `pickle` đã xử lý
- `lab/s2/demo_spawn.py`: Đặt `mp.set_start_method("spawn", force=True)` và khối tạo `ProcessPoolExecutor` ra top-level khiến mỗi process con khi import lại module đều tiếp tục spawn đệ quy → lỗi `BrokenProcessPool`. Đã bọc trong `if __name__ == "__main__":` mà vẫn giữ nguyên `spawn`.
- `lab/s2/executors.py`: `run_processes` dùng `lambda t: fn(*t)` không pickle được qua `spawn` → sửa sang `mp.get_context("spawn")` và `ex.submit(fn, *t)` giữ đúng thứ tự. `run_async` dùng `asyncio.Semaphore(n)` + `asyncio.gather`.

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Số liệu từ `results/s2/scale_w1_processes.json` (`python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`):

| `n` processes | Thời gian (s) | Speed-up đo được $S(n)$ | Hiệu suất $S(n)/n$ |
|---:|---:|---:|---:|
| 1 | 1.696s | 1.00× | 100% |
| 2 | 0.901s | 1.88× | 94% |
| 4 | 0.560s | 3.03× | 76% |
| 8 | 0.404s | 4.20× | 52% |

- **Fit định luật Amdahl** $S(n) = \frac{1}{s + (1-s)/n}$ trên các điểm đo được:
  - **$s \approx 0.126$ (~12.6% phần nối tiếp / không song song hóa được)**, sai số RMS = `0.100`.
  - **Trần lý thuyết $1/s \approx 7.94\times$**.
- **Phần không song song được là gì?** Trong thí nghiệm này không phải thuật toán W1 có đoạn nối tiếp, mà chính **chi phí khởi tạo process theo `spawn` trên Windows, import module ở từng worker, serialize/unserialize `Future` qua pipe, và sự tranh chấp/khác biệt xung nhịp giữa P-core & E-core trên CPU laptop** đóng vai trò là phần nối tiếp cố định (~0.20–0.25s). Khi `n` tăng lên 8, thời gian tính song song chỉ còn ~0.18s nên phần overhead ~0.22s chiếm hơn một nửa tổng thời gian (`eff = 52%`).

---

## 3. Chia dữ liệu (`shard.py`)

- **Hai lỗi ban đầu:**
  1. `hash(key) % n` trong Python dùng `PYTHONHASHSEED` ngẫu nhiên riêng cho mỗi process `spawn`, làm mỗi worker ánh xạ cùng một mã kiện sang rank khác nhau → xảy ra cả **mất kiện** và **trùng kiện**.
  2. `shard_key` chỉ lấy mã kho (`parcel_id.split("-")[0]`), trong khi kho `"HCM"` chiếm 9/20 tổng số kiện → gây **lệch tải nặng**.
- **Cách sửa & kết quả (`results/s2/shard.json`):**
  - Dùng toàn bộ `parcel_id` (`HCM-0042-0000137`) làm khóa chia và băm tất định bằng `hashlib.blake2b(..., digest_size=8)`.
  - Kết quả với 6,000 kiện trên 4 process: `rank 0 = 1495`, `rank 1 = 1526`, `rank 2 = 1502`, `rank 3 = 1477`; **`processed_once = 6000`, `duplicates = 0`, `missing = 0`, `imbalance = 1.02×`** (≤ 1.25×).

---

## 4. So sánh Autoscaler: `policy_cpu` (A) vs `policy_queue` (B)

Chạy mô phỏng từ `results/s2.json` trên seed cá nhân (`seed = 1362`, `T_cold_s = 0.147s` lấy từ `results/s1.json`):

| Chỉ số | Policy A (`policy_cpu`) | Policy B (`policy_queue`) | Chênh lệch |
|---|---:|---:|---|
| `p95_wait_s` | **212.0 s** | **2.0 s** | Giảm **106×** (đạt đúng SLO 2s) |
| `slo_violation_rate` | **96.71%** | **0.46%** | Gần như không còn vi phạm SLO |
| `worker_seconds` | 298.0 | 595.0 | Tăng 2× chi phí worker để đáp ứng burst |
| `late_task_seconds` | 254,226.0 | **11.0** | Giảm >23,000× độ trễ dồn |
| **Tổng `cost`** | **51,143.2** | **597.2** | **Rẻ hơn 85.6× tổng chi phí** |
| `scale_changes` | 0 | 9 | A đứng im hoàn toàn ở 1 worker |

### Đánh giá trên `T_cold_s` lớn (10s – 40s, public seeds `[11, 12, 13]` trong `grader/evaluate.py`)
Kiểm tra `policy_queue` trên 6 kịch bản `seed/cold_s` của bộ chấm công khai:
- `11/10`: cost `749.6` vs ref `886.6` (**0.845×**), `p95 = 2.0s`
- `11/40`: cost `7144.6` vs ref `9108.2` (**0.784×**), `p95 = 23.0s`
- `12/10`: cost `703.6` vs ref `1223.6` (**0.575×**), `p95 = 5.0s`
- `12/40`: cost `7967.6` vs ref `9578.2` (**0.832×**), `p95 = 27.0s`
- `13/10`: cost `618.6` vs ref `776.8` (**0.796×**), `p95 = 3.0s`
- `13/40`: cost `5171.4` vs ref `6558.6` (**0.788×**), `p95 = 23.0s`

**Giải thích cơ chế:**
- **Vì sao `policy_cpu` thất bại:** Workload IO-bound (`CPU_PER_BUSY = 0.15`) khiến ngay cả khi worker bận 100%, CPU chỉ báo tối đa `15%` — luôn thấp hơn `target = 60%` nên HPA không bao giờ scale lên quá 1 worker, dẫn tới hàng đợi phình tới 1,764 việc (`p95 = 212s`).
- **Vì sao `policy_queue` hoạt động tốt:** Ước lượng arrival rate từ bảo toàn hàng đợi `ready * capacity + Δwaiting / dt` (khi `waiting > 0`), kết hợp xả backlog `waiting` trong cửa sổ quyết định, tính cả `starting` workers vào tổng công suất đang khởi động để **không spawn trùng lặp** trong lúc chờ `T_cold`, và giữ cửa sổ stabilization scale-down tỉ lệ theo `cold_s` (không hạ worker khi `waiting > 0`) để không phá bỏ tiến trình worker đang khởi động hay phải trả lại cold start.
