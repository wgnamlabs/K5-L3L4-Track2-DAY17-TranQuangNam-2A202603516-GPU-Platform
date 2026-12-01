# Nhật ký Tối ưu GPU · S1

## 1. Bảng tổng hợp các lượt đo (`python run.py s1 report`)

| Tag | Thay đổi chính (1 bước/lượt) | Train img/s | Train speed-up | Loss tail | Infer img/s | Infer speed-up | p50 / p95 (ms) | Cold start (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Starter gốc (`batch=16`, `workers=0`, PIL CPU, fp32) | 640.7 | 1.00× | 1.8060 | 2,265.3 | 1.00× | 3.60 / 6.16 | 0.21 | 1.0000 |
| `workers2` *(không giúp)* | `NUM_WORKERS=2`, `pin_memory=True`, `persistent_workers=True` | 606.0 | **0.95×** | 1.8993 | 2,637.2 | 1.16× | 4.88 / 7.44 | **6.19** | 1.0000 |
| `batch64` | Revert `NUM_WORKERS=0`; tăng `BATCH_SIZE=64`, `INFER_BATCH=256` | 1,326.8 | 2.07× | 1.6194 | 2,752.4 | 1.21× | 10.90 / 12.59 | 0.26 | 1.0000 |
| `gpuprep` | Trả tensor `uint8` 32×32 từ RAM; resize 64×64 & normalize trên GPU | 2,057.4 | 3.21× | 1.6555 | 8,579.4 | 3.79× | 12.20 / 12.91 | 0.20 | 0.9975 |
| `amp_fp16` *(không giúp cho train)* | Bật AMP fp16 + `channels_last` + **`cudnn.benchmark=True`** | 764.4 | **1.19×** | 1.6171 | 10,477.5 | 4.63× | 5.16 / **35.00** | **3.96** | 0.9980 |
| `amp_nobench` | Giữ AMP fp16 + `channels_last`, **tắt `cudnn.benchmark`** | 2,816.6 | 4.40× | 1.6511 | 16,216.7 | 7.16× | 5.23 / 6.22 | 0.17 | 0.9950 |
| `batch_slice` *(export)* | Thay `DataLoader` từng mẫu bằng `_TensorBatchLoader` cắt batch trực tiếp | **2,955.1** | **4.61×** | **1.6897** | **42,741.1** | **18.87×** | **4.99 / 6.09** | **0.15** | **0.9985** |

---

## 2. Phân tích từng lượt theo nút thắt

### 0) `baseline` — Profile trước khi sửa
- **Profile (`results/s1/profile_baseline_summary.json`):**
  - `waiting for data`: **6.76 ms/step** (~24.6%)
  - `move+compute`: **20.76 ms/step** (~75.4%)
- **Nhận định:** Với `BATCH_SIZE = 16`, một epoch phải chạy 625 step. GPU RTX 5060 bị bỏ đói vì batch quá nhỏ (chi phí launch kernel, optimizer step và sync `loss.item()` mỗi step chiếm phần lớn), đồng thời CPU phải giải nén PIL `resize` + `ToTensor` + `Normalize` tuần tự trên luồng chính trước mỗi batch.

### 1) `workers2` — Thay đổi KHÔNG giúp ích (thậm chí làm chậm)
- **Nút thắt định nhắm tới:** Thời gian `waiting for data` (6.76 ms/step) chạy nối tiếp trước compute.
- **Thay đổi:** Đặt `NUM_WORKERS = 2`, `pin_memory = True`, `persistent_workers = True`.
- **Số trước → sau:** Train giảm `640.7 → 606.0 img/s` (`0.95×`), epoch chậm đi `15.6s → 16.5s`; Infer chỉ nhích `2,265 → 2,637 img/s`, nhưng **`cold_start_s` tăng 29× từ `0.21s → 6.19s`**.
- **Vì sao không giúp ích:** Trên Windows, PyTorch `DataLoader` bắt buộc dùng start method **`spawn`** (không có `fork`). Mỗi worker mới phải khởi động lại tiến trình Python, import lại toàn bộ `torch`/`torchvision`/`numpy`, đọc lại file `data/cifar10k.npz` (34 MB) từ đĩa và serialize từng batch qua IPC giữa các process. Với dataset nhỏ đã nằm gọn trong RAM và epoch ngắn (~15s), chi phí spawn + IPC lớn hơn phần thời gian chuẩn bị dữ liệu tiết kiệm được. Do đó mình **revert `NUM_WORKERS = 0`** ở bước tiếp theo.

### 2) `batch64` — Giải phóng GPU khỏi kernel launch overhead
- **Nút thắt thấy ở `baseline`:** `move+compute = 20.76 ms/step` với `BATCH_SIZE = 16` quá nhỏ.
- **Thay đổi:** Quay lại `NUM_WORKERS = 0` (giữ `pin_memory=True`), tăng `BATCH_SIZE = 64` và `INFER_BATCH = 256`.
- **Số trước → sau:** Train tăng **`640.7 → 1,326.8 img/s` (`2.07×`)**, `loss_tail_mean` cải thiện `1.8060 → 1.6194`; Infer tăng `2,265.3 → 2,752.4 img/s` (`1.21×`), p95 tăng `6.16 → 12.59 ms` (vì mỗi batch giờ có 256 ảnh thay vì 16 ảnh).
- **Profile lại (`results/s1/profile_batch64_summary.json`):**
  - `waiting for data`: nhảy vọt lên **25.12 ms/step** (**49.3% tổng thời gian step**!)
  - `move+compute`: **25.85 ms/step** (50.7%).
  - **Kết luận từ profile:** Khi batch tăng 4×, tiền xử lý PIL trên CPU trở thành nút thắt mới chiếm gần một nửa thời gian train và kìm hãm toàn bộ tốc độ infer (đặc biệt vì PIL + `ToTensor` chạy từng ảnh trên CPU rồi gửi `float32` 64×64 qua PCIe).

### 3) `gpuprep` — Chuyển tiền xử lý lên GPU & giảm 16× băng thông PCIe
- **Nút thắt thấy ở `profile_batch64`:** `waiting for data = 25.12 ms/step` (PIL resize + float32 transfer).
- **Thay đổi:** Giữ toàn bộ `x` dạng tensor `uint8` `(N, 3, 32, 32)` trong RAM; `DataLoader` chỉ index tensor thay vì gọi PIL; chuyển tensor `uint8` 32×32 qua PCIe (`non_blocking=True`) rồi thực hiện `F.interpolate(..., size=(64,64), mode="bilinear")` và `(x/255 - mean)/std` theo batch trên GPU.
- **Số trước → sau:**
  - Train tăng `1,326.8 → 2,057.4 img/s` (**`3.21×` baseline**).
  - Infer tăng nhảy vọt **`2,752.4 → 8,579.4 img/s` (`3.79×` baseline)**, `agreement = 0.9975` (≥ 0.98).
- **Vì sao hiệu quả:** Bỏ hoàn toàn vòng lặp PIL trong Python; dung lượng truyền qua PCIe giảm từ `64×64×3×4 bytes` (49 KB/ảnh) xuống `32×32×3×1 bytes` (3 KB/ảnh, nhỏ hơn **16×**), và GPU resize song song cả batch trong vài trăm micro-giây.

### 4) `amp_fp16` — Trường hợp KHÔNG giúp ích cho train vì `cudnn.benchmark = True`
- **Nút thắt định nhắm tới:** Tăng tốc phần tính toán ResNet-18 bằng FP16 Tensor Core trên Blackwell (`sm_120`).
- **Thay đổi:** Bật `torch.autocast("cuda", fp16)` + `GradScaler`, `model.half()` + `channels_last`, bỏ sync `.item()` mỗi step, **và bật `torch.backends.cudnn.benchmark = True`**.
- **Số trước → sau:** Train **tụt mạnh `2,057.4 → 764.4 img/s` (`1.19×` baseline)**! Infer tăng `8,579 → 10,477 img/s`, nhưng `cold_start_s` vọt lên **`3.96s`** và **`p95` vọt lên `35.00 ms`**!
- **Vì sao:** `cudnn.benchmark = True` khiến cuDNN phải chạy thuật toán tìm kiếm (autotune) nhiều kernel convolution mỗi khi gặp **kích thước batch hoặc shape mới**. Vì `10,000 % 64 = 16` và `2,000 % 256 = 208` (batch cuối lẻ), cả train lẫn infer đều phải trả chi phí autotune ngay trong lượt đo duy nhất (`train` 1 epoch không có warmup nên trả trọn ~8s autotune; `infer` pass 1 trả `cold 3.96s` và pass 2 có batch cuối 208 bị autotune lại gây spike `p95 = 35.00 ms`).

### 5) `amp_nobench` — Tắt `cudnn.benchmark`, giữ FP16 + `channels_last`
- **Thay đổi:** Gỡ bỏ `torch.backends.cudnn.benchmark = True`, giữ nguyên AMP FP16 + `GradScaler` + `channels_last` + `set_to_none=True` + chỉ `.item()` sau khi hết epoch.
- **Số trước → sau:**
  - Train tăng bùng nổ `764.4 → 2,816.6 img/s` (**`4.40×` baseline**, epoch chỉ còn 3.6s).
  - Infer tăng **`8,579 → 16,216.7 img/s` (`7.16×` baseline)**, `p95` giảm mạnh từ `35.00 → 6.22 ms`, `cold_start_s` về lại **`0.17s`**, `agreement = 0.9950`.

### 6) `batch_slice` *(bản export cuối cùng vào `results/s1.json`)* — Loại bỏ overhead Python của `DataLoader` từng mẫu
- **Nút thắt còn lại:** Dù tính toán trên GPU rất nhanh (~5 ms/batch 256 ảnh), `DataLoader` vẫn gọi `__getitem__` 10,000 lần và `default_collate` copy/stack từng tensor trên CPU ở mỗi epoch.
- **Thay đổi:** Thay `DataLoader` bằng `_TensorBatchLoader` giữ tensor `(N, 3, 32, 32)` pinned sẵn trong RAM (hoặc CPU tensor nếu không có CUDA) và cắt lát theo batch `x[i:i+B]` bằng thao tác vector hóa.
- **Số trước → sau:**
  - Train: `2,816.6 → 2,955.1 img/s` (**`4.61×` baseline**, `epoch = 3.4s`, `loss_tail_mean = 1.6897`).
  - Infer: **`16,216.7 → 42,741.1 img/s` (`18.87×` baseline!)**, `p50 = 4.99 ms`, `p95 = 6.09 ms`, `cold_start_s = 0.147s`, `agreement = 0.9985`.

---

## 3. Trả lời câu hỏi tự kiểm (để sẵn sàng vấn đáp 2 phút)

1. **Nếu chỉ được sửa một thứ duy nhất, chọn thứ gì?**
   - Ở `baseline`, sửa **`BATCH_SIZE = 64` / `INFER_BATCH = 256`** (hoặc `gpuprep`) vì `profile_baseline` cho thấy `move+compute` chiếm 75% (20.8 ms/step) do batch 16 quá nhỏ không khai thác được GPU; nhưng sau khi tăng batch thì `profile_batch64` chứng minh CPU PIL resize chiếm tới ~50% (25.1 ms/step) và nếu chỉ giữ 1 thay đổi cho inference throughput thì `gpuprep` giúp bỏ CPU resize + giảm 16× PCIe transfer.
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho SLO 200 ms ở S3?**
   - Khi tăng `INFER_BATCH` từ `16 → 256`, throughput tăng nhưng **p95 latency mỗi batch tăng** (`3.60/6.16 ms → 10.90/12.59 ms` ở `batch64` fp32). Sau khi tối ưu `gpuprep + fp16 + batch_slice`, ngay cả batch 256 cũng chỉ mất `p95 = 6.09 ms` kernel forward. Trong S3 với **SLO p95 = 100 ms**, mình chọn dynamic micro-batch tối đa `64` với timeout `10 ms` để giữ queuing + batching + forward < 20–30 ms, đảm bảo dư biên an toàn rất lớn dưới SLO.
3. **Cold start đo được là bao nhiêu giây, gồm những phần nào?**
   - Trong `results/s1.json`, `T_cold_s = 0.147 s`, bao gồm: khởi tạo `ResNet-18` trên CPU, `load_state_dict`, chuyển trọng số sang GPU ở định dạng `channels_last` + `half()`, cấp phát CUDA allocator và chạy batch suy luận đầu tiên (vì không dùng `torch.compile` hay `cudnn.benchmark`). Trong môi trường Kubernetes thực tế (S3), cần cộng thêm thời gian kéo image + khởi tạo container + CUDA runtime (~15–20 s).
