# Thiết kế Scale 100× · LogiX-VN Parcel Vision Classifier


## 1. Ứng dụng và Tải

- **Ứng dụng:** Hệ thống thị giác máy tính phân loại ảnh kiện hàng theo thời gian thực (**LogiX-VN Parcel Vision Classifier**), dùng model **ResNet-18 (64×64)** đã tối ưu ở S1 để gán nhãn tuyến/loại kiện hàng ngay khi kiện đi qua camera trên băng chuyền.
- **Đường đi của 1 request:** Camera chụp khung hình JPEG → gửi qua `ingress-api-gateway` → đẩy vào hàng đợi **Redis Stream** (`parcel:infer:queue`) → `cpu-preprocess-worker` decode JPEG, kiểm tra mã vạch/shard và gom batch → `gpu-parcel-classifier` suy luận ResNet-18 FP16 → trả kết quả điều khiển tay gạt băng chuyền (diverter).
- **Giả định tải 100× và nguồn số liệu:**
  - 1 trạm/làn băng chuyền cao điểm xử lý tối đa ~**50 kiện/giây**.
  - Ở quy mô **100×** (100 làn phân loại trên toàn hệ thống LogiX-VN trong khung giờ cao điểm flash-sale 18:00–22:00):
    - **$\lambda_{\text{peak}} = 5,000$ req/s**
    - **Peak-to-avg = $4.0$** ($\lambda_{\text{avg}} = 1,250$ req/s ngoài giờ cao điểm)
    - **SLO `p95 ≤ 100 ms`**: vì kiện hàng di chuyển liên tục trên băng chuyền, lệnh phân loại phải về tới bộ điều khiển tay gạt trước khi kiện đi qua cảm biến kế tiếp.
  - **Kịch bản khi giả định sai:** Nếu lưu lượng thực tế gấp 1.5× ($\lambda = 7,500$ req/s), tầng GPU cần thêm tối đa `ceil(7500 / (4000 * 0.7)) = 3` GPU (tăng từ 2 lên 3 T4); nếu gấp 3× sự kiện mega-sale, bật graceful degradation (bỏ qua các làn phụ chuyển fallback barcode-only hoặc kích hoạt Kueue mượn GPU từ batch pool).

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

1. **Tầng `ingress-api-gateway` (IO-bound):**
   - Dẫn chứng từ **S2 (W3)**: IO-bound chờ mạng đạt **`8.38×` (`async`)** và **`8.51×` (`threads`)** với 8 worker vì thread/coroutine nhả CPU khi chờ socket. Vậy gateway không bị nghẽn CPU nếu dùng async IO + connection pool.
2. **Tầng `cpu-preprocess-worker` (CPU-bound):**
   - Dẫn chứng từ **S1 (`profile_batch64`)**: khi tăng batch lên 64/256, việc decode/resize trên CPU bằng PIL chiếm **25.12 ms/step (49.3% tổng thời gian)** và kìm hãm infer chỉ còn `2,752 img/s`. Khi bỏ PIL từng ảnh và chuyển resize/normalize lên GPU (`gpuprep`), infer nhảy lên `8,579 img/s` (và `42,741 img/s` với `batch_slice`).
   - Dẫn chứng từ **S2 (`scale_w1_processes.json`)**: xử lý Python thuần (`W1`) có phần nối tiếp Amdahl **$s \approx 0.126$** (ở `n=4` hiệu suất đạt `76%`, `S(4)=3.03×`; lên `n=8` tụt còn `52%`, `S(8)=4.20×`). Do đó mỗi pod preprocess chỉ chạy **4 worker process** để tránh hiệu suất giảm dần, và scale ngang bằng nhiều pod (`2 → 8` pod).
3. **Tầng `gpu-parcel-classifier` (GPU-bound):**
   - Dẫn chứng từ **S1 (`results/s1.json`)**: `X_gpu_img_s = 42,741.07 img/s`, `p50 = 4.99 ms`, `p95 = 6.09 ms` (`batch = 256`), `T_cold_s = 0.147 s` trên RTX 5060 FP16 `channels_last`.
   - Trong production thực tế (dùng GPU T4 phổ thông trên cloud, dynamic micro-batch `64` với timeout `10 ms` để giữ SLO, cộng chi phí deserialize/gRPC), công suất bền vững thận trọng cho 1 replica T4 là **`X = 4,000 req/s`** (~9.4% mức benchmark tổng hợp trên RTX 5060), độ trễ trong tầng `W = 0.016 s` (10 ms gom batch + 6 ms forward).

---

## 3. Sizing (Áp dụng công thức & Định luật Little)

Với $\lambda_{\text{peak}} = 5,000$ req/s, $\rho = 0.7$, `load_share = 1.0` ở cả 3 tầng:

| Tầng | Bound | $X$ (req/s) | $\rho$ | `replicas_peak` $= \lceil \lambda / (X \rho) \rceil$ | `replicas_min` | $W$ (s) | $L = \lambda W$ (in-flight) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ingress-api-gateway` | `io` | 1,000 | 0.7 | $\lceil 5000 / 700 \rceil = \mathbf{8}$ | 2 | 0.015 | **75.0** |
| `cpu-preprocess-worker` | `cpu` | 1,000 | 0.7 | $\lceil 5000 / 700 \rceil = \mathbf{8}$ | 2 | 0.012 | **60.0** |
| `gpu-parcel-classifier` | `gpu` | 4,000 | 0.7 | $\lceil 5000 / 2800 \rceil = \mathbf{2}$ | 1 | 0.016 | **80.0** |

- **Headroom khi cold start ($\lambda \cdot T_{\text{cold}}$):**
  - Dù thời gian load trọng số model ở S1 rất nhanh (`T_cold_s = 0.147 s` → `5000 × 0.147 ≈ 734` ảnh), nhưng thời gian khởi động **1 pod Kubernetes GPU mới** (pull/start container + CUDA init + readinessProbe) là **`T_cold_pod = 20 s`**.
  - Nếu để `replicas_min = 0` và scale từ 0 lúc cao điểm: `λ_peak × T_cold_pod = 5,000 × 20 = 100,000` request bị dồn ứ (vỡ ngay SLO 100 ms!). Vì vậy bắt buộc giữ **`replicas_min = 1`** GPU (`1 × 4,000 × 0.7 = 2,800 req/s`, thừa sức gánh mức trung bình `1,250 req/s` và hấp thụ burst trong lúc pod thứ 2 khởi động).
- *(Ghi chú: Ứng dụng dùng ResNet-18 ~45 MB FP16, không phải LLM nên không cần tính KV cache; VRAM sử dụng < 1.2 GB trên card 16 GB).*

---

## 4. Kiến trúc & Tín hiệu Scale

```mermaid
flowchart LR
  CAM["100 Camera Lanes\n(5,000 req/s peak)"] --> GW["Tier 1: ingress-api-gateway\nDeployment (IO async)\n2..8 pods · HPA concurrency"]
  GW -->|"shard bằng blake2b\n(từ S2)"| Q[("Redis Streams\nparcel:infer:queue")]
  Q --> PP["Tier 2: cpu-preprocess-worker\nDeployment (4 procs/pod)\n2..8 pods · KEDA queue_depth"]
  PP -->|"batch ≤ 64, timeout 10ms\nuint8 tensor"| GPU["Tier 3: gpu-parcel-classifier\nInferenceService (T4 FP16)\n1..2 pods · KEDA queue_depth"]
  GPU -->|"nhãn tuyến < 100ms p95"| DIV["Bộ điều khiển tay gạt\n& Prometheus / Alerts"]
```

- **Lựa chọn loại workload:** `Deployment` cho ingress và preprocess worker; `InferenceService` (hoặc Deployment GPU chuyên dụng kèm Service + readinessProbe) cho tầng model. Không dùng serverless vì cold start theo request sẽ làm vỡ SLO 100 ms.
- **Tại sao KHÔNG dùng CPU HPA cho tầng GPU (và tầng queue worker)?**
  - Dẫn chứng trực tiếp từ **S2 (`results/s2.json`)**: với tác vụ chờ IO hoặc chờ GPU/queue, `policy_cpu` nhìn thấy CPU chỉ ~15% và **không scale**, gây `p95_wait_s = 212.0 s` (`cost = 51,143.2`). Khi đổi sang `policy_queue` (KEDA scale theo **`queue_depth`** của Redis Stream), `p95_wait_s` giảm còn **`2.0 s`** (`cost = 597.2`). Tầng ingress dùng `concurrency` (active connections), còn tầng preprocess & GPU đều scale theo **`queue_depth`**.

---

## 5. GPU: Loại nào, Số lượng, Chia sẻ & Quota

- **Loại & số lượng GPU:** **NVIDIA T4 (16 GB VRAM, `sm_75`, hỗ trợ FP16 Tensor Core)** — tối đa **2 GPU** (`replicas_peak = 2`, `replicas_min = 1`). Không chọn H100/A100 vì ResNet-18 64×64 ở mức `5,000 req/s` chỉ tốn < 1.2 GB VRAM và bị giới hạn bởi latency/batch nhỏ hơn là FLOPS khổng lồ.
- **Chế độ chia sẻ GPU:** Chọn **`dedicated`** (`nvidia.com/gpu: 1` nguyên) cho serving thực tế ở cao điểm để tránh nhiễu jitter p95 (không dùng time-slicing cho serving real-time dưới SLO 100 ms; MIG cũng không có trên T4).
- **Quota giữa các team (Kueue):** Dùng **Kueue** (`LocalQueue: logix-serving-queue` trỏ vào `ClusterQueue` trong manifest `03`) cấp **guaranteed quota = 2 T4** cho serving ưu tiên cao (`priorityClass: high`), đồng thời cho phép team training/batch ban đêm **mượn 1 GPU nhàn rỗi** ngoài giờ cao điểm với **preemption** (thu hồi ngay khi serving cần scale từ 1 lên 2).

---

## 6. Giải thích các Manifest Kubernetes (`submission/s3/manifests/`)

1. [01-gpu-inference-deployment.yaml](manifests/01-gpu-inference-deployment.yaml): Định nghĩa `Deployment` `logix-classifier-gpu` (`nvidia.com/gpu: 1` số nguyên, env `fp16` + `channels_last` + `INFER_BATCH_MAX=64`) kèm `startupProbe`, `readinessProbe` (`/ready` chỉ pass sau khi model load xong + warmup), `RollingUpdate` (`maxUnavailable: 0`) và `Service` ClusterIP.
2. [02-gpu-autoscaler-keda.yaml](manifests/02-gpu-autoscaler-keda.yaml): Định nghĩa KEDA `ScaledObject` cho tầng GPU (`minReplicaCount: 1`, `maxReplicaCount: 2`), trigger theo `redis-streams` (`queue_depth`, `pendingEntriesCount: "64"`), kèm `stabilizationWindowSeconds: 60` khi scale-down (tránh giật cold start như bài học ở S2).
3. [03-preprocess-and-quota.yaml](manifests/03-preprocess-and-quota.yaml): Định nghĩa `Deployment` `logix-preprocess-worker` (`2..8` pod, `WORKERS_PER_POD=4`), `HorizontalPodAutoscaler` (`70% CPU` vì đây là tầng CPU-bound), và Kueue `LocalQueue` quản lý quota GPU.

---

## 7. Khi nó hỏng (3 tình huống đặc thù ứng dụng)

1. **Camera gửi ảnh JPEG hỏng/mờ hoặc mất kết nối mạng cục bộ tại trạm:**
   - *Phát hiện:* Metric `softmax_confidence < 0.60` hoặc `decode_error_rate > 2%` trong cửa sổ 1 phút trên Prometheus.
   - *Phản ứng:* Tự động gán nhãn fallback đẩy kiện hàng vào làn `manual-recheck` (thay vì đẩy nhầm tuyến) và bắn cảnh báo tới đội vận hành trạm camera đó.
2. **Tăng đột biến 3× giờ mega-sale trong lúc pod GPU thứ 2 đang cold start (~20s):**
   - *Phát hiện:* `redis_stream_oldest_pending_age_s > 0.05 s` hoặc `queue_depth > 250` trong 10 giây.
   - *Phản ứng:* KEDA kích hoạt scale-up ngay theo `queue_depth`; worker giảm `BATCH_TIMEOUT_MS` từ `10 ms` xuống `5 ms` và drop/chuyển fallback các frame có `age > 80 ms` (load shedding trước khi lỡ SLO tay gạt).
3. **Nghẽn VRAM / lỗi CUDA Xid hoặc thermal throttling làm p95 vượt ngưỡng:**
   - *Phát hiện:* `DCGM_FI_DEV_GPU_TEMP > 83°C`, `xid_errors > 0` hoặc `infer_p95_ms > 80 ms`.
   - *Phản ứng:* Chốt cứng `INFER_BATCH_MAX=64`, cho `readinessProbe` (`/ready`) trả `503` để ngắt traffic mới khỏi pod lỗi và Kubernetes tự rolling-replace pod sang node GPU khỏe khác.

---

## 8. Chi phí & Phương án rẻ hơn

- **Đơn giá tham chiếu:** T4 cloud on-demand `~$0.50 / GPU-giờ`.
- **Chi phí phương án hiện tại (1 GPU tối thiểu 24/24 + thêm 1 GPU trong 4h cao điểm):**
  - Tối thiểu (nếu giữ 1 GPU cả ngày): `24 GPU-giờ/ngày × $0.50 = $12.00/ngày`.
  - Thực tế có peak (20h × 1 GPU + 4h × 2 GPU): **`28 GPU-giờ/ngày × $0.50 = $14.00/ngày`** (`~$420/tháng`).
  - Tổng lượng ảnh/ngày: `(4h × 3,600s × 5,000) + (20h × 3,600s × 1,250) = 72M + 90M = 162M requests/ngày` → **`$0.000086 / 1,000 requests`** (ở peak thuần 2 GPU phục vụ 5,000 req/s thì là `$0.000056 / 1,000 requests`).
- **Phương án rẻ hơn (Spot / Preemptible GPU + Time-slicing ngoài giờ cho batch hoặc Scale-to-zero ban đêm 00:00–06:00):**
  - Nếu dùng Spot T4 (~`$0.18/GPU-giờ`, rẻ hơn 64%) cho replica dự phòng thứ 2 + **scale-to-zero** khung 00:00–06:00 khi băng chuyền nghỉ bảo trì (tiết kiệm 6 GPU-giờ/ngày → còn 22 GPU-giờ/ngày, kết hợp Spot cho replica 2 giảm chi phí xuống **~$9.72/ngày**):
  - **Cái giá phải trả:** Replica Spot có rủi ro bị cloud thu hồi giữa giờ cao điểm (cần 20s khởi động lại pod thay thế → có thể mất SLO vài giây lúc chuyển giao), và lượt hàng đầu tiên lúc 06:00 sáng phải chờ cold start `20s` nếu pod warm-up job chạy trễ.
  - **Điểm hòa vốn:** Nếu chi phí trễ/phân loại nhầm mỗi lần thu hồi Spot (`> $5/sự cố`) xảy ra ≥ 1 lần/ngày thì Spot đắt hơn On-demand; do đó giữ **1 replica On-demand nền** + **replica burst dùng Spot/Kueue** là điểm cân bằng tối ưu.
