# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Trần Quang Nam
- MSSV: `2A202603516`
- Lớp: L31
- Email: 26ai.namtq2@vinuni.edu.vn
- Link repo bài nộp: `https://github.com/wgnamlabs/K5-L3L4-Track2-DAY17-TranQuangNam-2A202603516-GPU-Platform`
- Ngày học Day17 theo lịch lớp: H201
- Môi trường S1 và laptop S2: Cùng chạy trên laptop cá nhân (`Windows 10 AMD64`, Python `3.11.9`, 24 logical CPU cores, GPU `NVIDIA GeForce RTX 5060 Laptop GPU` 8151 MiB, driver `592.15`, PyTorch `2.11.0+cu128`, CUDA `12.8`, cuDNN `91900`, `sm_120`).
- Nguồn S1: Số đo thực tế trên GPU thật `NVIDIA GeForce RTX 5060 Laptop GPU` (không dùng fixture dự phòng; `valid: true` trong toàn bộ các file benchmark và `results/s1.json`).

## 2. Tóm tắt cách làm

Bài lab đi theo chuỗi ba phần liên kết số liệu trực tiếp:
1. **CP1 (Chuẩn bị):** Tạo `submission/student.txt` (`2A202603516`), thiết lập `.venv` Python `3.11.9` với PyTorch `2.11.0+cu128` nhận diện RTX 5060, tải dữ liệu `data/cifar10k.npz` (34.0 MB) và chạy `check env` / `check local` đạt toàn bộ.
2. **CP2 / S1 (Một GPU):** Đo `baseline` và chạy profiler trước để tách thời gian chờ dữ liệu (`6.76 ms/step`) và tính toán (`20.76 ms/step`), sau đó tối ưu từng yếu tố một trong `lab/s1/pipeline.py` qua các tag `workers2` *(không giúp)*, `batch64`, `gpuprep`, `amp_fp16` *(tụt hiệu năng train do `cudnn.benchmark`)*, `amp_nobench`, và `batch_slice` (đạt train `2,955.1 img/s` = `4.61×`, infer `42,741.1 img/s` = `18.87×`, `agreement = 0.9985`, `T_cold_s = 0.147 s`).
3. **CP3–CP4 / S2 (Cụm worker & Autoscaler):** Ghi và lưu `submission/s2/predictions.yaml` (`n_workers: 8`) **trước** khi chạy `matrix`, sửa lỗi `spawn` trong `lab/s2/demo_spawn.py`, sửa lỗi pickle & hoàn thiện `run_async` trong `lab/s2/executors.py`, đo đủ 12/12 ô matrix, đo đường cong scaling Amdahl (`s ≈ 0.126`), sửa 2 lỗi mất/trùng và lệch tải trong `lab/s2/shard.py` (`imbalance = 1.02×`), và viết `policy_queue` trong `lab/s2/policy.py` đạt chi phí thấp hơn `policy_cpu` **85.6×** trên seed cá nhân `1362` (và `0.575×–0.845×` reference cost trên 6 kịch bản public seeds).
4. **CP5 / S3 (Thiết kế scale 100×):** Thiết kế mở rộng ứng dụng **Phân loại ảnh kiện hàng LogiX-VN** lên `5,000 req/s` (`SLO p95 ≤ 100 ms`), dẫn trực tiếp số đo từ `results/s1.json` và `results/s2.json`, kiểm tra nhất quán đạt `22/22` checks ở `run.py s3 check`.

Trạng thái hoàn thành: Đã hoàn tất cả 5 checkpoint **CP1–CP5** (không làm phần bonus).

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack GPU: [submission/s1/STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu & giải thích từng tag (gồm 2 lượt thử nghiệm không giúp ích `workers2` và `amp_fp16`): [submission/s1/OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Code đã tối ưu: [lab/s1/pipeline.py](../../lab/s1/pipeline.py)
- Kết quả môi trường & tổng hợp S1 export từ tag `batch_slice`: [results/env.json](../../results/env.json), [results/s1.json](../../results/s1.json)
- Raw benchmark & profile summary:
  - Baseline: [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
  - Các lượt tối ưu: [bench_workers2.json](../../results/s1/bench_workers2.json), [bench_batch64.json](../../results/s1/bench_batch64.json) ([profile_batch64_summary.json](../../results/s1/profile_batch64_summary.json)), [bench_gpuprep.json](../../results/s1/bench_gpuprep.json), [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json), [bench_amp_nobench.json](../../results/s1/bench_amp_nobench.json), [bench_batch_slice.json](../../results/s1/bench_batch_slice.json)

### S2 — Cụm worker

- Kiểm tra laptop: [results/local.json](../../results/local.json)
- Dự đoán ban đầu (lưu trước `matrix`): [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml) *(cần kiểm tra/commit riêng trước khi push nếu muốn lịch sử git ghi tách mốc)*
- Phân tích chi tiết S2 (so sánh 12 ô, Amdahl `s ≈ 0.126`, shard, autoscale): [submission/s2/FINDINGS.md](../../submission/s2/FINDINGS.md)
- Code đã sửa: [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py), [lab/s2/executors.py](../../lab/s2/executors.py), [lab/s2/shard.py](../../lab/s2/shard.py), [lab/s2/policy.py](../../lab/s2/policy.py)
- Kết quả đo & tổng hợp: [results/s2.json](../../results/s2.json), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)

### S3 — Thiết kế scale

- Thông số sizing & kiểm tra tự động: [submission/s3/design.yaml](../../submission/s3/design.yaml)
- Tài liệu thiết kế trả lời đủ 8 câu hỏi: [submission/s3/DESIGN.md](../../submission/s3/DESIGN.md)
- Kubernetes manifests (3 file):
  - [01-gpu-inference-deployment.yaml](../../submission/s3/manifests/01-gpu-inference-deployment.yaml)
  - [02-gpu-autoscaler-keda.yaml](../../submission/s3/manifests/02-gpu-autoscaler-keda.yaml)
  - [03-preprocess-and-quota.yaml](../../submission/s3/manifests/03-preprocess-and-quota.yaml)

## 4. Quyết định kỹ thuật

- **Quyết định 1 — Bỏ `DataLoader(num_workers=2)` và chuyển tiền xử lý ảnh lên GPU (`gpuprep` + `batch_slice`):** Trên Windows `spawn`, `num_workers=2` làm train giảm xuống `606 img/s` và cold start tăng thành `6.19s`. Đọc tensor `uint8` 32×32 trực tiếp từ RAM và resize/normalize trên GPU giúp infer tăng lên `42,741.1 img/s` (`18.87×`) với `agreement = 0.9985`.
- **Quyết định 2 — Tắt `cudnn.benchmark` khi dùng AMP FP16 (`amp_nobench`):** Vì tập train/test có batch cuối lẻ kích thước (`10,000 % 64 = 16`, `2,000 % 256 = 208`), `cudnn.benchmark = True` gây autotune ngay trong epoch đo duy nhất (làm train tụt `2,057 → 764 img/s`, `p95` infer vọt lên `35 ms`). Tắt đi giúp train vọt lên `2,817 img/s` và `p95` về `6.22 ms`.
- **Quyết định 3 — Scale tầng GPU và preprocess worker bằng `queue_depth` thay vì CPU:** Thực nghiệm S2 chứng minh `policy_cpu` không phản ứng với tải IO-bound (`p95 = 212s`), còn `policy_queue` giữ `p95 = 2.0s` và tính cả `starting` workers để không cấp phát trùng khi `T_cold` lớn.
- **Con số chuẩn bị cho vấn đáp 2 phút:** **`X_gpu_img_s = 42,741.07 img/s`** (hoặc **`replicas_peak = 2` ở S3**):
  - *Nguồn:* Đo trực tiếp ở pass 2 trong `lab/s1/bench.py` (`bench_batch_slice.json` / `results/s1.json`) trên RTX 5060 với `INFER_BATCH = 256`, FP16 + `channels_last` + GPU resize từ `uint8` 32×32.
  - *Đơn vị:* ảnh/giây (`img/s`).
  - *Tác động khi điều kiện đầu vào đổi:* Nếu giảm batch từ `256` xuống `16` để ưu tiên độ trễ đơn lẻ, overhead launch kernel làm `img/s` giảm mạnh (như `baseline` 2,265 img/s); trong S3 khi đổi sang cloud T4 + gRPC + micro-batch 64 để giữ SLO 100 ms, công suất định mức được giảm thận trọng còn `4,000 img/s` (`per_replica_rps`), dẫn đến `ceil(5000 / (4000 * 0.7)) = 2` GPU. Nếu nâng tải $\lambda_{\text{peak}}$ lên `7,500 req/s`, số replica nhảy lên `ceil(7500 / 2800) = 3` GPU.

## 5. Khó khăn và cách xử lý

1. **Python mặc định trên PATH là 3.10.11 trong khi bài yêu cầu ≥ 3.11 và PyTorch mặc định là bản `+cpu`:** Tạo `.venv` riêng bằng `py -3.11` và cài `torch 2.11.0+cu128` + `torchvision` để PyTorch nhận diện được RTX 5060 (`sm_120`).
2. **Hiệu ứng ngược của `num_workers=2` trên Windows (`spawn`) và `cudnn.benchmark=True` trên batch lẻ:** Phát hiện qua bảng `s1 report` và thông số `cold_start_s` / `p95_ms`, giải thích nguyên nhân và loại bỏ trong các vòng tối ưu tiếp theo.
3. **Lỗi `spawn` và `lambda` không pickle được ở S2:** Khắc phục bằng `if __name__ == "__main__":` trong `demo_spawn.py` và `ex.submit(fn, *t)` với `mp.get_context("spawn")` trong `executors.py`.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:** Đã hoàn thành toàn bộ CP1–CP5; `python run.py status` đạt `14/14`, `python run.py s3 check` đạt `22/22`, `python -m unittest discover -s tests -v` đạt `11/11 OK`, và `python run.py grade` không báo thay đổi `FROZEN`.
- **Phân biệt điểm script với điểm TA:** Kết quả từ `python run.py grade` chỉ là **ước tính phần script công khai (tối đa 67đ)** — lưu ý `GPU_THRESHOLDS_CALIBRATED` hiện là `False` nên ngưỡng speed-up S1 chỉ mang tính tự kiểm thực hành. Điểm chính thức còn gồm **seed ẩn** cho `policy_queue` và **33 điểm TA chấm nội dung + vấn đáp 2 phút**.
- **Khai báo sử dụng AI:** Có sử dụng trợ lý AI (Antigravity) để kiểm tra môi trường, cài PyTorch CUDA, gợi ý cấu trúc code S1/S2 và tạo bản nháp khung tài liệu; toàn bộ phép đo, số liệu trong `results/` và kiểm tra lại do bản thân chạy trực tiếp trên máy cá nhân và kiểm chứng qua `run.py grade` / `s3 check`.

## 7. Tài liệu tham khảo

- Tài liệu đề bài và hướng dẫn trong repo: [README.md](../../README.md), [CHECKPOINTS.md](../../CHECKPOINTS.md), [RULES.md](../../RULES.md), [RUBRIC.md](../../RUBRIC.md), [SUBMISSION.md](../../SUBMISSION.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- Tài liệu chính thức PyTorch (`torch.autocast`, `GradScaler`, `channels_last`, `DataLoader` `spawn` trên Windows) và Python (`multiprocessing`, `asyncio.Semaphore`, `hashlib.blake2b`).
