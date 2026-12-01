# GPU Stack · S1

## 1. Chuỗi stack phần cứng → framework trên máy đo S1

```text
[6] Framework          PyTorch 2.11.0+cu128 (Python 3.11.9, Windows 10 AMD64)
        │              torch.cuda.is_available() == True
        ▼
[5] Thư viện GPU       cuDNN 91900 (9.19.0), cuBLAS, NCCL (đi kèm wheel PyTorch cu128)
        │
        ▼
[4] CUDA Runtime       CUDA 12.8 (torch.version.cuda == "12.8", đóng gói trong wheel)
        │
        ▼
[3] User-mode Driver   nvcuda.dll (Windows WDDM/MCDM user-mode CUDA driver, khớp với driver host)
        │
        ▼
[2] Kernel Driver      NVIDIA Display/Kernel Driver 592.15 (nvidia-smi báo CUDA Version tối đa: 13.1)
        │
        ▼
[1] Phần cứng GPU      NVIDIA GeForce RTX 5060 Laptop GPU · 8151 MiB VRAM · Compute Capability [12, 0] (sm_120, Blackwell)
```

Ghi chú môi trường:
- Hệ điều hành host: `Windows 10` (`AMD64`, 24 logical CPU cores).
- Python trong `.venv`: `3.11.9`.
- `nvidia-smi` báo Driver `592.15` hỗ trợ tối đa CUDA `13.1`, lớn hơn `torch.version.cuda = 12.8` nên wheel `+cu128` chạy tương thích bình thường.

## 2. Trả lời hai câu hỏi về stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi gọi vào CUDA (ví dụ `torch.cuda.is_available()` / khởi tạo context CUDA), PyTorch ném lỗi `RuntimeError: CUDA driver version is insufficient for CUDA runtime version` (hoặc trên một số môi trường trả về `cudaErrorInsufficientDriver` / `is_available() == False` kèm cảnh báo driver cũ).
- **Nằm ở tầng nào:** Lỗi nằm ở **tầng giao tiếp giữa CUDA Runtime (tầng 4, đi kèm wheel PyTorch) và User-mode / Kernel Driver trên máy host (tầng 2–3)**. Con số `CUDA Version` trong `nvidia-smi` không phải là phiên bản CUDA toolkit đang cài, mà là **mức API CUDA tối đa mà driver hiện tại hỗ trợ** (backward compatibility). Nếu wheel PyTorch dùng CUDA runtime mới hơn mức đó, driver trên host không có đủ ABI/entry-point để phục vụ runtime đó (trừ khi dùng gói forward-compatibility trên một số GPU datacenter).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- **GPU của máy này:** RTX 5060 Laptop GPU có compute capability `[12, 0]` (`sm_120`, kiến trúc Blackwell), **khác** với `sm_90` (Hopper H100).
- **Kết quả khi chạy:** Nếu image/binary CUDA chỉ biên dịch mã máy (SASS / cubin) cho `sm_90` và **không** nhúng PTX tương thích tiến để JIT biên dịch lại ở runtime, khi chạy kernel trên RTX 5060 (`sm_120`) sẽ gặp lỗi:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (tương ứng `cudaErrorNoKernelImageForDevice`).
- **Lý do:** Mã máy SASS gắn chặt với tập lệnh của từng kiến trúc SM cụ thể (`sm_90` không chạy trực tiếp được trên `sm_120`); muốn chạy được qua nhiều thế hệ mới hơn, binary phải kèm PTX (ví dụ `compute_90`) để driver JIT compile sang `sm_120` lúc load, hoặc build lại hỗ trợ trực tiếp `sm_120` (CUDA 12.8+).
