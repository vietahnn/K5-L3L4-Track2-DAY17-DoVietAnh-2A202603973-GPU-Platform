# Stack GPU · S1 (`NVIDIA GeForce RTX 2050`)

Thông tin môi trường đo từ [results/env.json](../../results/env.json) và lệnh `nvidia-smi`:

## 1. Chuỗi stack từ phần cứng đến framework trên máy local

```text
+-------------------------------------------------------------------+
| Framework        : PyTorch 2.6.0+cu124 · torchvision 0.21.0+cu124 |  <-- gói cài trong môi trường Python 3.11.9
+-------------------------------------------------------------------+
| Thư viện         : cuDNN 90100 (9.1.0) · cuBLAS                   |  <-- thư viện toán tử conv / GEMM đi kèm wheel
+-------------------------------------------------------------------+
| CUDA Runtime     : CUDA 12.4 (torch.version.cuda = "12.4")        |  <-- runtime đi kèm wheel +cu124 (<= 12.5)
+-------------------------------------------------------------------+
| User-mode Driver : nvcuda.dll / libcuda                           |  <-- API driver phía user-space trên host
+-------------------------------------------------------------------+
| Kernel Driver    : NVIDIA Driver 555.99 (WDDM, CUDA max: 12.5)    |  <-- tầng driver nhân hệ điều hành (nvidia-smi)
+-------------------------------------------------------------------+
| Phần cứng GPU    : NVIDIA GeForce RTX 2050 (4096 MiB VRAM)        |  <-- kiến trúc Ampere, compute capability 8.6 (sm_86)
+-------------------------------------------------------------------+
```

- **Kiểm tra tương thích thực tế trên máy:** `torch.version.cuda` (`12.4`) nhỏ hơn hoặc bằng mức CUDA tối đa mà driver `555.99` hỗ trợ (`12.5`), nên `torch.cuda.is_available()` trả về `True` và PyTorch nhận đúng `NVIDIA GeForce RTX 2050` (`sm_86`, có Tensor Core hỗ trợ FP16/BF16).

## 2. Trả lời hai câu hỏi về tầng stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- **Lỗi gặp phải:** Khi khởi tạo CUDA, PyTorch/CUDA sẽ báo lỗi dạng `CUDA driver version is insufficient for CUDA runtime version` (hoặc `RuntimeError: The NVIDIA driver on your system is too old...`). Ví dụ trên máy này driver `555.99` hỗ trợ tối đa CUDA `12.5`; nếu cài wheel build cho CUDA `12.8` thì không chạy được CUDA.
- **Nằm ở tầng nào:** Nằm ở **tầng Driver (Kernel driver / User-mode driver trên máy host)** không đáp ứng phiên bản API mà **tầng CUDA Runtime** trong wheel PyTorch yêu cầu — đây không phải lỗi phần cứng GPU. Cách khắc phục là cập nhật driver GPU trên host hoặc chọn wheel PyTorch có CUDA Runtime `<= 12.5`.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?
- GPU của máy này là **RTX 2050 (`sm_86`, Ampere)**, trong khi `sm_90` thuộc kiến trúc **Hopper** (thế hệ mới hơn, ví dụ H100).
- Nếu image/CUDA extension chỉ biên dịch mã nhị phân (`cubin`) cho `sm_90` mà không có `sm_86` (hoặc không kèm mã trung gian PTX tương thích ngược), khi chạy trên RTX 2050 sẽ thất bại với lỗi **`no kernel image is available for execution on the device`**, vì nhân CUDA được biên dịch cho tập lệnh/kiến trúc `sm_90` không thể thực thi trên phần cứng `sm_86`.
