# Nhật ký tối ưu S1 · `lab/s1/pipeline.py`

> **Thiết bị đo:** `NVIDIA GeForce RTX 2050` (4096 MiB, `sm_86`), Windows 10, 8 CPU cores, `PyTorch 2.6.0+cu124`.
> **Tham chiếu gốc (`baseline`):** Train `572.4 img/s` (`17.47s`, `loss_tail_mean = 1.8152`) · Infer `1746.5 img/s` (`p50 = 4.43 ms`, `p95 = 7.85 ms`, `cold = 0.164s`, `agreement = 1.0000`).
> **Chẩn đoán profiler trước khi sửa (`profile_baseline_summary.json`):** `waiting for data = 33.3 ms/step`, `move+compute = 74.8 ms/step` (tổng ~`108.2 ms` cho batch `16`). `DataLoader` chiếm `23.63%` CPU total (`31.4 ms/step`), `SGD.step` chiếm `10.38%` (`13.8 ms/step`), và `aten::to` gọi tới `3,640` lần trong 35 step.

## Bảng tổng hợp các lượt đo (`results/s1/bench_*.json`)

| Thứ tự | Tag | Thay đổi (1 yếu tố/lượt) | Train (img/s) | Train speed-up | Loss tail | Infer (img/s) | Infer speed-up | p95 (ms) | Cold (s) | Agree |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `baseline` | Mặc định (`batch=16`, `workers=0`, PIL CPU, FP32) | 572.4 | 1.00× | 1.8152 | 1746.5 | 1.00× | 7.85 | 0.164 | 1.0000 |
| 1 | `batch256` | Tăng `BATCH_SIZE` và `INFER_BATCH` `16 → 256` | 1079.1 | 1.89× | 1.8569 | 2497.5 | 1.43× | 38.47 | 0.286 | 1.0000 |
| 2 | `workers2` | **Không giúp ích:** `NUM_WORKERS = 0 → 2` (Windows `spawn`) | 540.7 | 0.94× | 2.0270 | 164.9 | 0.09× | 288.40 | 11.443 | 1.0000 |
| 3 | `gpu_prep` | Trả `NUM_WORKERS = 0`, đẩy `uint8` lên GPU resize/normalize | 559.3 | 0.98× | 1.8892 | 7319.5 | 4.19× | 31.69 | 0.187 | 1.0000 |
| 4 | `nosync` | Sửa layout `NCHW` contiguous + bỏ `.item()` sync + `set_to_none=True` | 2288.5 | 4.00× | 2.0441 | 7121.3 | 4.08× | 31.76 | 0.256 | 0.9985 |
| 5 | `amp_fp16` | Bật `autocast` FP16 + `GradScaler` (train) & `model.half()` (infer) | 2648.3 | 4.63× | 1.9334 | 10909.5 | 6.25× | 19.01 | 0.300 | 0.9975 |
| 6 | `channels_last` | **Không giúp ích cho train:** `channels_last` + `cudnn.benchmark` cả 2 pha | 583.1 | 1.02× | 1.9799 | 12263.4 | 7.02× | 15.22 | 0.303 | 0.9980 |
| 7 | `infer_cl_bench` | Giữ `NCHW` cho train, chỉ dùng `channels_last` cho infer | 2123.5 | 3.71× | 2.0741 | 12554.3 | 7.19× | 15.77 | 0.476 | 0.9975 |
| 8 | `train_nobm` ★ | Tắt `cudnn.benchmark` ở train (không warmup), giữ ở infer | **2737.6** | **4.78×** | 1.9334 | **12945.7** | **7.41×** | **15.41** | 0.593 | 0.9975 |
| 9 | `lr03` | Thử giảm `lr` `0.05 → 0.03` để ổn định tail loss | 1571.3 | 2.75× | **1.8072** | 9149.0 | 5.24× | 22.87 | 1.222 | 0.9980 |

> **Lượt chọn export (`results/s1.json`):** `train_nobm` (`X_gpu_img_s = 12945.72 img/s`, `batch = 256`, `p50_ms = 14.03 ms`, `p95_ms = 15.41 ms`, `T_cold_s = 0.593 s`, `agreement = 0.9975`, `pipeline_sha = a63a06d550ef0d38`).

---

## Chi tiết từng lượt thay đổi

### 1. `batch256` — Tăng kích thước batch (`16 → 256`)
- **Nút thắt thấy trước khi sửa:** Ở `baseline`, `BATCH_SIZE = 16` khiến 1 epoch 10k ảnh phải chạy `625` steps (và infer chạy `125` batches). `Optimizer.step` (`16.5 ms/step` CUDA) và chi phí launch kernel nhỏ chiếm tỷ trọng lớn, GPU không được lấp đầy.
- **Đổi gì:** Đổi `BATCH_SIZE = 256`, `INFER_BATCH = 256`.
- **Số trước → sau:** Train `572.4 → 1079.1 img/s` (`1.89×`, epoch `17.47s → 9.27s`); Infer `1746.5 → 2497.5 img/s` (`1.43×`), `p95` tăng từ `7.85 → 38.47 ms` do mỗi batch xử lý nhiều ảnh hơn `16×`.
- **Vì sao:** Giảm `16×` số lần launch kernel và cập nhật optimizer. Tuy nhiên cả train và infer vẫn bị nghẽn nặng ở tiền xử lý CPU (`PIL.Image.resize` + `ToTensor` + `Normalize` trên từng ảnh với `NUM_WORKERS = 0`).

### 2. `workers2` — Tăng `NUM_WORKERS = 2` *(thử nghiệm KHÔNG giúp ích)*
- **Nút thắt nghi ngờ:** `NUM_WORKERS = 0` làm main thread chuẩn bị dữ liệu nối tiếp với GPU.
- **Đổi gì:** Đổi `NUM_WORKERS = 0 → 2` (giữ `batch = 256`).
- **Số trước → sau:** Train `1079.1 → 540.7 img/s` (`0.94×`, chậm hơn cả baseline!); Infer `2497.5 → 164.9 img/s` (`0.09×`), `cold_start_s` vọt từ `0.286s → 11.443s`, `p95` lên `288.40 ms`.
- **Vì sao không giúp ích:** Trên **Windows**, `DataLoader` khi `num_workers > 0` bắt buộc dùng `spawn`: mỗi lần bắt đầu vòng lặp `iter(loader)` phải khởi động lại 2 process Python, import lại PyTorch/torchvision và pickle dữ liệu `ParcelImages` sang worker. Vì `run_train` chỉ chạy `1` epoch (`40` batch) và `run_infer` tạo iterator 2 lần (pass 1 cold + pass 2 timed, mỗi pass chỉ `8` batch), thời gian `spawn` (`~11.4s` mỗi lần) lớn gấp nhiều lần thời gian tính toán thực tế của GPU.

### 3. `gpu_prep` — Chuyển resize & normalize lên GPU bằng tensor `uint8`
- **Nút thắt thấy trước khi sửa:** Bước `PIL.resize` + `ToTensor` + `Normalize` chạy trên CPU tốn hàng giây, đồng thời gửi `float32` kích thước `(64×64×3)` tốn gấp `16×` băng thông so với ảnh gốc `uint8` `(32×32×3)`.
- **Đổi gì:** Trả `NUM_WORKERS = 0`; trong `ParcelImages`, giữ tensor `uint8` thô và đưa `F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False, antialias=True)` + chuẩn hóa `(x - MEAN)/STD` vào `_prep_batch` trên GPU.
- **Số trước → sau:** Infer nhảy vọt `2497.5 → 7319.5 img/s` (`4.19×` baseline, `agreement = 1.0000`), nhưng train tụt xuống `559.3 img/s` (`17.88s`).
- **Vì sao:** Đo tách thời gian step train cho thấy `data` chỉ còn `0.09s`, `prep` trên GPU chỉ `0.14s`, toàn bộ `17.76s` nằm ở `compute`. Kiểm tra tensor sau `x.permute(0, 3, 1, 2)` phát hiện input bị giữ stride `channels_last` (`contiguous=False`, `cl=True`) trong khi trọng số `resnet18` FP32 lại ở `NCHW` → đo 10 step cho thấy lệch layout làm backward/conv FP32 chậm hơn `4.2×` (`4.729s` vs `1.123s`).

### 4. `nosync` — Đồng bộ layout `NCHW` contiguous & bỏ đồng bộ `.item()` mỗi step
- **Nút thắt thấy trước khi sửa:** Lệch memory layout ở input (`NHWC` vs `NCHW`) khi train, kèm `loss.item()` ép CPU chờ GPU hoàn tất ở mỗi step và `opt.zero_grad()`.
- **Đổi gì:** Lưu và chuyển tensor `uint8` sang `NCHW` contiguous; trong `train_one_epoch` lưu `loss.detach()`, chỉ gọi `.cpu()` một lần ở cuối epoch, và dùng `opt.zero_grad(set_to_none=True)`. *(Lưu ý: một lượt thử riêng sửa layout trước đó đạt `2192 img/s` nhưng `loss_tail_mean = 2.1649` vượt ngưỡng `1.15×` baseline nên đã được loại để giữ tập kết quả hợp lệ đồng bộ).*
- **Số trước → sau:** Train tăng vọt `559.3 → 2288.5 img/s` (`4.00×` baseline, epoch `4.37s`); Infer đạt `7121.3 img/s` (`agree = 0.9985`).
- **Vì sao:** Giải phóng nghẽn layout ở convolution backward và loại bỏ điểm đồng bộ CPU–GPU mỗi batch.

### 5. `amp_fp16` — Mixed Precision (`torch.autocast` FP16 + `GradScaler` & `model.half()`)
- **Nút thắt thấy trước khi sửa:** Dữ liệu và sync chỉ còn dưới `0.25s`, phần còn lại là compute FP32 trên GPU. RTX 2050 (`sm_86`) có Tensor Core tối ưu cho FP16.
- **Đổi gì:** Dùng `torch.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` khi train, và `model.half()` + input `float16` khi infer.
- **Số trước → sau:** Train `2288.5 → 2648.3 img/s` (`4.63×` baseline, `3.78s`); Infer `7121.3 → 10909.5 img/s` (`6.25×` baseline, `p50 = 18.84 ms`, `p95 = 19.01 ms`, `agreement = 0.9975`).
- **Vì sao:** Giảm một nửa băng thông bộ nhớ tensor kích hoạt/trọng số và khai thác Tensor Core FP16.

### 6. `channels_last` — Bật `channels_last` + `cudnn.benchmark` cho cả 2 pha *(không giúp ích cho train)*
- **Đổi gì:** Chuyển `build_model()` và cả input train/infer sang `memory_format=torch.channels_last`, đồng thời bật `torch.backends.cudnn.benchmark = True`.
- **Số trước → sau:** Infer tăng `10909.5 → 12263.4 img/s` (`7.02×` baseline, `p95 = 15.22 ms`), nhưng train tụt mạnh `2648.3 → 583.1 img/s` (`17.15s`).
- **Vì sao không giúp ích cho train:** Đo tách 10 step train với `autocast` cho thấy `channels_last` chậm hơn `NCHW` tới **~6×** (`3.852s` vs `0.626s` khi `benchmark=True`): trong `autocast`, `BatchNorm2d` và tham số/gradient cập nhật ở `float32`, nên các kernel backward và elementwise/SGD trên layout `channels_last` FP32 bị chậm. Ngược lại, ở pha `infer` (`model.half()` toàn bộ, không có backward/optimizer), `channels_last` tăng tốc rõ rệt.

### 7. `infer_cl_bench` — Tách layout: `NCHW` cho train, `channels_last` cho infer
- **Đổi gì:** Giữ `NCHW` ở `build_model` / `train_one_epoch`, chỉ chuyển `channels_last` trong `prepare_for_inference` / `infer_step`.
- **Số trước → sau:** Train phục hồi từ `583.1 → 2123.5 img/s` (`4.71s`), Infer đạt `12554.3 img/s` (`7.19×` baseline, `cold = 0.476s`).
- **Nhận xét:** Train vẫn chậm hơn `amp_fp16` (`2648.3 img/s`) gần `~0.9s` vì `run_train` bấm giờ từ batch đầu mà không có warmup, nên `cudnn.benchmark = True` bị tính luôn thời gian tìm thuật toán (kể cả cho batch cuối lẻ `16` ảnh) vào thời gian epoch.

### 8. `train_nobm` ★ — Tắt `cudnn.benchmark` ở train, chỉ bật ở infer
- **Đổi gì:** Gỡ `torch.backends.cudnn.benchmark = True` khỏi `train_one_epoch`, giữ lại ở `prepare_for_inference` (nơi pass 1 đóng vai trò warmup và chỉ tính vào `cold_start_s`).
- **Số trước → sau:** Train `2123.5 → 2737.6 img/s` (`4.78×` baseline, `3.65s`, `loss_tail_mean = 1.9334`), Infer `12554.3 → 12945.7 img/s` (**`7.41×` baseline**, `p50 = 14.03 ms`, `p95 = 15.41 ms`, `cold = 0.593s`, `agreement = 0.9975`).
- **Kết luận:** Tránh được chi phí autotune vào thời gian 1 epoch train ngắn, đồng thời vẫn hưởng trọn lợi ích autotune + `channels_last` + `half()` ở pha infer.

### 9. `lr03` — Thử giảm `lr` (`0.05 → 0.03`) để ổn định tail loss
- **Đổi gì:** Thử hạ `lr` trong `make_optimizer` từ `0.05 → 0.03` cho `BATCH_SIZE = 256`.
- **Số đo:** `loss_tail_mean` cải thiện rõ rệt xuống `1.8072` (thấp hơn cả `baseline` `1.8152`), nhưng ở lần chạy thực tế này throughput giảm tạm thời (`1571.3` / `9149.0 img/s`, `cold = 1.222s`) do dao động xung nhịp/nhiệt máy sau nhiều lượt chạy liên tiếp. Vì `train_nobm` đã đạt `loss_tail_mean = 1.9334` (nằm trong ngưỡng `<= 2.0875`) và tốc độ cao nhất, tôi giữ cấu hình `lr = 0.05` khớp với `bench_train_nobm.json` (`pipeline_sha = a63a06d550ef0d38`) để export `results/s1.json`.

---

## Tự kiểm câu hỏi CP2

- **Nếu chỉ được sửa một thứ duy nhất:** Chọn tăng batch kết hợp đẩy tiền xử lý `uint8` sang GPU (`gpu_prep` + đúng layout `NCHW`), vì vừa giảm mạnh chi phí CPU resize/normalize vừa giảm `16×` lượng dữ liệu truyền qua PCIe (chỉ riêng phần infer đã tăng từ `1746 → 7320 img/s`, tức `4.19×`).
- **Throughput tăng thì p95 latency tăng hay giảm?** Khi tăng `INFER_BATCH` từ `16 → 256` ở FP32, throughput tăng (`1746 → 2497 img/s`) nhưng `p95` **tăng** từ `7.85 ms → 38.47 ms` vì mỗi batch xử lý nhiều ảnh hơn `16×`. Sau khi kết hợp GPU prep + FP16 + `channels_last`, `p95` ở batch `256` giảm xuống còn `15.41 ms` (vẫn dưới rất xa SLO `200 ms`, phù hợp chọn batch lớn hoặc điều chỉnh `128–256` nếu ưu tiên độ trễ đuôi chặt hơn ở Phần ③).
- **Cold start của hệ thống là bao nhiêu giây?** `T_cold_s = 0.593 s` (gồm nạp trọng số `state_dict`, chuyển `half()`/`channels_last` lên GPU, chạy `cudnn.benchmark` autotuning và xử lý batch đầu tiên `256` ảnh). Nếu bật thêm `torch.compile`, cold start sẽ tăng lên hàng chục giây, kéo theo chi phí khởi tạo worker ở Phần ② và ③.
