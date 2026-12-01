# Kết quả và Phân tích S2 · Cụm Worker trên Laptop

> **Môi trường đo:** Windows 10, 8 CPU cores (`n_workers = 8`), start method bắt buộc `spawn`.
> **Bằng chứng nguồn:** [predictions.yaml](predictions.yaml) (commit `ddf2492` trước matrix) · [matrix.json](../../results/s2/matrix.json) · [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) · [shard.json](../../results/s2/shard.json) · [s2.json](../../results/s2.json).

---

## 1. Dự đoán ban đầu vs Số đo thật (`n = 8` workers)

| Workload | Chế độ | Dự đoán | Đo thật (giây) | Speed-up đo thật | Đánh giá & Giải thích |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần, giữ GIL) | `sequential` | 1.00× | 3.98s | 1.00× | Mốc chuẩn |
| **W1** | `threads` | 1.0× | 3.69s | **1.08×** | **Đoán đúng:** GIL chỉ cho 1 thread chạy bytecode Python tại một thời điểm nên không tăng tốc được |
| **W1** | `processes` | 5.0× | 5.67s | **0.70×** | **Đoán sai nhiều (chậm hơn tuần tự):** dưới `spawn` trên Windows, khởi tạo `8` Python process mới + import lại module tốn ~3–4s, lớn hơn tổng thời gian tính 16 task nhỏ (~2.4–4.0s) |
| **W1** | `async` | 1.0× | 4.85s | **0.82×** | **Khớp hướng:** CPU-bound chạy trong 1 event loop đơn luồng không `await`, chậm nhẹ do overhead coroutine |
| **W2** (`sha256` trong C, nhả GIL) | `sequential` | 1.00× | 1.82s | 1.00× | Mốc chuẩn |
| **W2** | `threads` | 5.5× | 0.40s | **4.53×** | **Đoán đúng hướng:** `hashlib.sha256` nhả GIL trong code C nên 8 thread chạy song song thật, không tốn phí `spawn` |
| **W2** | `processes` | 4.5× | 2.64s | **0.69×** | **Đoán sai (chậm hơn tuần tự):** khối lượng tính của W2 chỉ `1.82s`, nên phí `spawn` 8 process (~2.2s+) nuốt trọn lợi ích song song |
| **W2** | `async` | 1.0× | 1.77s | **1.03×** | **Đoán đúng:** code C CPU trong `_cpu_in_loop` không nhường event loop nên vẫn chạy tuần tự trên 1 thread |
| **W3** (IO socket 60ms) | `sequential` | 1.00× | 6.82s | 1.00× | Mốc chuẩn |
| **W3** | `threads` | 7.5× | 0.95s | **7.20×** | **Đoán sát:** chờ socket nhả GIL, 8 thread chồng lấp 96 request trong ~12 lượt (`~0.95s`) |
| **W3** | `processes` | 6.0× | 3.34s | **2.04×** | **Đoán cao hơn thực tế:** dù chạy song song 8 request, tổng thời gian vẫn mất thêm ~2.4s khởi động `spawn` và tạo kết nối từ 8 process |
| **W3** | `async` | 7.8× | 0.96s | **7.07×** | **Đoán sát:** 1 thread event loop dùng `asyncio.Semaphore(8)` giữ 8 kết nối đồng thời, nhẹ ngang hoặc hơn thread khi mở rộng concurrency |

**Bài học rút ra:** Với tác vụ ngắn (~2–3 giây tổng) trên hệ điều hành dùng `spawn` như Windows, **khởi động pool process mới (`ProcessPoolExecutor`) mỗi lượt rất đắt** — chỉ nên dùng pool process dài hạn (worker daemon) hoặc chạy đa luồng/async khi công việc nhả GIL hoặc chờ IO.

---

## 2. Scaling theo số process & Fit định luật Amdahl (`W1 · processes`)

Số đo từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`16` task `w1_route_cost`):

| Số process `n` | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 3.33s | 1.00× | 100% |
| 2 | 2.33s | **1.43×** | 71% |
| 4 | 2.80s | 1.19× | 30% |
| 8 | 3.62s | 0.92× | 11% |

- **Fit Amdahl** ($S(n) = \frac{1}{s + (1 - s)/n}$):
  - Fit bình phương tối thiểu trên các điểm `n = 2, 4, 8` cho **`s ≈ 0.853`** (trần lý thuyết $1/s \approx 1.17\times$, RMS lệch `0.244`).
  - Nếu tính riêng tại `n = 2` (trước khi tranh chấp khởi động `spawn` áp đảo) thì $s_2 = \frac{1/1.428 - 0.5}{0.5} \approx \mathbf{0.400}$ (trần lý thuyết $2.50\times$).
- **Phần không song song được gồm những gì?**
  1. Khởi tạo process cha, tạo pipe/IPC, `spawn` các tiến trình Python mới và import lại module (`run.py`, `src.cli`, `lab.s2.*`) ở mỗi worker.
  2. Pickle/unpickle 16 task và thu kết quả từ `Queue`.
  3. Điểm đặc biệt trên Windows: **chi phí `spawn` không cố định mà tăng theo số worker `n`**, cộng thêm khác biệt nhân hiệu năng/tiết kiệm điện (P-core/E-core) và tranh chấp ổ đĩa/OS khi tạo 4–8 tiến trình cùng lúc — khiến thời gian từ `n = 2` (`2.33s`) tăng ngược lên `3.62s` ở `n = 8`.

---

## 3. Chia dữ liệu (`shard.py`) và So sánh Autoscaler (`policy_cpu` vs `policy_queue`)

### A. Chia 6,000 kiện hàng cho 4 process ([shard.json](../../results/s2/shard.json))
- **Starter ban đầu (có 2 lỗi):** `processed_once = 1451`, `duplicates = 2761`, `missing = 1788`, `imbalance = 2.25×` (rank 0–3 lần lượt nhận `2761 / 270 / 3380 / 3323`).
  - *Lỗi 1 (tính đúng):* `hash(key)` bị salt ngẫu nhiên khác nhau giữa các process `spawn` (`PYTHONHASHSEED`), làm các worker không thống nhất được kiện nào thuộc về ai → vừa sót vừa trùng.
  - *Lỗi 2 (cân bằng tải):* cắt khóa theo tiền tố kho (`parcel_id.split("-")[0]`) bị lệch nặng vì `HCM` chiếm 45% và `HN` chiếm 25% số kiện.
- **Sau khi sửa** (`shard_key` trả về toàn bộ `parcel_id`, `shard_of` dùng `hashlib.blake2b` 8-byte ổn định):
  - `processed_once = 6000`, `duplicates = 0`, `missing = 0`, `imbalance = 1.02×` (`1495 / 1526 / 1502 / 1477` kiện mỗi rank, `wall_s = 6.45s`).

### B. So sánh `policy_cpu` (A) vs `policy_queue` (B)

Chạy mô phỏng cùng điều kiện tải trên seed cá nhân **`1232`** với **`T_cold = 0.593 s`** (lấy từ [results/s1.json](../../results/s1.json)) trong [results/s2.json](../../results/s2.json):

| Chỉ số | Policy A · `policy_cpu` | Policy B · `policy_queue` | Chênh lệch / Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | **189.0 s** | **1.0 s** | Giảm **189×**, đạt dưới SLO 2.0 s |
| `slo_violation_rate` | **95.5%** (`0.955`) | **0.0%** (`0.000`) | Không còn request nào vượt SLO 2 s |
| `worker_seconds` | 274 | 515 | Tốn thêm `241` worker-s để xử lý sạch burst |
| `late_task_seconds` | 205,626 s | **0 s** | Xóa sạch tồn đọng hàng đợi (A dồn tới `1,574` task) |
| **`cost`** (`ws + 0.2 × late`) | **41,399.2** | **515.0** | **Policy B rẻ hơn ~80.4×** |
| `scale_changes` | 0 | 9 | A đứng yên ở 1 worker suốt 274 s |

**Đối chiếu thêm trên các public seeds với cold start dài (`10 s` và `40 s`):**

| Seed / Cold | `policy_cpu` cost | `policy_queue` cost (`p95`, `ws`) | Tham chiếu (`reference_costs.json`) | Tỷ lệ `queue / ref` |
|---|---:|---|---:|---:|
| `11 / 10s` | 33,202.2 | **595.0** (`2.0s`, `595`) | 886.6 | **0.67×** |
| `11 / 40s` | 33,202.2 | **7,213.2** (`23.0s`, `950`) | 9,108.2 | **0.79×** |
| `12 / 10s` | 36,410.8 | **703.6** (`5.0s`, `575`) | 1,223.6 | **0.58×** |
| `12 / 40s` | 36,410.8 | **7,905.4** (`26.0s`, `1025`) | 9,578.2 | **0.83×** |
| `13 / 10s` | 19,536.8 | **598.6** (`3.0s`, `525`) | 776.8 | **0.77×** |
| `13 / 40s` | 19,536.8 | **5,577.6** (`25.0s`, `900`) | 6,558.6 | **0.85×** |

**Vì sao `policy_cpu` thất bại và `policy_queue` hiệu quả?**
- Worker xử lý tác vụ **IO-bound** (`CPU_PER_BUSY = 0.15` trong `sim.py`): ngay cả khi 1 worker đang chạy 100% công suất và hàng đợi dài 1,574 việc, mức CPU báo cáo tối đa chỉ là **15%**, thấp xa ngưỡng mục tiêu `60%` của `policy_cpu`, nên HPA theo CPU không bao giờ scale up.
- `policy_queue` kết hợp: (1) ước lượng tốc độ đến $\hat{\lambda}$ từ thông lượng đang phục vụ cộng tốc độ tăng hàng đợi $(Q_t - Q_{t-5})/5$ với dự báo ngắn theo `cold_s`; (2) tính số worker đủ phục vụ lưu lượng hiện tại (`0.85` utilization) cộng số worker giải tỏa `obs.waiting` trong cửa sổ xả queue; (3) **tính cả `obs.starting`** trong `current = obs.ready + obs.starting` để không cấp phát trùng trong khi chờ `cold_s`, và giữ cửa sổ ổn định khi scale-down (`15–35s` tùy `cold_s`) để tránh vừa tắt worker đã phải trả phí cold start lại.
