# Thiết kế hệ thống 100× · LogiX-VN Parcel Vision Router

> **Nguồn số liệu đầu vào:** [results/s1.json](../../results/s1.json) (`NVIDIA GeForce RTX 2050`, `X_gpu_img_s = 12,945.72 img/s`, `T_cold_s = 0.593 s`) và [results/s2.json](../../results/s2.json) (`policy_queue p95_wait = 1.0 s` vs `policy_cpu p95_wait = 189.0 s`, `shard imbalance = 1.02×`, `Amdahl s ≈ 0.853`).
> **File cấu hình máy kiểm:** [design.yaml](design.yaml) · **Manifests:** [manifests/](manifests/).

---

## 1. Ứng dụng và tải (1× → 100×)

- **Ai sử dụng và vòng đời 1 request:** Hệ thống phân loại ảnh kiện hàng và điều khiển cần gạt máng trượt tự động cho các trạm phân loại của **LogiX-VN**. Ở mỗi trạm, khi kiện hàng đi qua buồng camera, hệ thống chụp **4 góc ảnh** (`128×128`), gửi kèm `parcel_id` (`DEPOT-ROUTE-SEQ`) qua:
  1. `ingest-gateway` (nhận gRPC/HTTP, kiểm tra hợp lệ, định tuyến shard) →
  2. `cpu-decode-router` (giải mã JPEG sang mảng pixel `uint8`, lọc kiện thiếu ảnh/mã vạch lỗi, gom micro-batch và tra bảng tuyến đường) →
  3. Hàng đợi `Redis Streams` → `gpu-classifier` (ResNet-18 suy luận FP16 + `channels_last` trả nhãn phân loại để PLC mở đúng máng trượt).
- **Thông số tải 100×:**
  - **Mốc 1×:** `1` băng chuyền thử nghiệm xử lý tối đa **`16 req/s`** (tương ứng batch `16` ở baseline S1).
  - **Mốc 100× (`peak_rps = 1,600 req/s`):** `100` băng chuyền tại các hub trên toàn quốc chạy đồng thời trong khung giờ cao điểm xả đơn TMĐT (**18:00–22:00**, `4 giờ/ngày`).
  - **Trung bình ngày:** **`400 req/s`** (`peak_to_avg = 4.0`).
  - **SLO `p95 ≤ 200 ms`:** Băng chuyền chạy ~`1.5 m/s`, khoảng cách từ buồng chụp tới cần gạt đầu tiên là ~`0.4 m` (~`260 ms`), nên tổng thời gian xử lý end-to-end ở phân vị 95 không được vượt quá **`200 ms`** (tổng thời gian xử lý kỳ vọng ở 3 tầng là `20 + 30 + 25 = 75 ms`, chừa `~125 ms` biên độ mạng trạm + hàng đợi lúc chuyển tải).
- **Kịch bản khi giả định sai:** Nếu mùa sale (`11/11`, `12/12`) đẩy đỉnh lên `2×–3×` (`3,200–4,800 req/s`), tầng GPU có thể tăng tạm `max_batch_size` (`64 → 128`) để đổi thêm `~15 ms` độ trễ lấy gần gấp đôi throughput trên cùng số T4, và Kueue mở rộng quota vượt ngưỡng nếu node pool còn GPU rảnh.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

Dẫn chứng trực tiếp từ các phép đo S1 và S2:

1. **Không được tiền xử lý ảnh bằng Python/PIL trên CPU rồi gửi `float32` qua GPU:**
   - Ở **S1 `baseline`** ([bench_baseline.json](../../results/s1/bench_baseline.json)), khi CPU dùng `PIL.Image.resize` + `ToTensor` + `Normalize` trên từng ảnh (`NUM_WORKERS = 0`), profiler ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)) đo được **`waiting for data = 33.3 ms/step`** và inference chỉ đạt `1,746.5 img/s`.
   - Khi chuyển sang gửi `uint8` (`gpu_prep` → `train_nobm`), lượng dữ liệu qua PCIe giảm `16×` (`32×32 uint8` vs `64×64 float32`) và tốc độ infer tăng lên **`12,945.7 img/s`** (**`7.41×`**).
2. **Không dùng Python đa tiến trình ngắn hạn (`spawn`) cho tiền xử lý nhẹ, mà dùng C-library nhả GIL trong worker pool dài hạn:**
   - Ở **S2 `matrix`** ([matrix.json](../../results/s2/matrix.json)), code Python thuần (`W1`) bị GIL giữ tại **`1.08×`** với `threads`, còn khi dùng `processes` dưới `spawn` thì hiệu suất tụt xuống **`0.70×`** (`W1`) và **`0.69×`** (`W2`). Đường scaling `W1` cho Amdahl **`s ≈ 0.853`** (trần `1.17×`, hiệu suất `100% → 71% → 30% → 11%` ở `n = 1..8`).
   - Ngược lại, tác vụ giải mã/tính toán bằng thư viện C nhả GIL (`W2` / Pillow-SIMD / OpenCV) đạt **`4.53×`** bằng `threads` trong cùng process dài hạn, không mất phí `spawn`.
3. **Tầng nhận tải (`ingest-gateway`) là IO-bound, và sharding phải đồng đều:**
   - Ở **S2 `matrix`**, `W3` IO-bound đạt **`7.07×`** với `async` và **`7.20×`** với `threads` trên `8` worker.
   - Ở **S2 `shard`** ([shard.json](../../results/s2/shard.json)), chia khóa theo tiền tố kho (`HCM` 45%, `HN` 25%) làm lệch tải `2.25×` — do đó tầng gateway & decode bắt buộc shard theo `blake2b(parcel_id)` để giữ cân bằng **`1.02×`**.
4. **Điểm cân bằng thực tế:** Với `12,945.7 img/s` ở `64×64` trên 1 GPU, GPU cực nhanh so với CPU decode nếu giữ batch lớn; khi nâng lên 4 góc ảnh `128×128`/kiện và giới hạn `max_batch = 64` để giữ SLO `200 ms`, **tầng GPU (`650 req/s`/GPU) và tầng CPU decode (`250 req/s`/pod) là hai nút thắt cần autoscale song song**.

---

## 3. Sizing (Công thức, Little's Law & Headroom)

| Tầng | Bound | $\lambda \cdot \text{share}$ (req/s) | $X$ (req/s) | $\rho$ | Replicas peak $\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$ | `min` | $W$ (s) | $L = \lambda W$ | $T_{cold}$ (s) | Headroom $\lambda \cdot T_{cold}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingest-gateway` | IO | `1,600` (`1.00`) | 400 | 0.75 | `ceil(1600 / 300) = 6` | 2 | 0.020 | **32.0** | 3.0 | 4,800 req |
| `cpu-decode-router` | CPU | `1,600` (`1.00`) | 250 | 0.75 | `ceil(1600 / 187.5) = 9` | 3 | 0.030 | **48.0** | 5.0 | 8,000 req |
| `gpu-classifier` | GPU | `1,520` (`0.95`) | 650 | 0.70 | `ceil(1520 / 455) = 4` | 2 | 0.025 | **38.0** | 18.0 | **27,360 req** |

- **Cách quy đổi $X = 650\text{ req/s}$ từ S1:** S1 đo được `12,945.7 img/s` (`batch = 256`, `64×64`, FP16 + `channels_last`). Với production chụp **4 góc/kiện** ở **`128×128`** (`4×` số pixel) và giới hạn `max_batch = 64` (`~0.85` hiệu suất so với batch 256): $12,945.7 / 4 / 4 \times 0.85 \approx 688\text{ req/s}$ → chọn bảo thủ **`650 req/s`**.
- **Giải thích `T_cold = 18.0 s` và `replicas_min = 2`:** `0.593 s` ở [results/s1.json](../../results/s1.json) chỉ là thời gian load `state_dict` + warmup GPU trong process đã chạy sẵn. Khi khởi tạo pod GPU mới trên Kubernetes (pull/mount image CUDA, cấp GPU, đọc checkpoint từ object storage, warmup batch), tổng `T_cold` là `~18 s`. Nếu scale từ 0 tại giờ peak, lượng kiện dồn trong 18s lên tới **`27,360` requests** (làm sập SLO `200 ms`), nên bắt buộc giữ **`replicas_min = 2`** (vừa đảm bảo HA, vừa gánh đủ tải trung bình `400 req/s` ngoài giờ cao điểm).
- **Lưu ý VRAM:** Hệ thống dùng ResNet-18 (~`11.7M` tham số, `~23 MB` trọng số FP16, không phải LLM nên **không có KV cache**). Ở `batch = 64`, `128×128` FP16, tổng activation + CUDA context chỉ chiếm `< 1.5 GB` trên GPU T4 `16 GB`.

---

## 4. Kiến trúc và tín hiệu scale

```mermaid
flowchart LR
  Cam["100 Trạm Camera + PLC"] -->|"gRPC / HTTP<br/>1,600 req/s peak"| GW["ingest-gateway<br/>Deployment (IO)<br/>2..6 pods · concurrency"]
  GW -->|"shard: blake2b(parcel_id)"| CPU["cpu-decode-router<br/>Deployment (CPU C-pool)<br/>3..9 pods · queue_depth"]
  CPU -->|"5% lỗi lọc sớm"| ERR["Manual Review / Log"]
  CPU -->|"95% = 1,520 req/s<br/>uint8 128x128"| Q[("Redis Streams Queue<br/>parcel-gpu-infer")]
  Q -->|"KEDA polling 5s<br/>dynamic batch ≤ 64"| GPU["gpu-classifier<br/>InferenceService / Deployment<br/>2..4 T4 pods · queue_depth"]
  GPU -->|"nhãn lớp + confidence"| GW
  Kueue["Kueue ClusterQueue (4 T4)"] -.->|"preempt batch khi peak"| GPU
```

- **Resource từng tầng:**
  - `ingest-gateway`: `Deployment` (async FastAPI/gRPC), scale theo **`concurrency`** (KEDA/HPA custom metric số request in-flight).
  - `cpu-decode-router`: `Deployment` (worker C-backed đa luồng trong process dài hạn), scale theo **`queue_depth`** từ queue đầu vào.
  - `gpu-classifier`: `Deployment` / KServe `InferenceService`, nhận batch từ `Redis Streams`, scale theo **`queue_depth`** bằng KEDA (`pollingInterval: 5s`, `cooldownPeriod: 30s`, áp dụng cơ chế chống scale-down vội như `policy_queue` ở S2).
- **Tại sao KHÔNG dùng CPU HPA cho tầng gateway & GPU?**
  - S2 đã chứng minh với `policy_cpu` ([results/s2.json](../../results/s2.json)): khi worker chờ IO (`CPU_PER_BUSY = 15%`), ngay cả lúc hàng đợi dồn lên `1,574` task và `p95 wait` vọt lên **`189.0 s`**, CPU vẫn kẹt ở `15%` (< target `60%`) nên HPA không bao giờ scale. Tương tự, tầng GPU chạy kernel trên CUDA/Tensor Core nên CPU của pod GPU gần như rỗi kể cả khi GPU bận 100% hoặc queue đang phình to. `policy_queue` trên cùng trace đã giảm `p95 wait` xuống **`1.0 s`** (`cost` giảm từ `41,399.2 → 515.0`).

---

## 5. Lựa chọn GPU, chia sẻ và Quota (Kueue)

- **Loại & số lượng GPU:** Chọn **NVIDIA Tesla T4 (16 GB VRAM, `sm_75`, Tensor Core FP16)**, tối thiểu **`2` GPU** (off-peak & HA) và tối đa **`4` GPU** (peak). Không cần GPU đắt tiền như A100/H100 vì model ResNet-18 tính toán rất nhẹ trên Tensor Core FP16 (`< 1.5 GB` VRAM/pod, độ trễ `15.41 ms` ở S1) — dùng H100 sẽ lãng phí lớn về chi phí/request.
- **Chiến lược chia sẻ (`dedicated` + Kueue mượn GPU ngoài giờ):**
  - Chọn **`dedicated` (`nvidia.com/gpu: 1` cho mỗi pod serving)** thay vì `time-slicing` hay `MPS`, vì ở khung cao điểm `18:00–22:00` một GPU đã chạy ở ~`60–75%` công suất; chia sẻ `time-slicing` trên cùng GPU với workload khác sẽ gây tranh chấp context-switch và băng thông bộ nhớ, làm vọt đuôi `p95` vượt SLO `200 ms`. (T4 kiến trúc Turing cũng không hỗ trợ `MIG`, tính năng này chỉ có từ Ampere A100/A30 trở lên).
  - Để không lãng phí `2` GPU rảnh ngoài giờ cao điểm (`20 giờ/ngày`), hệ thống dùng **Kueue** (`ClusterQueue` có tổng `4` T4 GPU): `serving-realtime` giữ `WorkloadPriorityClass = 1000`, còn các job `batch-retrain` (huấn luyện lại model ban đêm) chạy ở `priority = 100` mượn GPU rảnh và bị **preempt ngay lập tức** khi KEDA scale `gpu-classifier` lên `4` pod lúc vào cao điểm.

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

3 file manifest cho tầng GPU cốt lõi:
1. [01-gpu-classifier-deployment.yaml](manifests/01-gpu-classifier-deployment.yaml): `Deployment` + `Service` cho `gpu-classifier`, gắn `nvidia.com/gpu: 1` (số nguyên), cấu hình biến môi trường `fp16` + `channels_last` + `MAX_BATCH_SIZE=64`, có **`startupProbe`** và **`readinessProbe`** gọi `/ready` (endpoint chỉ trả `200 OK` sau khi nạp xong checkpoint và chạy xong batch warmup đầu tiên — tức qua hết `T_cold_s`).
2. [02-keda-queue-autoscaling.yaml](manifests/02-keda-queue-autoscaling.yaml): KEDA `ScaledObject` theo `redis-streams` (`lagCount: "250"`, `minReplicaCount: 2`, `maxReplicaCount: 4`, `scaleDown stabilizationWindowSeconds: 30` chống scale-down vội theo bài học S2) kèm `PodDisruptionBudget` (`minAvailable: 1`).
3. [03-kueue-gpu-quota.yaml](manifests/03-kueue-gpu-quota.yaml): Kueue `ResourceFlavor` (`t4-gpu`), `WorkloadPriorityClass` (`serving-realtime` vs `batch-retrain`), `ClusterQueue` (`nvidia.com/gpu: 4`, bật `preemption: LowerPriority`) và `LocalQueue`.

---

## 7. Khi hệ thống hỏng (3 tình huống đặc thù)

1. **Camera trạm bị mờ, thiếu sáng hoặc bụi che khiến độ tin cậy model tụt mạnh:**
   - *Phát hiện:* Metric Prometheus `parcel_low_confidence_ratio` (tỷ lệ dự đoán có `max softmax < 0.55`) vượt `5%` trong `2 phút`, hoặc tỷ lệ kiện bị trả về máng lỗi tăng bất thường tại một `station_id`.
   - *Phản ứng:* Tự động gạt các kiện `confidence < 0.55` sang máng kiểm tra thủ công (`manual-fallback-chute`) để không gửi nhầm tuyến, đồng thời gửi cảnh báo kèm ảnh mẫu về dashboard vận hành trạm để lau ống kính / kiểm tra đèn flash.
2. **Lệch tải nghiêm trọng theo khu vực/kho (hotspot `HCM` 45% làm tắc một phân vùng hàng đợi):**
   - *Phát hiện:* Metric `queue_partition_lag_p95 > 50 ms` hoặc `shard_worker_imbalance > 1.25` (bài học trực tiếp từ lỗi chia theo depot ở `shard.py` S2).
   - *Phản ứng:* Không bao giờ shard theo mã kho; dùng hash ổn định `blake2b(parcel_id)` trên toàn bộ `parcel_id` để san đều `1.02×` qua toàn cụm `cpu-decode-router` và để KEDA scale-out tự động theo tổng lag.
3. **Lưu lượng tăng đột ngột 3× trong lúc pod GPU mới đang cold start (~18 s):**
   - *Phát hiện:* Cảnh báo `queue_oldest_message_age_ms > 80 ms` hoặc `gpu_ready_replicas < desired_replicas` kéo dài quá `10 s`.
   - *Phản ứng:* Luôn giữ `replicas_min = 2` (không scale-to-zero), Kueue preempt tức thì các job `batch-retrain` để trả GPU cho `gpu-classifier`, và bật chế độ giải tỏa khẩn cấp tăng tạm `MAX_BATCH_SIZE` (`64 → 128`) nhằm tăng throughput mỗi GPU đang sống để xả queue nhanh hơn trong 18 s chờ pod mới `Ready`.

---

## 8. Chi phí và phương án thay thế rẻ hơn

### Chi phí phương án chính (`Dedicated T4 On-Demand`, `$0.50 / GPU-giờ`)
- **Mức tối thiểu (giữ `2` GPU suốt 24h):** $2 \times 24 = \mathbf{48.0\text{ GPU-giờ/ngày}}$ (`$24.00/ngày`).
- **Mức vận hành thực tế (`4` GPU trong 4h peak + `2` GPU trong 20h off-peak):** $4 \times 4 + 2 \times 20 = \mathbf{56.0\text{ GPU-giờ/ngày}}$ (**`$28.00/ngày`**). *(Nếu chạy đủ `4` GPU suốt 24h thì là `96.0 GPU-giờ/ngày`).*
- **Sản lượng ngày:** $4 \times 3600 \times 1600 + 20 \times 3600 \times 400 = 23,040,000 + 28,800,000 = \mathbf{51,840,000\text{ requests/ngày}}$.
- **Chi phí GPU / 1,000 requests:** $\frac{\$28.00}{51,840} \approx \mathbf{\$0.00054\text{ / 1,000 requests}}$ (tương đương ~`0.54 USD` cho mỗi **1 triệu** kiện hàng phân loại).

### So sánh với phương án rẻ hơn & Điểm hòa vốn
- **Phương án rẻ hơn (Spot T4 + hạ xuống `1` GPU ban đêm / Time-slicing ngoài peak):**
  - Thuê **Spot/Preemptible T4** (`~$0.18 / GPU-giờ` cho `2` GPU peak mở rộng thay vì On-Demand) và hạ `replicas_min` từ `2 → 1` vào khung đêm ít hàng (`00:00–06:00`), giữ `2` GPU On-Demand cơ sở cho giờ hành chính → tổng chi phí giảm xuống còn khoảng **`$17.5/ngày`** (`~$0.00034 / 1,000 requests`, **rẻ hơn ~37%**), hoặc chạy toàn bộ trên Spot + time-slicing 2 pod/T4 có thể xuống **`~$10–12/ngày`**.
- **Cái giá phải trả:**
  1. Nếu chỉ giữ `1` GPU ban đêm và GPU đó gặp lỗi hoặc node Spot bị thu hồi (preemption notice 30–120 s), hệ thống phải chịu **`T_cold = 18 s`** trống hoàn toàn hoặc mất 1 nửa năng lực tức thời → hàng đợi vọt quá SLO `200 ms`, làm trễ cần gạt máng trượt trên băng chuyền vật lý.
  2. Nếu dùng `time-slicing` 2 pod chung 1 T4 vào giờ peak, nhiễu tranh chấp GPU làm đuôi `p95` mất ổn định.
- **Điểm hòa vốn:** Nếu chi phí xử lý kiện hàng rớt máng lỗi do sai SLO (nhân công phân loại lại + kẹt băng chuyền) ước tính khoảng `$0.02/kiện lỗi`: chỉ cần một lần preemption/hỏng `18 s` vào lúc `400–1,600 req/s` làm trễ `> 500` kiện đã gây thiệt hại `> $10/sự cố` — **ngang bằng toàn bộ phần tiền tiết kiệm trong cả ngày** (`$10.5/ngày`). Do đó, giữ tối thiểu `2` GPU On-Demand có HA và chỉ dùng Spot/time-slicing (hoặc Kueue preemption) cho tầng batch là lựa chọn kinh tế và an toàn hơn cho dây chuyền thời gian thực.
