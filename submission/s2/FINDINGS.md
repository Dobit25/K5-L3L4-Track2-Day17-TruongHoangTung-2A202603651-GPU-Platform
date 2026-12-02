# Phân tích thực nghiệm cụm worker · Lab 17 (S2)

### Bảng dự đoán (`submission/s2/predictions.yaml`) vs số đo (`results/s2/matrix.json`, `n=8`)

| Workload | Mode | Dự đoán | Thực đo (speed-up) | Thời gian đo (`s`) | Nhận xét & giải thích sai lệch |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần) | `sequential` | 1.00× | 1.00× | 1.577 | Mốc chuẩn |
| **W1** | `threads` | 0.90× | **0.71×** | 2.227 | Đúng hướng (< 1×): GIL khóa luồng Python chạy tuần tự, thêm contention đổi ngữ cảnh làm chậm hơn 1 luồng (~29%). |
| **W1** | `processes` | 4.50× | **2.32×** | 0.678 | Đúng xu hướng nhanh nhất cho W1 nhưng thấp hơn dự đoán `4.5×`: 16 task chỉ tốn ~1.58s tuần tự, nên phí khởi tạo 8 process `spawn` trên Windows (~0.4–0.5s) chiếm tỷ trọng lớn. |
| **W1** | `async` | 1.00× | **0.76×** | 2.078 | Chạy hàm sync CPU-bound thẳng trong 1 event loop nên không nhường được cho coroutine khác. |
| **W2** (`sha256` C) | `sequential` | 1.00× | 1.00× | 1.372 | Mốc chuẩn |
| **W2** | `threads` | 5.00× | **6.57×** | 0.209 | Nhanh hơn dự đoán (`5.0×`): `hashlib.sha256` nhả GIL trong thư viện C (`OpenSSL`), trên CPU 16 luồng phần cứng 8 threads chạy song song gần như không có phí `spawn`. |
| **W2** | `processes` | 4.00× | **2.49×** | 0.551 | Chậm hơn `threads` rõ rệt (`0.55s` vs `0.21s`) vì phải trả thêm chi phí `spawn` 8 process cho một job chỉ dài `0.21s`. |
| **W2** | `async` | 1.00× | **1.06×** | 1.295 | Chạy C blocking trong event loop duy nhất nên không song song hóa được. |
| **W3** (Socket 60 ms) | `sequential` | 1.00× | 1.00× | 6.896 | Mốc chuẩn (`96 × ~71.8 ms`) |
| **W3** | `threads` | 7.20× | **9.02×** | 0.764 | Rất sát lý tưởng (thậm chí > 8× nhẹ do biến động jitter/sequential đo hơi cao hơn `96×60ms` vì chi phí kết nối/lịch OS); chờ socket nhả GIL hoàn toàn. |
| **W3** | `processes` | 4.20× | **6.38×** | 1.081 | Khá hơn dự đoán (`4.2×`) vì tổng thời gian 96 task IO dài (`6.9s`) giúp khấu hao phí `spawn` tốt hơn W1/W2, nhưng vẫn chậm hơn `threads`/`async`. |
| **W3** | `async` | 7.50× | **8.01×** | 0.861 | Đạt đúng giới hạn lý tưởng `n=8` nhờ `asyncio.Semaphore(8)` nhẹ, không tốn thread/process. |

### Đường scaling W1 & Định luật Amdahl (`results/s2/scale_w1_processes.json`)
- Số đo: `n=1: 1.802s (S=1.00, eff=100%)` → `n=2: 1.069s (S=1.686, eff=84%)` → `n=4: 0.735s (S=2.453, eff=61%)` → `n=8: 0.628s (S=2.871, eff=36%)`.
- Từ công thức $S(n) = \frac{1}{s + (1 - s)/n} \Rightarrow s = \frac{1/S(n) - 1/n}{1 - 1/n}$:
  - `n=2`: $s = 0.186$
  - `n=4`: $s = 0.210$
  - `n=8`: $s = 0.255$
  - **Trung bình $s \approx 0.217$** (~21.7% phần không song song được).
- **Ý nghĩa:** Với workload CPU Python thuần ngắn (~1.8s), gần 1/5 thời gian là phần tuần tự (`spawn` process mới, import module, pickle/trả kết quả qua pipe). Do $s \approx 0.217$, giới hạn lý thuyết tối đa dù tăng $n \to \infty$ chỉ là $1/s \approx 4.6\times$, và ở $n=8$ hiệu suất đã tụt xuống `36%`.

### Sharding & So sánh Policy A (`cpu`) vs Policy B (`queue`)
- **Sharding (`lab/s2/shard.py`):** Starter có 2 lỗi: (1) dùng `parcel_id.split("-")[0]` (theo kho) làm kho `HCM` (chiếm 9/20 tổng phân bố trong `DEPOTS`) gánh nặng vượt ngưỡng; (2) dùng hàm `hash()` tích hợp của Python vốn có `PYTHONHASHSEED` ngẫu nhiên trên mỗi process `spawn`, dẫn tới mỗi worker tính ra shard khác nhau → mất và trùng kiện. Sửa bằng `parcel_id` đầy đủ + `hashlib.blake2b` giúp xử lý `6,000/6,000` kiện đúng 1 lần, `0` mất, `0` trùng, `imbalance = 1.03×`.
- **Autoscaler (`results/s2/autoscale_cpu_sim.json` vs `autoscale_queue_sim.json`, seed `1415`, `cold_s = 0.181 s`):**
  - **Policy A (`cpu`):** Vì worker là IO-bound (mỗi worker bận 100% chỉ tiêu thụ `15%` CPU theo `CPU_PER_BUSY = 0.15`), trong khi target của HPA là `60%`, `policy_cpu` **không bao giờ scale up** (`scale_changes = 0`, giữ nguyên 1 worker). Kết quả: hàng đợi dồn lên > 1,700 task, `p95 wait = 211 s`, vi phạm SLO `95.0%`, `worker_seconds = 296`, **`cost = 48,799.8`**.
  - **Policy B (`queue`):** Ước lượng arrival rate (`λ`) + độ dốc tăng trưởng + tốc độ xả hàng đợi (`waiting / drain_s`), bảo vệ worker đang `starting` khi còn hàng đợi, và dùng cửa sổ giữ tải trước khi scale down. Kết quả: `p95 wait = 1 s`, vi phạm SLO **`0.0%`**, `worker_seconds = 540`, **`cost = 540.0`** (giảm chi phí tổng **~90×**), và trên 6 cặp seed/cold công khai (`10s` & `40s`) đạt **`0.57×–0.75×`** chi phí tham chiếu (`≤ 1.25×`).