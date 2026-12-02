# Nhật ký tối ưu GPU · Lab 17 (S1)

### Chẩn đoán Profile Baseline (`results/s1/profile_baseline_summary.json`)
- Median mỗi step (`batch = 16`): `waiting for data = 7.01 ms` vs `move + compute = 23.95 ms`.
- Trong bảng profiler: tổng CPU mỗi step là `31.16 ms` (`1.090 s / 35 steps`), nhưng GPU chỉ thực sự chạy kernel **`9.39 ms/step`** (`328.66 ms / 35 steps`).
- **Ba nút thắt lộ ra từ profile & code starter:**
  1. **Launch & CPU sync overhead:** `BATCH_SIZE = 16` quá nhỏ đối với GPU Ada Lovelace → 625 step/epoch, cộng với `loss.item()` và `print` gọi mỗi step ép CPU–GPU đồng bộ liên tục.
  2. **Data preprocessing trên CPU:** `ParcelImages.__getitem__` chuyển từng ảnh NumPy → PIL → resize bilinear `32×32 → 64×64` → `ToTensor()` → `Normalize()` trên 1 thread CPU (`NUM_WORKERS = 0`), rồi truyền tensor `float32` (lớn gấp 4 lần `uint8`) qua PCIe.
  3. **Tính toán FP32 & NCHW mặc định:** Chưa khai thác Tensor Core FP16 và layout `channels_last` của RTX 4050 (`sm_89`).

### Bảng kết quả thực đo từng Tag

| Tag | Nút thắt mục tiêu | Thay đổi (chỉ 1 nhóm mỗi lượt) | Train (`img/s`) | Loss tail (≤ 2.113) | Infer (`img/s`) | Speed-up Infer | p95 (`ms`) | Cold (`s`) | Agreement |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | — | Starter gốc | 774 | 1.837 | 2,081 | 1.00× | 5.26 | 0.16 | 1.000 |
| `workers4` | Thử giảm `data_wait` | Đặt `NUM_WORKERS = 4` (giữ nguyên mọi thứ khác) | **283** | 1.882 | **102** | **0.05×** | 26.25 | **19.10** | 1.000 |
| `batch128` | GPU đói batch + sync `.item()` | `NUM_WORKERS=0`, `BATCH_SIZE=128`, `INFER_BATCH=256`, `zero_grad(set_to_none=True)`, gom `loss.detach()` cuối epoch | 2,812 | 1.860 | 2,777 | 1.33× | 16.29 | 0.16 | 1.000 |
| `gpu_preproc` | PIL resize/norm CPU + payload `float32` | Dataset trả `uint8` `32×32`, `pin_memory=True`, `non_blocking=True`, resize+normalize trên GPU | 3,650 | 1.734 | 14,080 | 6.77× | 15.78 | 0.16 | 0.998 |
| `amp_fp16` | Chưa dùng Tensor Core FP16 | Train `autocast(fp16)` + `GradScaler`, infer `.half()` | **4,354** | 1.786 | 19,291 | 9.27× | 10.63 | 0.17 | 0.998 |
| `channels_last` | Layout NCHW chưa tối ưu cho Tensor Core | `channels_last` cho conv/input (tắt `cudnn.benchmark`) | 2,268 | 1.715 | **24,152** | **11.61×** | **7.88** | **0.18** | 0.996 |

### Giải thích các lượt đáng chú ý
- **Thay đổi không giúp ích (`workers4`):** Trên Windows, DataLoader dùng start method `spawn` (không có `fork`). Mỗi epoch, PyTorch phải khởi tạo mới 4 Python process con, import lại PyTorch, và ở `ParcelImages.__init__` mỗi worker phải đọc lại `cifar10k.npz` (34 MB) rồi gửi từng batch nhỏ `16` ảnh qua IPC pipe. Phí khởi tạo `spawn` khiến `cold_start` vọt từ `0.16 s` lên `19.10 s`, inference rơi từ `2,081` xuống `102 img/s` (`0.05×`), train rơi xuống `283 img/s`.
- **Chi tiết kỹ thuật khi thử nghiệm (nhật ký thực tế):**
  - Khi thử `batch128` với `lr=0.15`, các step đầu bị overshoot khiến `loss_tail_mean = 2.28` (vượt ngưỡng `2.113`), nên đã chỉnh lại `lr=0.05` để đạt `1.860` hợp lệ.
  - Khi thử bật `torch.backends.cudnn.benchmark = True` ở `channels_last`, cuDNN mất ~25s autotune ngay trong epoch đầu (vì chỉ có 79 step và batch cuối lẻ), kéo `train` xuống `353 img/s` và `cold` lên `3.8s`; bỏ `cudnn.benchmark` và giữ `channels_last` thuần giúp infer đạt **`24,152 img/s`** (`11.61×`).
- **Tác động tới Phần ③ (SLO & Batch):** Tăng `INFER_BATCH` từ `16` lên `256` làm throughput tăng **11.6×** (`2,081 → 24,152 img/s`), trong khi `p95` batch latency chỉ tăng nhẹ từ `5.26 ms` lên `7.88 ms` (vẫn thấp hơn rất nhiều so với SLO `200 ms`), nên hoàn toàn dùng được batch lớn hoặc dynamic batching cho tác vụ vision.