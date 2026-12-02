# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Trương Hoàng Tùng
- MSSV: 2A202603651
- Lớp: L3A
- Email: 26ai.tungth2@vinuni.edu.vn
- Link repo bài nộp: https://github.com/Dobit25/K5-L3L4-Track2-Day17-TruongHoangTung-2A202603651-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2: Cùng 1 máy laptop Windows 11 (AMD64, 16 logical CPUs), GPU NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM, driver 610.74, compute capability 8.9, CUDA UMD 13.3); .venv dùng CPython 3.12.14, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126, cuDNN 91002 (và môi trường riêng CPython 3.14.7+freethreaded trong data/.venv314t cho bonus 3.14t).
- Nguồn S1: Số đo GPU thật của chính mình trên RTX 4050 local (không dùng fixture dự phòng), lưu tại [env.json](../../results/env.json) và [s1.json](../../results/s1.json) (`valid: true`). Lý do: laptop có sẵn GPU NVIDIA hỗ trợ CUDA/Tensor Core FP16 (`sm_89`), giúp tự cài stack và kiểm chứng đầy đủ verification ladder.

## 2. Tóm tắt cách làm

- Cài stack GPU local + kiểm tra check env / check local (CP1).
- Profile baseline S1 trước khi sửa → xác định 3 nút thắt (batch nhỏ 16 + .item() sync, PIL CPU + truyền float32, chưa dùng FP16/channels_last) → tối ưu từng bước qua 5 tag (gồm 1 bước workers4 không giúp ích) → export results/s1.json (CP2).
- Ghi & commit dự đoán S2 trước khi đo (feef08c) → sửa demo_spawn và executors (spawn + asyncio.Semaphore) → đo matrix 12/12 ô & scaling W1 → sửa sharding (parcel_id + blake2b) → viết policy_queue so sánh với policy_cpu → export results/s2.json (CP3–CP4).
- Thiết kế Enterprise Internal-Docs RAG Chatbot (100× scale) trong submission/s3/ gồm design.yaml, DESIGN.md (8 câu hỏi) và 3 file Kubernetes manifest, dẫn số thực đo từ S1/S2 (CP5).
- Thực hiện thêm 4 mục Bonus: verification ladder GPU local, gloo all-reduce, Python 3.14t free-threaded, và YOLOX-tiny + ONNX Runtime GPU.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích & tổng hợp: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [s1.json](../../results/s1.json), code tối ưu tại [pipeline.py](../../lab/s1/pipeline.py).
- Raw benchmark & profile: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [bench_baseline.json](../../results/s1/bench_baseline.json) (`18a19f4`), [bench_workers4.json](../../results/s1/bench_workers4.json) (`6bbf475`), [bench_batch128.json](../../results/s1/bench_batch128.json) (`5bf4f8b`), [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) (`7482c94`), [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) (`c732e04`), [bench_channels_last.json](../../results/s1/bench_channels_last.json) (`91e5fac`).
- Tag export (`1a4c6c0`): **`channels_last`** (`infer 24,152 img/s` = `11.61×`, `p95 = 7.88 ms`, `T_cold = 0.181 s`, `agreement = 0.996`); train tốt nhất ở **`amp_fp16`** (`4,354 img/s` = `5.62×`, `loss_tail = 1.786`).
- Thay đổi không giúp ích: **`workers4`** (`NUM_WORKERS = 4` trên Windows `spawn`) làm train tụt `774 → 283 img/s`, infer tụt `2,081 → 102 img/s` (`0.05×`), `cold` vọt `0.16s → 19.1s` do tạo mới 4 process con và reload `cifar10k.npz` mỗi pass.

### S2 — Cụm worker

- Phân tích & tổng hợp: [predictions.yaml](../../submission/s2/predictions.yaml) (commit `feef08c` trước matrix), [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json).
- Bằng chứng chi tiết: [demo_spawn.py](../../lab/s2/demo_spawn.py) + [executors.py](../../lab/s2/executors.py) + [matrix.json](../../results/s2/matrix.json) (`12/12` ô, `n=8`) + [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (Amdahl `s ≈ 0.217`, commit `7eb13c8`); [shard.py](../../lab/s2/shard.py) + [shard.json](../../results/s2/shard.json) (`6000/6000`, `0` mất/trùng, `imbalance 1.03×`, commit `7d34dca`); [policy.py](../../lab/s2/policy.py) + [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 211s`, `cost = 48,799.8`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 1s`, `cost = 540.0`, seed `1415`, commit `80cf165`).

### S3 — Thiết kế scale

- Ứng dụng chọn: **Enterprise Internal-Docs RAG Chatbot (100× Scale)** (`peak_rps = 20`, `SLO p95 = 2,500 ms`, 3 tầng).
- Thiết kế & 8 câu hỏi: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (`5f92854`).
- 3 Manifests: [llm-vllm-deployment.yaml](../../submission/s3/manifests/llm-vllm-deployment.yaml), [embed-rerank-deployment.yaml](../../submission/s3/manifests/embed-rerank-deployment.yaml), [keda-and-kueue.yaml](../../submission/s3/manifests/keda-and-kueue.yaml).
- Bonus (`3e7c330`):
  - GPU local verification ladder (`+1`): [verify_local_gpu.py](../../submission/bonus/verify_local_gpu.py) → [local_gpu_ladder.json](../../results/bonus/local_gpu_ladder.json) và [STACK.md](../../submission/s1/STACK.md).
  - `gloo` all-reduce (`+2`): [bench_gloo_allreduce.py](../../submission/bonus/bench_gloo_allreduce.py) → [gloo_allreduce.json](../../results/bonus/gloo_allreduce.json).
  - Python `3.14t` free-threaded (`+1`): [bench_py314t.py](../../submission/bonus/bench_py314t.py) → [py314t_comparison.json](../../results/bonus/py314t_comparison.json) (`4.03×` vs `0.82×` ở `n=8`).
  - YOLOX-tiny + ONNX Runtime GPU (`+6`): [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md), [bench_yolox.py](../../submission/yolox/bench_yolox.py) → [yolox_bench.json](../../results/bonus/yolox_bench.json) (`fp16_cl_b16` đạt `994.0 img/s` = `10.47×`, ORT GPU `b1` đạt `138.9 img/s` = `1.46×`, sai số box `0.0107 px`).

## 4. Quyết định kỹ thuật

- Chuyển resize/normalize từ PIL CPU sang GPU với uint8 32×32 + pin_memory (7482c94) → infer nhảy 2,777 → 14,080 img/s (giảm 16× payload PCIe, giữ agreement = 0.998).
- Tắt cudnn.benchmark ở channels_last (91e5fac) sau khi đo thấy autotune tốn ~25s trên 1 epoch 79 step → infer vọt 7,618 → 24,152 img/s, cold giảm 3.8s → 0.18s.
- Thiết kế policy_queue (80cf165) kết hợp ước lượng λ, độ dốc tăng tải theo cold_s, xả hàng đợi và bảo vệ worker starting → giảm cost trên seed 1415 từ 48,799.8 xuống 540.0 và đạt 0.57×–0.75× reference trên cả 6 seed công khai.
- 24,152 img/s: Đo ở pass 2 của lab/s1/bench.py trên 2,000 ảnh test cifar10k.npz (batch 256, có torch.cuda.synchronize() mỗi batch), đơn vị ảnh/giây. Nếu giảm INFER_BATCH về 16 để giảm độ trễ từng batch, throughput sẽ tụt mạnh vì GPU không đủ việc song song cho SM/Tensor Core; nếu tăng kích thước ảnh từ 64×64 lên 224×224 (tăng ~12× pixel), số FLOPs/bộ nhớ tăng theo bình phương nên img/s giảm mạnh và có thể chạm giới hạn VRAM 6 GB ở batch 256.

## 5. Khó khăn và cách xử lý

- **Môi trường Windows & tải dữ liệu:** `python` hệ thống trỏ vào WindowsApps stub bị chặn quyền thực thi và tải CIFAR-10 từ `cs.toronto.edu` rất chậm (~100 KB/s) → dựng `.venv` CPython `3.12.14` bằng `uv`, kiểm chứng `check local` / `check env` đạt 100%, và tải bản sao chuẩn khớp MD5 `C58F30108F718F92721AF3B95E74349A` trước khi chạy `python run.py s1 data` tạo `data/cifar10k.npz`.
- **Overshoot loss & autotune overhead ở S1:** Thử `lr=0.15` cho `batch128` làm `loss_tail_mean = 2.28` (> ngưỡng `2.113`) → điều chỉnh về `lr=0.05` đạt `1.860`; bật `torch.backends.cudnn.benchmark = True` ở `channels_last` gây tốn ~25s autotune trong 1 epoch ngắn (`cold = 3.8s`) → tắt `cudnn.benchmark` giúp infer đạt `24,152 img/s` (`cold = 0.181s`).
- **Xung đột dependency khi chạy Bonus YOLOX-tiny:** (a) `yolox/data/__init__.py` đòi `pycocotools` dù chỉ inference → stub nhẹ `pycocotools.coco`; (b) PyTorch `2.14` mặc định `weights_only=True` → truyền `weights_only=False`; (c) `onnxruntime-gpu 1.32.0` thiếu `cublasLt64_13.dll` (CUDA 13) → cài bản `1.22.0` (CUDA 12) và trỏ `PATH`/`os.add_dll_directory` sang `torch\lib` → `CUDAExecutionProvider` chạy ổn định.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 & kết quả tự kiểm:**
  - `python run.py status`: đạt `14/14`.
  - `python run.py s3 check`: `23/23 checks pass`.
  - `python run.py grade`: `67/67` điểm script ước tính (`25/25` S1, `30/30` S2, `12/12` S3); `FROZEN bad: []`.
  - **Phân biệt điểm:** `67/67` chỉ là ước tính phần script công khai (lưu ý `GPU_THRESHOLDS_CALIBRATED = False` trong `grader/thresholds.py`); còn 33 điểm phần TA chấm (J), vấn đáp 2 phút, chấm seed ẩn trên máy sạch và tối đa 10 điểm Bonus chưa được chấm.
- **Khai báo sử dụng AI ([RULES.md](../../RULES.md)):**
  - **Công cụ & mục đích:** Dùng trợ lý AI (**Antigravity**) để hỗ trợ thiết lập môi trường `.venv` với `uv`, phân tích lỗi runtime, gợi ý hướng tối ưu `lab/s1/pipeline.py`, sửa starter `lab/s2/` (`demo_spawn.py`, `executors.py`, `shard.py`, `policy_queue`).
  - **Phần tự kiểm chứng & tự làm:** Tự xác nhận phương án dự đoán S2 trước khi đo (`feef08c`), tự chọn chủ đề Chatbot RAG 100×, toàn bộ file JSON trong `results/` đều sinh ra từ lệnh đo thật trên máy RTX 4050 local với MSSV `2A202603651` (không bịa hay sửa tay số đo), tự chạy kiểm chứng `status` / `s3 check` / `grade` / `FROZEN`, và rà soát hoàn thiện báo cáo cùng các tài liệu phân tích.

## 7. Tài liệu tham khảo

Repo đề bài Lab 17: https://github.com/VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform (khung bài tập, benchmark và hướng dẫn docs/).
Bộ dữ liệu CIFAR-10 (Krizhevsky, 2009) qua torchvision.datasets.CIFAR10 (mirror lưu trữ MD5 chuẩn c58f30108f718f92721af3b95e74349a: https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz).
YOLOX (Megvii, Apache-2.0): source tag 0.3.0 (https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0), weights yolox_tiny.pth release 0.1.1rc0 (https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth), ảnh mẫu dog.jpg (https://github.com/Megvii-BaseDetection/YOLOX/blob/0.3.0/assets/dog.jpg).
Tài liệu chính thức PyTorch (torch.amp, torch.distributed Gloo, channels_last), ONNX Runtime GPU CUDA Execution Provider, vLLM, KEDA và Kueue (tham khảo kiến trúc và thông số manifest Phần ③).
