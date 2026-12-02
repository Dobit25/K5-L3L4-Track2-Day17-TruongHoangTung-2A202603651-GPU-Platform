# Stack GPU · Lab 17 (S1)

```text
[Phần cứng GPU]       NVIDIA GeForce RTX 4050 Laptop GPU · Ada Lovelace · 6,141 MiB VRAM · Compute Capability 8.9 (sm_89)
        │
[Driver / KMD-UMD]    NVIDIA Driver 610.74 (WDDM, Windows 11 AMD64) · CUDA Driver UMD 13.3
        │
[CUDA & Thư viện]     CUDA Runtime 12.6 (bundled trong wheel torch) · cuDNN 9.10.2 (91002)
        │
[Framework & Python]  PyTorch 2.14.1+cu126 · torchvision 0.29.1+cu126 · CPython 3.12.14 (.venv)
        │
[Workload S1]         ResNet-18 (64×64 input) · AMP fp16 + channels_last → 24,152 img/s infer (p95 = 7.88 ms)
```

### Verification Ladder 4 tầng cài GPU local (Bonus)
1. **Tầng 1 - Hardware & Driver:** `nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv` → `NVIDIA GeForce RTX 4050 Laptop GPU`, driver `610.74`, `6141 MiB`, `8.9`.
2. **Tầng 2 - Runtime & Packages:** `python -m pip` / `uv` cài `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, CUDA `12.6`, cuDNN `91002`.
3. **Tầng 3 - Device Visibility:** `python run.py check env` → `cuda_available: true`, `gpu: "NVIDIA GeForce RTX 4050 Laptop GPU"`, `capability: [8, 9]` lưu trong `results/env.json`.
4. **Tầng 4 - Compute Smoke Test (`1024×1024` matmul warmed-up):** Script `submission/bonus/verify_local_gpu.py` (`results/bonus/local_gpu_ladder.json`):
   - `fp32`: median `0.4346 ms` (min `0.3886 ms`)
   - `fp16` (Tensor Core `sm_89`): median `0.2037 ms` (min `0.1781 ms`, nhanh hơn **2.13×**).

### Trả lời 2 câu hỏi trong `docs/s1-gpu.md`
1. **Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ:**
   - **Lỗi gì:** `CUDA driver version is insufficient for CUDA runtime version` (hoặc `torch.cuda.is_available()` trả `False` kèm cảnh báo/RuntimeError khi khởi tạo CUDA context).
   - **Nằm ở tầng nào:** Nằm ở **ranh giới giữa CUDA Runtime / User-mode Driver (UMD) và NVIDIA Kernel Driver (KMD)**. Driver của hệ điều hành quyết định phiên bản CUDA tối đa được hỗ trợ (forward compatibility chỉ cho phép driver mới chạy runtime cũ, không cho phép driver cũ chạy runtime mới trừ khi cài thêm `cuda-compat` trên Linux server).
2. **Một image chỉ build cho `sm_90` (Hopper H100) chạy trên RTX 4050 (`sm_89`):**
   - **Ra sao:** Khi chạy kernel CUDA không có cubin cho `sm_89` và không nhúng PTX tương thích ngược, PyTorch báo lỗi `CUDA error: no kernel image is available for execution on the device` (hoặc `torch.cuda.get_device_capability()` cảnh báo không tương thích kiến trúc `sm_89` vs `sm_90`). Lý do: mã máy SASS biên dịch riêng cho kiến trúc Hopper (`sm_90`) không chạy được trên nhân Ada Lovelace (`sm_89`).