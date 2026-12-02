# Setup & Benchmark · YOLOX-tiny (và Bonus S2)

- **Nguồn:** Weights `yolox_tiny.pth` (`0.1.1rc0`, ~38.9 MB), ảnh `assets/dog.jpg` và source tag `0.3.0` từ `Megvii-BaseDetection/YOLOX` (lưu trong `data/yolox/`).
- **Môi trường:** Windows 11, Python `3.12.14`, PyTorch `2.14.1+cu126`, `onnx 1.23.2`, `onnxruntime-gpu 1.22.0`, `opencv-python-headless 5.1.0.95`.

### Lệnh tái lập (từ root repo)
```powershell
New-Item -ItemType Directory -Force data\yolox | Out-Null
curl.exe -L -f -o data\yolox\yolox_tiny.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
curl.exe -L -f -o data\yolox\dog.jpg https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/0.3.0/assets/dog.jpg
git clone --depth 1 --branch 0.3.0 https://github.com/Megvii-BaseDetection/YOLOX.git data\yolox\YOLOX

uv pip install --python .venv\Scripts\python.exe opencv-python-headless loguru tqdm tabulate thop onnx onnxscript "onnxruntime-gpu==1.22.0"
.venv\Scripts\python.exe submission\yolox\bench_yolox.py
.venv\Scripts\python.exe submission\bonus\bench_gloo_allreduce.py
.venv\Scripts\python.exe submission\bonus\bench_py314t.py
```
- **3 lỗi thực tế gặp phải & cách xử lý:**
  1. `ModuleNotFoundError: No module named 'pycocotools'` khi import `yolox.data.data_augment` (do `yolox/data/__init__.py` import `coco.py` dù chỉ chạy inference) → cài các gói tối thiểu (`opencv-python-headless`, `loguru`, `tqdm`, `tabulate`, `thop`) và thêm stub `pycocotools.coco` trong `bench_yolox.py` thay vì `pip install -e .` để không phải build C `cocoapi`.
  2. `torch.load` mặc định `weights_only=True` trên PyTorch mới báo lỗi với checkpoint `yolox_tiny.pth` → dùng `torch.load(..., weights_only=False)`.
  3. `onnxruntime-gpu==1.32.0` (bản mới nhất) báo lỗi thiếu `cublasLt64_13.dll` (đòi CUDA 13), trong khi PyTorch dùng CUDA 12.6 → hạ xuống `onnxruntime-gpu==1.22.0` (CUDA 12 + cuDNN 9) và thêm `torch\lib` vào `PATH` + `os.add_dll_directory` để kích hoạt `CUDAExecutionProvider`.
- **Số liệu đo (`results/bonus/yolox_bench.json`):**
  - Breakdown `batch=1` trên `dog.jpg` (5 vật thể: `bicycle, car, cat, dog, truck`): CPU preproc `1.307 ms` + GPU forward `11.931 ms` + CPU postproc/NMS `1.097 ms` (CPU chiếm `16.8%` tổng `14.335 ms`).
  - PyTorch GPU forward: `fp32_b1 = 94.9 img/s` (`10.54 ms`) → `fp32_b16 = 539.5 img/s` (`5.68×`) → `fp16_b16 = 917.0 img/s` (`9.66×`) → **`fp16_cl_b16 = 994.0 img/s` (`10.47×`, `16.10 ms`)**.
  - ONNX Runtime GPU (`CUDAExecutionProvider`, IOBinding): `b=1` đạt **`138.9 img/s` (`7.20 ms`, `1.46×` so với PyTorch fp32 `b=1`)**, `b=16` đạt `530.9 img/s`; số lượng detection khớp `5/5` và sai lệch tọa độ box tối đa chỉ **`0.0107 px`** (`raw_mean_abs_diff = 0.00316`).

### `gloo` All-Reduce vs Ring (`results/bonus/gloo_allreduce.json`)
- Chạy `torch.distributed` backend `gloo` trên CPU cho `N = 2, 4` với kích thước tensor `4 MB, 16 MB, 64 MB`.
- Lấy băng thông hiệu dụng tại `N=2, 64 MB`: $B = \frac{2(2-1)/2 \cdot 64\text{ MB}}{0.4411\text{ s}} = 145.09\text{ MB/s}$.
- Tại `N=2`: `16 MB` đo `110.17 ms` gần khớp tuyệt đối công thức ring `110.28 ms` (`ratio = 0.999`), còn `4 MB` chỉ `9.28 ms` (`ratio = 0.337`) vì `gloo` chọn thuật toán khác / buffer L3 vừa hơn với tensor nhỏ. Tại `N=4`, `64 MB` chỉ mất `162.53 ms` (so với `661.65 ms` theo ring tuyến tính, `ratio = 0.246`) vì Gloo sử dụng thuật toán `halving-doubling` / cây song song trên loopback cho `N=4` (power of 2) thay vì ring tuần tự.

### Python 3.14t free-threaded vs Python 3.12 (`results/bonus/py314t_comparison.json`)
- Python `3.12.14` (`gil_enabled = true`): `W1` 8 threads chỉ đạt **`0.821×`** (`1.877 s` vs `seq 1.540 s`).
- Python `3.14.7 free-threading` (`gil_enabled = false`): `W1` scale thật sự theo số thread: `n=1: 0.880×` → `n=2: 1.332×` → `n=4: 2.321×` → **`n=8: 4.030×` (`0.390 s` vs `seq 1.570 s`)**. Kết luận: bỏ GIL giúp code Python thuần đa luồng chạy song song thật mà không phải trả chi phí `spawn` process.