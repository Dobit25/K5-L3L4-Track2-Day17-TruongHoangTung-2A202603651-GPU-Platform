"""Bonus: YOLOX-tiny inference benchmark (PyTorch optimization + bottleneck breakdown + ONNX Runtime GPU)."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YOLOX_REPO = ROOT / "data" / "yolox" / "YOLOX"
if str(YOLOX_REPO) not in sys.path:
    sys.path.insert(0, str(YOLOX_REPO))

# YOLOX's yolox/data/__init__.py eagerly imports coco.py -> pycocotools even for inference.
# Provide a minimal stub if pycocotools is not installed so inference works without compiling cocoapi.
if "pycocotools" not in sys.modules:
    _pycoco = types.ModuleType("pycocotools")
    _pycoco_coco = types.ModuleType("pycocotools.coco")
    _pycoco_coco.COCO = object
    _pycoco.coco = _pycoco_coco
    sys.modules["pycocotools"] = _pycoco
    sys.modules["pycocotools.coco"] = _pycoco_coco

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# Make PyTorch's CUDA/cuDNN DLLs visible to onnxruntime-gpu on Windows if needed.
_TORCH_LIB = Path(torch.__file__).resolve().parent / "lib"
if _TORCH_LIB.exists():
    os.environ["PATH"] = str(_TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_TORCH_LIB))

import onnxruntime as ort  # noqa: E402
from yolox.data.data_augment import preproc  # noqa: E402
from yolox.data.datasets import COCO_CLASSES  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

WEIGHTS = ROOT / "data" / "yolox" / "yolox_tiny.pth"
DOG_IMG = ROOT / "data" / "yolox" / "dog.jpg"
ONNX_PATH = ROOT / "data" / "yolox" / "yolox_tiny.onnx"
OUT_JSON = ROOT / "results" / "bonus" / "yolox_bench.json"


def _bench_cuda(fn, warmup: int = 10, iters: int = 40) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms


def _load_model():
    exp = get_exp(None, "yolox-tiny")
    model = exp.get_model()
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return exp, model


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for YOLOX benchmark")
    device = torch.device("cuda")
    exp, model = _load_model()
    model = model.to(device)
    img_bgr = cv2.imread(str(DOG_IMG))
    if img_bgr is None:
        raise FileNotFoundError(f"Missing {DOG_IMG}")
    input_size = exp.test_size  # (416, 416)

    # 1. Verify detections on dog.jpg
    img_np, ratio = preproc(img_bgr, input_size)
    x1_fp32 = torch.from_numpy(img_np).unsqueeze(0).to(device)
    with torch.no_grad():
        raw_pt = model(x1_fp32)
        dets = postprocess(raw_pt.clone(), exp.num_classes, conf_thre=0.25, nms_thre=0.45)[0]

    detections = []
    if dets is not None:
        for row in dets.cpu().numpy():
            cls_id = int(row[6])
            score = float(row[4] * row[5])
            box = [round(float(v / ratio), 1) for v in row[:4]]
            detections.append({"class": COCO_CLASSES[cls_id], "score": round(score, 4), "box_xyxy": box})

    # 2. Stage-by-stage breakdown at batch=1 (CPU preproc vs GPU forward vs CPU NMS/postprocess)
    t_pre, t_fwd, t_nms = [], [], []
    with torch.no_grad():
        for _ in range(5):
            im, _ = preproc(img_bgr, input_size)
            xt = torch.from_numpy(im).unsqueeze(0).to(device)
            _ = postprocess(model(xt), exp.num_classes, conf_thre=0.25, nms_thre=0.45)
        torch.cuda.synchronize()
        for _ in range(30):
            t0 = time.perf_counter()
            im, _ = preproc(img_bgr, input_size)
            xt = torch.from_numpy(im).unsqueeze(0)
            t1 = time.perf_counter()
            xg = xt.to(device)
            out = model(xg)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            out_cpu = out.cpu()
            _ = postprocess(out_cpu, exp.num_classes, conf_thre=0.25, nms_thre=0.45)
            t3 = time.perf_counter()
            t_pre.append((t1 - t0) * 1000.0)
            t_fwd.append((t2 - t1) * 1000.0)
            t_nms.append((t3 - t2) * 1000.0)

    med_pre = statistics.median(t_pre)
    med_fwd = statistics.median(t_fwd)
    med_nms = statistics.median(t_nms)
    med_tot = med_pre + med_fwd + med_nms
    breakdown = {
        "cpu_preproc_ms": round(med_pre, 3),
        "gpu_forward_ms": round(med_fwd, 3),
        "cpu_postproc_nms_ms": round(med_nms, 3),
        "total_pipeline_ms": round(med_tot, 3),
        "cpu_share_pct": round(100.0 * (med_pre + med_nms) / med_tot, 1),
    }

    # 3. PyTorch GPU forward benchmarks: fp32_b1, fp32_b16, fp16_b16, fp16_cl_b16
    x16_fp32 = x1_fp32.repeat(16, 1, 1, 1).contiguous()
    configs = {}

    with torch.no_grad():
        lat = _bench_cuda(lambda: model(x1_fp32))
        m_ms = statistics.median(lat)
        configs["pytorch_fp32_b1"] = {"batch": 1, "median_ms": round(m_ms, 3), "img_s": round(1000.0 / m_ms, 1)}

        lat = _bench_cuda(lambda: model(x16_fp32))
        m_ms = statistics.median(lat)
        configs["pytorch_fp32_b16"] = {"batch": 16, "median_ms": round(m_ms, 3), "img_s": round(16000.0 / m_ms, 1)}

        _, model_fp16 = _load_model()
        model_fp16 = model_fp16.to(device).half().eval()
        x16_fp16 = x16_fp32.half()
        lat = _bench_cuda(lambda: model_fp16(x16_fp16))
        m_ms = statistics.median(lat)
        configs["pytorch_fp16_b16"] = {"batch": 16, "median_ms": round(m_ms, 3), "img_s": round(16000.0 / m_ms, 1)}

        model_cl = model_fp16.to(memory_format=torch.channels_last)
        x16_cl = x16_fp16.to(memory_format=torch.channels_last)
        lat = _bench_cuda(lambda: model_cl(x16_cl))
        m_ms = statistics.median(lat)
        configs["pytorch_fp16_cl_b16"] = {"batch": 16, "median_ms": round(m_ms, 3), "img_s": round(16000.0 / m_ms, 1)}

    base_img_s = configs["pytorch_fp32_b1"]["img_s"]
    for v in configs.values():
        v["speedup_vs_b1"] = round(v["img_s"] / base_img_s, 2)

    # 4. Export ONNX (dynamic batch) and benchmark ONNX Runtime GPU
    _, model_export = _load_model()
    model_export = model_export.to(device).eval()
    dummy = torch.randn(1, 3, input_size[0], input_size[1], device=device)
    torch.onnx.export(
        model_export,
        dummy,
        str(ONNX_PATH),
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active_providers = sess.get_providers()
    if "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(f"CUDAExecutionProvider failed to initialize; active={active_providers}")
    ort_out_b1 = sess.run(["output"], {"images": x1_fp32.cpu().numpy()})[0]
    diff = np.abs(ort_out_b1 - raw_pt.cpu().numpy())
    ort_dets = postprocess(torch.from_numpy(ort_out_b1).clone(), exp.num_classes, conf_thre=0.25, nms_thre=0.45)[0]
    det_diff = float((dets.cpu()[:, :5] - ort_dets[:, :5]).abs().max().item()) if (dets is not None and ort_dets is not None and len(dets) == len(ort_dets)) else None

    ort_results = {}
    for b, arr in [(1, x1_fp32.cpu().numpy()), (16, x16_fp32.cpu().numpy())]:
        io_binding = sess.io_binding()
        t_in = torch.from_numpy(arr).to(device).contiguous()
        io_binding.bind_input(
            name="images",
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(t_in.shape),
            buffer_ptr=t_in.data_ptr(),
        )
        io_binding.bind_output("output", "cuda")
        lat = _bench_cuda(lambda: sess.run_with_iobinding(io_binding))
        m_ms = statistics.median(lat)
        img_s = (b * 1000.0) / m_ms
        ort_results[f"onnxruntime_gpu_fp32_b{b}"] = {
            "batch": b,
            "median_ms": round(m_ms, 3),
            "img_s": round(img_s, 1),
            "speedup_vs_pt_b1": round(img_s / base_img_s, 2),
        }

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "active_ort_providers": active_providers,
        "input_size": list(input_size),
        "onnx_size_mb": round(ONNX_PATH.stat().st_size / 1e6, 2),
        "dog_detections": detections,
        "b1_pipeline_breakdown": breakdown,
        "pytorch_benchmarks": configs,
        "onnxruntime_gpu_benchmarks": ort_results,
        "onnx_vs_pytorch_diff": {
            "raw_max_abs_diff": float(diff.max()),
            "raw_mean_abs_diff": float(diff.mean()),
            "filtered_det_count_pt": len(dets) if dets is not None else 0,
            "filtered_det_count_ort": len(ort_dets) if ort_dets is not None else 0,
            "filtered_det_box_max_diff_px": det_diff,
        },
        "time": time.time(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
