# Enterprise Internal-Docs RAG Chatbot (100x Scale)

> **Lưu ý:** Đây là khung dàn ý có sẵn các con số khớp với [design.yaml](design.yaml). Bạn hãy tự diễn đạt lại đầy đủ bằng lời của mình cho 8 câu hỏi theo [RUBRIC.md](../../RUBRIC.md) và [RULES.md](../../RULES.md).

## 1. Ứng dụng và tải
- Ứng dụng: Chatbot RAG hỏi đáp tài liệu nội bộ (SOP, HR, kỹ thuật).
- Đường đi 1 request: Client -> `rag-orchestrator` -> kiểm tra Redis semantic cache (20% hit) -> `embed-rerank-svc` + Qdrant vector DB -> `llm-vllm-svc` (Llama-3.1-8B-Instruct).
- Giả định tải 100x: `peak_rps = 20`, `peak_to_avg = 4` (tb 5 req/s), `slo_p95_ms = 2500`.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
- `rag-orchestrator`: IO-bound (Redis/Qdrant/streaming) -> dẫn chứng S2 (`w3` async `8.01×`, threads `9.02×`).
- `embed-rerank-svc` & `llm-vllm-svc`: GPU-bound (prefill compute-bound, decode memory-bandwidth-bound) -> dẫn chứng S1 (`11.61×` infer speed-up bằng batching + fp16 + `channels_last`, `X_gpu_img_s = 24152.11`, `T_cold_s = 0.181s`).

## 3. Sizing
- `rag-orchestrator`: `share=1.0`, `λ=20`, `X=10.0`, `ρ=0.7` -> `replicas_peak = 3`, `L = 20 × 0.12 = 2.4`.
- `embed-rerank-svc`: `share=0.8`, `λ=16`, `X=12.0`, `ρ=0.7` -> `replicas_peak = 2`, `L = 16 × 0.08 = 1.28`.
- `llm-vllm-svc`: `share=0.8`, `λ=16`, `X=4.5`, `ρ=0.7` -> `replicas_peak = 6`, `L = 16 × 1.8 = 28.8`.
- Headroom cold start: `λ·T_cold = 16 × 35 = 560` requests đến trong lúc 1 replica mới khởi động -> lý do dùng KEDA pre-warm cron.
- VRAM LLM (Llama-3.1-8B BF16 trên L40S 48 GB): `weights (~16 GB)` + `KV cache` (~0.13 MB/token -> ~1.05 GB cho 8k context/request, chứa > 20 request đồng thời trong ~27 GB còn lại).

## 4. Kiến trúc (vẽ đi)
- Bổ sung sơ đồ Mermaid / hình vẽ luồng 3 tầng + Redis semantic cache + Qdrant + KEDA ScaledObject.
- Giải thích vì sao scale bằng `queue_depth` (`vllm:num_requests_waiting`) thay vì CPU (`policy_cpu` p95 `211s` vs `policy_queue` p95 `1s` ở S2).

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- Peak: 6 × NVIDIA L40S 48 GB (`llm-vllm-svc`) + 2 × NVIDIA L4 24 GB (`embed-rerank-svc`), chế độ `dedicated`.
- Chia sẻ quota giữa serving online và job re-index ban đêm qua `Kueue` (`ClusterQueue` 8 GPU + preemption).

## 6. Manifest (đặt trong manifests/)
- `llm-vllm-deployment.yaml`, `embed-rerank-deployment.yaml`, `keda-and-kueue.yaml`.

## 7. Khi nó hỏng
- KV-cache exhaustion & preemption storm (PDF prompt quá dài).
- Vector index stale/hỏng sau batch re-ingestion ban đêm.
- Burst 09:00 AM va chạm cold start 35s của `llm-vllm-svc`.

## 8. Chi phí và một phương án rẻ hơn
- Hiện tại: `$1.50/GPU-h` blended, `72 GPU-h/ngày` (min) -> `192 GPU-h/ngày` (peak), `~$0.34 / 1,000 requests`.
- Phương án rẻ hơn + đánh đổi: Lượng tử hóa Llama-3.1-8B sang AWQ/FP8 (~4.5–8 GB weights) chạy trên L4 24 GB rẻ hơn (~$0.75/GPU-h), đánh đổi suy giảm nhẹ độ chính xác câu trả lời dài/RAG phức tạp và phụ thuộc chất lượng lượng tử hóa.
