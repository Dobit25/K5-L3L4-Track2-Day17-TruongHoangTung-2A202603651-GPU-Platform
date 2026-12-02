# Enterprise Internal-Docs RAG Chatbot (100x Scale)

## 1. Ứng dụng và tải
- Ứng dụng: Chatbot RAG hỏi đáp tài liệu nội bộ (SOP, HR, kỹ thuật).
- Đường đi 1 request: Client -> `rag-orchestrator` -> kiểm tra Redis semantic cache (20% hit) -> `embed-rerank-svc` + Qdrant vector DB -> `llm-vllm-svc` (Llama-3.1-8B-Instruct).
- Giả định tải 100x: `peak_rps = 20`, `peak_to_avg = 4` (tb 5 req/s), `slo_p95_ms = 2500`.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
- `rag-orchestrator`: IO-bound (Redis/Qdrant/streaming) -> dẫn chứng S2 (`w3` async `8.01×`, threads `9.02×`). Chỉ cần ít replica async thay vì scale theo CPU.
- `embed-rerank-svc` & `llm-vllm-svc`: GPU-bound (prefill compute-bound, decode memory-bandwidth-bound) -> dẫn chứng S1 (`11.61×` infer speed-up bằng batching + fp16 + `channels_last`, `X_gpu_img_s = 24152.11`, `T_cold_s = 0.181s`). GPU serving chỉ đạt hiệu quả cao khi batch được gom và không bị CPU/sync nghẽn.

## 3. Sizing
- `rag-orchestrator`: `share=1.0`, `λ=20`, `X=10.0`, `ρ=0.7` -> `replicas_peak = 3`, `L = 20 × 0.12 = 2.4`.
- `embed-rerank-svc`: `share=0.8`, `λ=16`, `X=12.0`, `ρ=0.7` -> `replicas_peak = 2`, `L = 16 × 0.08 = 1.28`.
- `llm-vllm-svc`: `share=0.8`, `λ=16`, `X=4.5`, `ρ=0.7` -> `replicas_peak = 6`, `L = 16 × 1.8 = 28.8`.
- Headroom cold start: `λ·T_cold = 16 × 35 = 560` requests đến trong lúc 1 replica mới khởi động -> lý do dùng KEDA pre-warm cron.
- VRAM LLM (Llama-3.1-8B BF16 trên L40S 48 GB): `weights (~16 GB)` + `KV cache` (~0.13 MB/token -> ~1.05 GB cho 8k context/request, chứa > 20 request đồng thời trong ~27 GB còn lại).

## 4. Kiến trúc
```mermaid
flowchart TB
    subgraph Client_Layer ["Tầng 1: Client & Gateway"]
        User([Người dùng / 2,500 nhân viên])
        APIGW[API Gateway / Ingress]
    end

    subgraph Orchestration_Layer ["Tầng 2a: IO-bound Orchestration (CPU)"]
        Orch["rag-orchestrator Deployment<br/>2..3 replicas · scale: concurrency"]
    end

    subgraph Data_Layer ["Caching & Vector Store"]
        Redis[(Redis Stack<br/>Semantic Cache · 20% hit)]
        Qdrant[(Qdrant Vector DB<br/>Blue-Green Aliases)]
    end

    subgraph GPU_Layer ["Tầng 2b & 2c: GPU Serving (Dedicated)"]
        Embed["embed-rerank-svc InferenceService<br/>1..2 × NVIDIA L4 24GB<br/>BAAI/bge-m3 FP16"]
        LLM["llm-vllm-svc InferenceService<br/>2..6 × NVIDIA L40S 48GB<br/>Llama-3.1-8B BF16 · vLLM"]
    end

    subgraph Scale_Layer ["Autoscaling & GPU Quota"]
        Prom[Prometheus<br/>vllm:num_requests_waiting]
        KEDA["KEDA ScaledObject<br/>Queue Depth + 08:50 Cron"]
        Kueue["Kueue ClusterQueue (8 GPUs)<br/>Serving ưu tiên cao hơn Nightly Index"]
    end

    User -->|1. HTTPS Query| APIGW
    APIGW -->|2. Route| Orch
    Orch -->|3. Check Cache| Redis
    Redis -.->|Cache Hit 20%| Orch
    Orch -->|4. Cache Miss 80%: Embed + Rerank| Embed
    Embed -->|5. Top-K Vector Search| Qdrant
    Qdrant -->|6. Top-4 Passages| Orch
    Orch -->|7. Prompt + Context| LLM
    LLM -->|8. Stream Tokens| Orch
    Orch -->|9. Save Cache| Redis
    Orch -->|10. SSE Response| User

    LLM -.->|Scrape queue depth| Prom
    Prom --> KEDA
    KEDA -->|Scale 2..6| LLM
    Kueue -.->|Admit & Preempt| GPU_Layer

    classDef tier1 fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef tier2 fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef tier3 fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef keda fill:#fff3e0,stroke:#f57c00,stroke-width:2px,stroke-dasharray: 5 5;

    class User,APIGW tier1;
    class Orch,Embed,LLM tier2;
    class Redis,Qdrant tier3;
    class Prom,KEDA,Kueue keda;
```

- Scale `rag-orchestrator` theo `concurrency`; scale `embed-rerank-svc` và `llm-vllm-svc` bằng **`queue_depth`** (`vllm:num_requests_waiting`) + cron pre-warm lúc `08:50`. Giải thích từ S2: `policy_cpu` bị kẹt `p95 = 211s` (`cost = 48,799.8`) vì IO/queue không làm tăng CPU worker tương ứng, còn `policy_queue` giữ `p95 = 1s` (`cost = 540.0`).

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- Peak: 6 × NVIDIA L40S 48 GB (`llm-vllm-svc`) + 2 × NVIDIA L4 24 GB (`embed-rerank-svc`), chế độ `dedicated`.
- Chia sẻ quota giữa serving online và job re-index ban đêm qua `Kueue` (`ClusterQueue` 8 GPU + preemption).

## 6. Manifest (đặt trong manifests/)
- 3 file YAML trong `submission/s3/manifests/` (`llm-vllm-deployment.yaml`, `embed-rerank-deployment.yaml`, `keda-and-kueue.yaml`), đều khai báo `nvidia.com/gpu: 1` nguyên và `startupProbe` + `readinessProbe` chỉ pass khi `/health` hoặc `/ready` (model load xong) trả 200.

## 7. Khi nó hỏng
1. **Tràn KV cache & preemption storm do prompt PDF quá dài:**
   - *Phát hiện (Detect):* Prometheus cảnh báo `vllm:gpu_cache_usage_perc > 0.90`, `vllm:num_preemptions_total > 0` và TTFT p95 > 1,200 ms.
   - *Phản ứng (Respond):* Giới hạn prompt tối đa 4,096 token tại `rag-orchestrator`, cắt ngữ cảnh truy xuất về top-4 đoạn đã rerank, và chặn tràn hàng đợi bằng HTTP 429 kèm `Retry-After`.
2. **Vector index Qdrant bị cũ/lệch sau job re-index tài liệu ban đêm:**
   - *Phát hiện (Detect):* Canary retrieval probe kiểm tra bộ câu hỏi chuẩn có tỷ lệ khớp doc-ID `< 0.95` hoặc tổng số vector giảm `> 10%` so với snapshot trước.
   - *Phản ứng (Respond):* Dùng cơ chế blue-green Qdrant collection alias; chặn tráo alias nếu canary fail và rollback ngay về snapshot trước đó nếu có sai lệch.
3. **Burst 09:00 AM (20 req/s) va chạm cold start 35s của `llm-vllm-svc`:**
   - *Phát hiện (Detect):* `vllm:num_requests_waiting > 12` mỗi replica và p95 queue wait vượt ngưỡng SLO `2.0s`.
   - *Phản ứng (Respond):* Pre-warm sẵn `minReplicas = 4` từ `08:50` bằng KEDA cron trigger, định tuyến phần tràn sang FAQ/tóm tắt cache sẵn, và scale theo `queue_depth` thay vì CPU. - metric phát hiện (detect) và cách phản ứng (respond) (đã có trong design.yaml).

## 8. Chi phí và một phương án rẻ hơn
- Hiện tại: `$1.50/GPU-h` blended, `72 GPU-h/ngày` (min) -> `192 GPU-h/ngày` (peak), `~$0.34 / 1,000 requests`.
- Phương án rẻ hơn + đánh đổi: Lượng tử hóa Llama-3.1-8B sang AWQ/FP8 (~4.5–8 GB weights) chạy trên L4 24 GB rẻ hơn (~$0.75/GPU-h), đánh đổi suy giảm nhẹ độ chính xác câu trả lời dài/RAG phức tạp và phụ thuộc chất lượng lượng tử hóa.

