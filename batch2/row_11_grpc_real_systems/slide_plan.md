# Slide Plan — Row 11: Beyond Hello World — gRPC in Python for Real Systems

- **Source Talk**: Palak Jain & Stuti Jain — *Beyond Hello World: gRPC in Python for Real Systems* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=Z50D11DbpPI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/artifacts/row11_grpc_real_systems.png`
- **GPU Needed**: No (CPU + grpcio 1.86.1 / protobuf 7.37.1 loopback, exit code 0)
- **Combined runtime**: ~9.6 s (level1 2.32 s + level2 7.25 s)

---

## Slide 1 — Four Decisions gRPC Will Not Make For You

**Headline**: *gRPC handles encoding, HTTP/2, and status codes. Schema compatibility, deadlines, memory bounds, and process lifecycle still belong to us.*

**Core Idea (Level 1 Toy Takeaways)**:

1. **Field numbers are forever.** Serialize `visitor_count=42000` as protobuf **int32 field #1** (`wire=0890c802`). Parse with a schema that **reused field #1 as string** → silent empty string `''`, **zero exceptions**, count vanishes. Safe evolution: keep field #1, add **field #2**, and `reserved 1, "visitor_count"` when deleting.
2. **Bound the wait.** gRPC has **no deadline by default**. A server that sleeps **2.5 s** against a client `timeout=0.25 s` raises `StatusCode.DEADLINE_EXCEEDED` in **0.25 s** (fail-fast). A timeout is not proof the server failed — a budget-aware retry helper **refused further attempts once remaining budget ≤ 0** (4 attempts × 0.12 s inside a 0.45 s budget).
3. **Every buffer needs a bound.** HTTP/2 flow control does not bound application queues. Streaming **16 × 96 KiB** distinct tokens: unbounded `list.append` peak **1.65 MiB** (linear curve); `asyncio.Queue(maxsize=4)` process-and-release peak **0.49 MiB** (flat).
4. **A channel belongs to its process.** After `os.fork()`, the child inherits the Python channel object but not gRPC-core C threads. An in-flight stream is **`CANCELLED: Stream removed (Closed on fork)`**. Fork-first workers that create a **fresh channel after fork** all succeed. Isolated in a subprocess so the parent always exits 0.

**Short Code Snippet (silent schema break vs reserved evolution)**:

```python
wire = VisitorV1(visitor_count=42000).SerializeToString()  # int32 field 1
broken = VisitorBroken(); broken.ParseFromString(wire)     # field 1 now string
assert broken.visitor_count == "" and broken.visitor_count.__class__ is str
# no exception — the integer was skipped (varint vs length-delimited)

safe = VisitorSafe(); safe.ParseFromString(wire)           # keep field 1, add field 2
assert safe.visitor_count == 42000
```

**Bottom Takeaway**: *Keep the magic, control the chaos — field numbers, deadlines, bounded queues, and per-process channels are policy, not library defaults.*

---

## Slide 2 — Four Experiments on 1,000 Real AG News Documents

**Headline**: *A local gRPC NLP scorer on `fancyzhx/ag_news` makes every pitfall measurable: 100% silent label loss, 84% timeouts at 10 ms, 38 MiB unbounded streams, and `Closed on fork`.*

**Real Open-Source Dataset**:
- **Source**: `fancyzhx/ag_news` (`default`, `train`, **n = 1,000**) via HuggingFace Datasets Server (`https://datasets-server.huggingface.co/rows?dataset=fancyzhx/ag_news&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row04_ag_news.json`.
- **Labels**: World 212, Sports 142, Business 174, Sci/Tech 472; mean text 250 chars.

**Verified Deep-Dive Metrics**:
- **A. Schema evolution audit**: v1 wire = `int32 doc_id` + `int32 label` + `string text`. Broken v2 reuses **field #2 as string** → **1000/1000** silent empty labels (**100% corruption, 0 exceptions**). Safe v2 keeps field #2, adds **field #4 `label_name`**, reserves deleted #2 → **0% corruption** (1000/1000 int32 labels recovered).
- **B. Deadline sweep** (same 32 lognormal 16 ms + 5% 82–95 ms tail draws): **10 ms → 84.4%** `DEADLINE_EXCEEDED` (p50 **12.2 ms**, budget exhausted); **25/50 ms → 6.2%** (the two tail draws); **100 ms / 250 ms / none → 0%**. Uncensored p50 **~16 ms**, p95 **~52 ms**, p99 **~87 ms**. Retry-budget exhaustion tracks the deadline rate when each attempt consumes the remaining budget.
- **C. Streaming embeddings**: **150 × 256 KiB = 37.5 MiB** frames derived from real article text. Unbounded list peak **37.8 MiB**; bounded `Queue(maxsize=4)` **1.8 MiB**; `maxsize=16` **4.8 MiB**. Backpressure trades ~850 MiB/s for ~230 MiB/s and a flat RSS.
- **D. Multiprocessing lifecycle**: inherited in-flight stream → **`CANCELLED / Closed on fork` (0% success)**; fork-first pool of **4 workers**, fresh post-fork channels, **40/40 AG News RPCs (100%)**, 4 unique PIDs, p50 **1.0 ms**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/artifacts/row11_grpc_real_systems.png` (4-panel figure: A. 100% vs 0% silent corruption, B. deadline rate + p50/p95, C. peak memory unbounded vs bounded queues, D. inherited `Closed on fork` vs fork-first 40/40).

**Bottom Takeaway**: *Prediction reliability in a Python NLP service comes from schema discipline, explicit deadlines, bounded queues, and process-local channels — not from gRPC defaults.*
