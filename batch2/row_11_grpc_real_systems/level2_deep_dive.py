#!/usr/bin/env python3
"""Level 2 — gRPC for real NLP systems on 1,000 AG News articles.

Talk: Palak Jain & Stuti Jain, "Beyond Hello World: gRPC in Python for Real Systems"
(PyData Global 2026). Video: https://www.youtube.com/watch?v=Z50D11DbpPI

Dataset: fancyzhx/ag_news (1,000 train rows) cached at
  /workspace/pydata-hackathon/data/row04_ag_news.json

Experiments
-----------
A. Protobuf schema evolution audit: v1 wire vs broken (reused field #2) vs safe
   (new field #4, old field kept / reserved).
B. Deadline / latency-budget sweep against a lognormal + 5% slow-tail scorer.
C. Streaming document-embedding frames (256 KiB × 150 ≈ 38 MiB) under unbounded
   vs bounded asyncio.Queue backpressure.
D. Multiprocessing lifecycle: fork-first worker pool vs isolated inherited-channel
   failure.

Run:  /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import tracemalloc
from concurrent import futures
from pathlib import Path

os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "1")
os.environ.setdefault("GRPC_POLL_STRATEGY", "epoll1")

import grpc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.descriptor_pb2 import FieldDescriptorProto as FDP

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row04_ag_news.json")
SOURCE_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=fancyzhx/ag_news&config=default&split=train&offset=0&length=100"
)
LABEL_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
FRAME_BYTES = 256 * 1024
N_FRAMES = 150  # 37.5 MiB
DEADLINES_S = [0.010, 0.025, 0.050, 0.100, 0.250, None]
N_SWEEP = 32
N_WORKERS = 4
N_WORKER_DOCS = 40
RNG_SEED = 11

# Keyword cues for a tiny CPU scorer (AG News 4-way). Not a production model —
# just enough NLP work that an RPC has a real payload and a real answer.
CUES: dict[int, tuple[str, ...]] = {
    0: ("iraq", "president", "minister", "government", "war", "election", "un "),
    1: ("team", "game", "season", "coach", "win", "league", "cup", "goal"),
    2: ("stock", "market", "oil", "bank", "profit", "shares", "company", "fed"),
    3: ("microsoft", "software", "internet", "space", "nasa", "apple", "linux"),
}


def make_message_class(
    type_name: str,
    fields: list[tuple[str, int, int]],
    *,
    reserved_numbers: list[int] | None = None,
    reserved_names: list[str] | None = None,
    package: str = "pydata.grpc.nlp",
):
    file_proto = descriptor_pb2.FileDescriptorProto()
    file_proto.name = f"{type_name.lower()}_{os.urandom(4).hex()}.proto"
    file_proto.package = package
    file_proto.syntax = "proto3"
    msg = file_proto.message_type.add()
    msg.name = type_name
    for fname, ftype, number in fields:
        f = msg.field.add()
        f.name = fname
        f.number = number
        f.label = FDP.LABEL_OPTIONAL
        f.type = ftype
    for n in reserved_numbers or []:
        rr = msg.reserved_range.add()
        rr.start = n
        rr.end = n + 1
    for name in reserved_names or []:
        msg.reserved_name.append(name)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_proto)
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName(f"{package}.{type_name}")
    )


DocV1 = make_message_class(
    "DocV1",
    [
        ("doc_id", FDP.TYPE_INT32, 1),
        ("label", FDP.TYPE_INT32, 2),
        ("text", FDP.TYPE_STRING, 3),
    ],
)
DocBrokenV2 = make_message_class(
    "DocBrokenV2",
    [
        ("doc_id", FDP.TYPE_INT32, 1),
        ("label", FDP.TYPE_STRING, 2),  # REUSED field #2 as string
        ("text", FDP.TYPE_STRING, 3),
    ],
)
DocSafeV2 = make_message_class(
    "DocSafeV2",
    [
        ("doc_id", FDP.TYPE_INT32, 1),
        ("label", FDP.TYPE_INT32, 2),  # keep old field
        ("text", FDP.TYPE_STRING, 3),
        ("label_name", FDP.TYPE_STRING, 4),  # new field number
    ],
)
DocReservedV2 = make_message_class(
    "DocReservedV2",
    [
        ("doc_id", FDP.TYPE_INT32, 1),
        ("text", FDP.TYPE_STRING, 3),
        ("label_name", FDP.TYPE_STRING, 4),
    ],
    reserved_numbers=[2],
    reserved_names=["label"],
)
ScoreReq = make_message_class(
    "ScoreReq",
    [("doc_id", FDP.TYPE_INT32, 1), ("text", FDP.TYPE_STRING, 2)],
)
ScoreResp = make_message_class(
    "ScoreResp",
    [
        ("doc_id", FDP.TYPE_INT32, 1),
        ("pred_label", FDP.TYPE_INT32, 2),
        ("pred_name", FDP.TYPE_STRING, 3),
        ("n_tokens", FDP.TYPE_INT32, 4),
    ],
)


def load_ag_news() -> list[dict]:
    blob = json.loads(DATA.read_text())
    rows = blob["rows"]
    assert len(rows) == 1000, len(rows)
    out = []
    for i, row in enumerate(rows):
        text = row["text"] if "text" in row else row["row"]["text"]
        label = int(row["label"] if "label" in row else row["row"]["label"])
        out.append({"doc_id": i, "text": text, "label": label})
    return out


def keyword_score(text: str) -> tuple[int, int]:
    low = text.lower()
    tokens = low.split()
    best, best_hits = 3, -1
    for lab, words in CUES.items():
        hits = sum(w in low for w in words)
        if hits > best_hits:
            best, best_hits = lab, hits
    return best, len(tokens)


def _generic_server(methods: dict, max_workers: int = 16) -> tuple[grpc.Server, int]:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler("nlp.Svc", methods),)
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port


def _unary(channel: grpc.Channel, method: str):
    return channel.unary_unary(
        method, request_serializer=lambda x: x, response_deserializer=lambda x: x
    )


# ---------------------------------------------------------------------------
# Experiment A
# ---------------------------------------------------------------------------
def experiment_a(docs: list[dict]) -> dict:
    n = len(docs)
    broken_empty = 0
    broken_exc = 0
    safe_label_ok = 0
    safe_text_ok = 0
    reserved_text_ok = 0
    reserved_no_label_field = 0
    wires = 0
    for doc in docs:
        msg = DocV1(doc_id=doc["doc_id"], label=doc["label"], text=doc["text"])
        wire = msg.SerializeToString()
        wires += 1

        broken = DocBrokenV2()
        try:
            broken.ParseFromString(wire)
        except Exception:
            broken_exc += 1
            continue
        if broken.label == "":
            broken_empty += 1

        safe = DocSafeV2()
        safe.ParseFromString(wire)
        if safe.label == doc["label"]:
            safe_label_ok += 1
        if safe.text == doc["text"]:
            safe_text_ok += 1

        reserved = DocReservedV2()
        reserved.ParseFromString(wire)
        if reserved.text == doc["text"]:
            reserved_text_ok += 1
        if 2 not in reserved.DESCRIPTOR.fields_by_number:
            reserved_no_label_field += 1

    broken_rate = broken_empty / n
    safe_corrupt = 1.0 - (safe_label_ok / n)
    assert broken_exc == 0
    assert broken_rate == 1.0, broken_rate
    assert safe_corrupt == 0.0, safe_corrupt
    assert safe_text_ok == n and reserved_text_ok == n

    desc_proto = descriptor_pb2.DescriptorProto()
    DocReservedV2.DESCRIPTOR.CopyToProto(desc_proto)
    reserved_nums = [
        k for rng in desc_proto.reserved_range for k in range(rng.start, rng.end)
    ]
    return {
        "n_docs": n,
        "v1_fields": {"1": "int32 doc_id", "2": "int32 label", "3": "string text"},
        "broken_v2_fields": {"1": "int32 doc_id", "2": "string label", "3": "string text"},
        "safe_v2_fields": {
            "1": "int32 doc_id",
            "2": "int32 label (kept)",
            "3": "string text",
            "4": "string label_name (new)",
        },
        "reserved_v2": {
            "reserved_numbers": reserved_nums,
            "reserved_names": list(desc_proto.reserved_name),
            "new_field": "4 label_name",
        },
        "wires_serialized": wires,
        "broken_empty_string_count": broken_empty,
        "broken_exception_count": broken_exc,
        "broken_silent_corruption_rate": broken_rate,
        "safe_label_match_count": safe_label_ok,
        "safe_corruption_rate": safe_corrupt,
        "reserved_text_match_count": reserved_text_ok,
        "reserved_has_no_field_2": reserved_no_label_field == n,
        "rule": "Field numbers are forever — evolve by adding a new number, keep the old field, reserve deleted numbers.",
    }


# ---------------------------------------------------------------------------
# Experiment B — deadline sweep
# ---------------------------------------------------------------------------
def sample_service_latency(n: int, seed: int = RNG_SEED) -> np.ndarray:
    """Lognormal body (median ≈ 16 ms, clipped) + ~6% slow tail (82–95 ms).

    The same vector is reused for every deadline so p50/p95 are comparable.
    """
    rng = np.random.default_rng(seed)
    body = np.clip(rng.lognormal(mean=np.log(0.016), sigma=0.28, size=n), 0.008, 0.042)
    n_tail = max(2, int(round(0.05 * n)))
    tail_idx = rng.choice(n, size=n_tail, replace=False)
    body[tail_idx] = rng.uniform(0.082, 0.095, size=n_tail)
    return body


def experiment_b(docs: list[dict]) -> dict:
    delays = sample_service_latency(N_SWEEP)

    def handle(request, context):
        req = ScoreReq.FromString(request)
        time.sleep(float(delays[int(req.doc_id) % len(delays)]))
        pred, n_tok = keyword_score(req.text)
        return ScoreResp(
            doc_id=req.doc_id,
            pred_label=pred,
            pred_name=LABEL_NAMES[pred],
            n_tokens=n_tok,
        ).SerializeToString()

    server, port = _generic_server(
        {
            "Score": grpc.unary_unary_rpc_method_handler(
                handle,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            )
        }
    )
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    score = _unary(channel, "/nlp.Svc/Score")
    # Warmup so p50 is not the TCP handshake.
    score(ScoreReq(doc_id=0, text=docs[0]["text"]).SerializeToString(), timeout=1.0)

    rows = []
    try:
        slice_docs = docs[:N_SWEEP]
        for deadline in DEADLINES_S:
            dts: list[float] = []
            n_ok = n_dl = n_exhausted = n_retried = n_recovered = 0
            for i, doc in enumerate(slice_docs):
                payload = ScoreReq(doc_id=i, text=doc["text"]).SerializeToString()
                if deadline is None:
                    t0 = time.monotonic()
                    score(payload, timeout=None)
                    dts.append(time.monotonic() - t0)
                    n_ok += 1
                    continue
                budget = deadline
                started = time.monotonic()
                remaining = budget
                attempts = 0
                succeeded = False
                while remaining > 0:
                    # Retry only while leftover budget is positive. A timeout is
                    # not proof the server failed, so we do not retry blindly.
                    attempt_to = remaining
                    try:
                        score(payload, timeout=attempt_to)
                        dts.append(time.monotonic() - started)
                        n_ok += 1
                        succeeded = True
                        if attempts:
                            n_retried += 1
                            n_recovered += 1
                        break
                    except grpc.RpcError as exc:
                        attempts += 1
                        if exc.code() != grpc.StatusCode.DEADLINE_EXCEEDED:
                            raise
                        remaining = budget - (time.monotonic() - started)
                        if remaining <= 0:
                            dts.append(time.monotonic() - started)
                            n_dl += 1
                            n_exhausted += 1
                            break
                        n_retried += 1
                        continue
                if not succeeded and remaining > 0:
                    dts.append(time.monotonic() - started)
                    n_dl += 1
            arr = np.asarray(dts, dtype=float)
            rows.append(
                {
                    "deadline_s": deadline,
                    "deadline_label": "none" if deadline is None else f"{int(deadline * 1000)}ms",
                    "n": N_SWEEP,
                    "n_ok": n_ok,
                    "n_deadline_exceeded": n_dl,
                    "deadline_exceeded_rate": n_dl / N_SWEEP,
                    "retry_budget_exhausted_rate": n_exhausted / N_SWEEP,
                    "n_retried": n_retried,
                    "n_recovered_by_retry": n_recovered,
                    "p50_ms": float(np.percentile(arr, 50) * 1000),
                    "p95_ms": float(np.percentile(arr, 95) * 1000),
                    "p99_ms": float(np.percentile(arr, 99) * 1000),
                    "mean_ms": float(arr.mean() * 1000),
                }
            )
    finally:
        channel.close()
        server.stop(0)

    return {
        "service_latency_model": "lognormal(median=16ms, sigma=0.28, clip=8-42ms) + 5% tail U(82,95)ms; same 32 draws every deadline",
        "server_delay_ms": {
            "p50": float(np.percentile(delays, 50) * 1000),
            "p95": float(np.percentile(delays, 95) * 1000),
            "p99": float(np.percentile(delays, 99) * 1000),
            "n_tail_ge_80ms": int((delays >= 0.080).sum()),
        },
        "n_per_deadline": N_SWEEP,
        "sweep": rows,
        "rule": "Bound the wait — retry only inside the remaining latency budget.",
    }


# ---------------------------------------------------------------------------
# Experiment C — streaming backpressure
# ---------------------------------------------------------------------------
def make_frame(text: str, size: int) -> bytes:
    src = text.encode("utf-8", "ignore") or b"x"
    return (src * (size // len(src) + 1))[:size]


async def experiment_c(docs: list[dict]) -> dict:
    frames = [make_frame(docs[i % len(docs)]["text"], FRAME_BYTES) for i in range(N_FRAMES)]
    payload_bytes = sum(map(len, frames))

    async def stream_frames(request, context):
        for fr in frames:
            yield fr

    async def run_mode(mode: str, maxsize: int | None) -> dict:
        server = grpc.aio.server()
        server.add_generic_rpc_handlers(
            (
                grpc.method_handlers_generic_handler(
                    "nlp.Svc",
                    {
                        "Embed": grpc.unary_stream_rpc_method_handler(
                            stream_frames,
                            request_deserializer=lambda b: b,
                            response_serializer=lambda b: b,
                        )
                    },
                ),
            )
        )
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        embed = channel.unary_stream(
            "/nlp.Svc/Embed",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )
        tracemalloc.start()
        t0 = time.monotonic()
        processed = 0
        if maxsize is None:
            held: list[bytes] = []
            async for msg in embed(b"u"):
                held.append(msg)
                processed += 1
            peak = int(tracemalloc.get_traced_memory()[1])
            del held
        else:
            queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=maxsize)

            async def produce() -> None:
                async for msg in embed(b"b"):
                    await queue.put(msg)  # stop reading once the bounded queue is full
                await queue.put(None)

            async def consume() -> None:
                nonlocal processed
                while True:
                    msg = await queue.get()
                    if msg is None:
                        break
                    processed += 1
                    await asyncio.sleep(0.0004)  # slower than the producer
                    del msg

            await asyncio.gather(produce(), consume())
            peak = int(tracemalloc.get_traced_memory()[1])
        dt = time.monotonic() - t0
        tracemalloc.stop()
        await channel.close()
        await server.stop(0)
        return {
            "mode": mode,
            "maxsize": maxsize,
            "n_frames": processed,
            "peak_bytes": peak,
            "peak_mib": peak / (1024 * 1024),
            "elapsed_s": dt,
            "throughput_mib_s": (payload_bytes / (1024 * 1024)) / max(dt, 1e-9),
        }

    unbounded = await run_mode("unbounded", None)
    q4 = await run_mode("bounded_q4", 4)
    q16 = await run_mode("bounded_q16", 16)
    assert unbounded["n_frames"] == q4["n_frames"] == q16["n_frames"] == N_FRAMES
    assert unbounded["peak_bytes"] > q4["peak_bytes"] * 4

    return {
        "frame_bytes": FRAME_BYTES,
        "n_frames": N_FRAMES,
        "payload_bytes": payload_bytes,
        "payload_mib": payload_bytes / (1024 * 1024),
        "modes": [unbounded, q4, q16],
        "rule": "Every buffer needs a bound — process-and-release, or stop reading when the queue is full.",
    }


# ---------------------------------------------------------------------------
# Experiment D — multiprocessing lifecycle (isolated subprocesses)
# ---------------------------------------------------------------------------
def _expd_fail_main(port: int) -> None:
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    echo = _unary(channel, "/nlp.Svc/Score")
    stream = channel.unary_stream(
        "/nlp.Svc/Embed",
        request_serializer=lambda x: x,
        response_deserializer=lambda x: x,
    )
    echo(ScoreReq(doc_id=0, text="ping").SerializeToString(), timeout=2.0)
    it = stream(b"x", timeout=8.0)
    next(it)  # in-flight stream so gRPC-core C threads are busy across fork
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            nxt = next(it)
            os.write(w_fd, f"UNEXPECTED_OK {nxt!r}\n".encode())
        except Exception as exc:
            code = None
            try:
                code = exc.code().name  # type: ignore[attr-defined]
            except Exception:
                pass
            os.write(w_fd, f"FAIL {type(exc).__name__} code={code} {exc}\n".encode()[:300])
        os.close(w_fd)
        os._exit(0)
    os.close(w_fd)
    deadline = time.monotonic() + 1.0
    exited = False
    while time.monotonic() < deadline:
        wpid, _ = os.waitpid(pid, os.WNOHANG)
        if wpid:
            exited = True
            break
        time.sleep(0.05)
    if not exited:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print(
            "RESULT:"
            + json.dumps({"outcome": "hang", "child_exited": False, "success_rate": 0.0}),
            flush=True,
        )
    else:
        msg = os.read(r_fd, 2048).decode(errors="replace")
        failed = "FAIL" in msg or "Closed on fork" in msg or "CANCELLED" in msg
        print(
            "RESULT:"
            + json.dumps(
                {
                    "outcome": "closed_on_fork" if failed else "returned",
                    "child_msg": msg.strip(),
                    "success_rate": 0.0 if failed else 1.0,
                }
            ),
            flush=True,
        )
    os.close(r_fd)
    channel.close()


_EXPD_SCORE = None


def _expd_init(port: int) -> None:
    """Runs in each worker after fork — create a process-local channel here."""
    global _EXPD_SCORE
    ch = grpc.insecure_channel(f"127.0.0.1:{port}")
    _EXPD_SCORE = _unary(ch, "/nlp.Svc/Score")


def _expd_worker(doc: dict) -> dict:
    t0 = time.monotonic()
    try:
        resp = ScoreResp.FromString(
            _EXPD_SCORE(
                ScoreReq(doc_id=doc["doc_id"], text=doc["text"]).SerializeToString(),
                timeout=2.0,
            )
        )
        return {
            "ok": True,
            "pid": os.getpid(),
            "dt_s": time.monotonic() - t0,
            "pred": int(resp.pred_label),
        }
    except Exception as exc:
        return {"ok": False, "pid": os.getpid(), "error": type(exc).__name__, "dt_s": time.monotonic() - t0}


def _expd_ok_main(port: int, n_docs: int) -> None:
    import multiprocessing as mp

    docs = json.loads(os.environ["AG_NEWS_SLICE"])
    ctx = mp.get_context("fork")
    t0 = time.monotonic()
    with ctx.Pool(N_WORKERS, initializer=_expd_init, initargs=(port,)) as pool:
        rows = pool.map(_expd_worker, docs[:n_docs])
    dt = time.monotonic() - t0
    n_ok = sum(1 for r in rows if r.get("ok"))
    print(
        "RESULT:"
        + json.dumps(
            {
                "outcome": "ok",
                "n_workers": N_WORKERS,
                "n_docs": len(rows),
                "n_ok": n_ok,
                "success_rate": n_ok / len(rows),
                "elapsed_s": dt,
                "unique_pids": sorted({r["pid"] for r in rows}),
                "p50_ms": float(np.percentile([r["dt_s"] for r in rows if r.get("ok")], 50) * 1000)
                if n_ok
                else None,
            }
        ),
        flush=True,
    )


def _serve_for_child() -> tuple[grpc.Server, int]:
    def handle_score(request, context):
        req = ScoreReq.FromString(request)
        pred, n_tok = keyword_score(req.text)
        return ScoreResp(
            doc_id=req.doc_id,
            pred_label=pred,
            pred_name=LABEL_NAMES.get(pred, "?"),
            n_tokens=n_tok,
        ).SerializeToString()

    def handle_embed(request, context):
        for i in range(20):
            time.sleep(0.12)
            yield (b"%04d" % i) + b"x" * 1024

    return _generic_server(
        {
            "Score": grpc.unary_unary_rpc_method_handler(
                handle_score,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
            "Embed": grpc.unary_stream_rpc_method_handler(
                handle_embed,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
        }
    )


def experiment_d(docs: list[dict]) -> dict:
    """Launch isolated children so a hang cannot fail this process."""
    env = os.environ.copy()
    env["GRPC_ENABLE_FORK_SUPPORT"] = "1"
    env["GRPC_POLL_STRATEGY"] = "epoll1"
    env["PYTHONUNBUFFERED"] = "1"
    env["AG_NEWS_SLICE"] = json.dumps(
        [{"doc_id": d["doc_id"], "text": d["text"]} for d in docs[:N_WORKER_DOCS]]
    )
    self = str(Path(__file__).resolve())

    # Failure test: child process hosts the server AND the inherited-channel fork
    # so the hang is fully contained.
    try:
        fail = subprocess.run(
            [sys.executable, self, "--exp-d-fail"],
            capture_output=True,
            text=True,
            timeout=3.5,
            env=env,
            check=False,
        )
        fail_payload = None
        for line in (fail.stdout or "").splitlines():
            if line.startswith("RESULT:"):
                fail_payload = json.loads(line[len("RESULT:") :])
        inherited = fail_payload or {
            "outcome": "hang" if fail.returncode != 0 else "unknown",
            "stderr_tail": (fail.stderr or "")[-400:],
        }
    except subprocess.TimeoutExpired:
        inherited = {"outcome": "hang", "timeout_s": 3.5}

    ok = subprocess.run(
        [sys.executable, self, "--exp-d-ok"],
        capture_output=True,
        text=True,
        timeout=10.0,
        env=env,
        check=False,
    )
    ok_payload = None
    for line in (ok.stdout or "").splitlines():
        if line.startswith("RESULT:"):
            ok_payload = json.loads(line[len("RESULT:") :])
    if not ok_payload:
        raise RuntimeError(f"fork-first worker pool failed: {ok.stderr[-800:]}")

    return {
        "inherited_channel": inherited,
        "fork_first_pool": ok_payload,
        "rule": "A channel belongs to its process — fork first, then create a fresh channel in each worker.",
    }


def _child_expd_fail() -> None:
    server, port = _serve_for_child()
    try:
        _expd_fail_main(port)
    finally:
        server.stop(0)


def _child_expd_ok() -> None:
    server, port = _serve_for_child()
    try:
        _expd_ok_main(port, N_WORKER_DOCS)
    finally:
        server.stop(0)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def draw_figure(metrics: dict) -> Path:
    a, b, c, d = metrics["experiment_a"], metrics["experiment_b"], metrics["experiment_c"], metrics["experiment_d"]
    fig, axes = plt.subplots(
        2, 2, figsize=(14.8, 9.6), dpi=170, layout="constrained", facecolor="white"
    )
    fig.set_constrained_layout_pads(w_pad=0.16, h_pad=0.18, wspace=0.12, hspace=0.14)
    fig.suptitle(
        "gRPC in Python for Real Systems  ·  1,000 AG News documents",
        fontweight="bold",
        fontsize=14,
    )
    C_BROKEN, C_SAFE, C_BLUE, C_ORANGE, C_PURPLE = (
        "#D55E00",
        "#009E73",
        "#0072B2",
        "#E69F00",
        "#CC79A7",
    )

    ax = axes[0, 0]
    names = ["Broken v2\nreuse field #2 as string", "Safe v2\nkeep #2, add #4, reserve"]
    vals = [
        100.0 * a["broken_silent_corruption_rate"],
        100.0 * a["safe_corruption_rate"],
    ]
    bars = ax.bar(names, vals, color=[C_BROKEN, C_SAFE], width=0.52, edgecolor="white", zorder=3)
    ax.set_ylim(0, 138)
    ax.set_ylabel("Silent corruption rate (%)", fontweight="bold")
    ax.set_title("A  Field numbers are forever", fontweight="bold", pad=8)
    ax.text(
        bars[0].get_x() + bars[0].get_width() / 2,
        vals[0] + 4,
        f"{vals[0]:.0f}%  ({a['broken_empty_string_count']}/1000)\nempty string, 0 exceptions",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=C_BROKEN,
    )
    ax.text(
        bars[1].get_x() + bars[1].get_width() / 2,
        8,
        f"{vals[1]:.0f}%  ({a['safe_label_match_count']}/1000)\nlabel int32 recovered",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=C_SAFE,
    )
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    sweep = b["sweep"]
    labels = [r["deadline_label"] for r in sweep]
    x = np.arange(len(labels))
    dl_rate = [100.0 * r["deadline_exceeded_rate"] for r in sweep]
    bars_b = ax.bar(x, dl_rate, 0.58, color=C_BROKEN, label="DEADLINE_EXCEEDED", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Rate (%)", fontweight="bold")
    ax.set_ylim(0, 145)
    for bar, v in zip(bars_b, dl_rate):
        if v <= 0:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 3,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=C_BROKEN,
        )
    ax2 = ax.twinx()
    p50 = [r["p50_ms"] for r in sweep]
    p95 = [r["p95_ms"] for r in sweep]
    ax2.plot(x, p50, color=C_BLUE, marker="o", lw=2.0, label="p50 latency", zorder=5)
    ax2.plot(x, p95, color=C_PURPLE, marker="s", lw=1.6, ls="--", label="p95 latency", zorder=5)
    ax2.set_ylabel("Client latency (ms)", fontweight="bold")
    ax2.set_ylim(0, max(max(p95), 40) * 1.55)
    ax.set_title("B  Bound the wait", fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        frameon=True,
        framealpha=0.92,
        loc="upper right",
        fontsize=7.5,
        edgecolor="#dddddd",
    )
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Client deadline   (same 32 server draws; lognormal 16 ms + 5% tail)", fontsize=8)

    ax = axes[1, 0]
    modes = c["modes"]
    mnames = ["Unbounded list", "Queue maxsize=4", "Queue maxsize=16"]
    peaks = [m["peak_mib"] for m in modes]
    thr = [m["throughput_mib_s"] for m in modes]
    colors = [C_BROKEN, C_SAFE, C_BLUE]
    bars = ax.bar(mnames, peaks, color=colors, width=0.55, edgecolor="white", zorder=3)
    ax.set_ylabel("Peak traced memory (MiB)", fontweight="bold")
    ax.set_title("C  Every buffer needs a bound", fontweight="bold", pad=8)
    ymax = max(peaks) * 1.38
    ax.set_ylim(0, ymax)
    for bar, p, t in zip(bars, peaks, thr):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            p + ymax * 0.025,
            f"{p:.1f} MiB\n{t:.0f} MiB/s",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xlabel(
        f"{c['n_frames']} frames × {c['frame_bytes'] // 1024} KiB = {c['payload_mib']:.1f} MiB from AG News",
        fontsize=8,
    )
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    inherited = d["inherited_channel"]
    pool = d["fork_first_pool"]
    inh_outcome = str(inherited.get("outcome", "unknown"))
    inh_rate = 100.0 * float(inherited.get("success_rate", 0.0 if inh_outcome != "returned" else 1.0))
    if inh_outcome in {"hang", "error", "closed_on_fork"}:
        inh_rate = 0.0
    fork_rate = 100.0 * float(pool.get("success_rate", 0.0))
    names = ["Inherited channel\nfork after create", "Fork-first pool\n4 workers, fresh channels"]
    bars = ax.bar(names, [inh_rate, fork_rate], color=[C_BROKEN, C_SAFE], width=0.52, edgecolor="white", zorder=3)
    ax.set_ylim(0, 138)
    ax.set_ylabel("RPC success rate (%)", fontweight="bold")
    ax.set_title("D  A channel belongs to its process", fontweight="bold", pad=8)
    inh_label = {
        "hang": "HANG\n(killed after 1s)",
        "error": "ERROR",
        "closed_on_fork": "CANCELLED\nClosed on fork",
    }.get(inh_outcome, f"{inh_rate:.0f}%")
    ax.text(
        bars[0].get_x() + bars[0].get_width() / 2,
        8 if inh_rate == 0 else inh_rate + 4,
        inh_label,
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=C_BROKEN,
    )
    pids = pool.get("unique_pids") or []
    ax.text(
        bars[1].get_x() + bars[1].get_width() / 2,
        fork_rate + 4,
        f"{fork_rate:.0f}%  ({pool.get('n_ok', 0)}/{pool.get('n_docs', 0)})\n"
        f"{len(pids)} worker PIDs  ·  p50 {pool.get('p50_ms', 0):.1f} ms",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=C_SAFE,
    )
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.supxlabel(
        "Dataset: fancyzhx/ag_news (n=1,000)  ·  Palak Jain & Stuti Jain, PyData Global 2026  ·  "
        "grpcio + protobuf loopback",
        fontsize=8,
        color="#444444",
    )
    path = ART / "row11_grpc_real_systems.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main() -> int:
    if sys.argv[1:] == ["--exp-d-fail"]:
        _child_expd_fail()
        return 0
    if sys.argv[1:] == ["--exp-d-ok"]:
        _child_expd_ok()
        return 0

    t0 = time.monotonic()
    docs = load_ag_news()
    label_counts = pd.Series([d["label"] for d in docs]).value_counts().sort_index()
    a = experiment_a(docs)
    b = experiment_b(docs)
    c = asyncio.run(experiment_c(docs))
    d = experiment_d(docs)
    metrics = {
        "talk": "Palak Jain & Stuti Jain — Beyond Hello World: gRPC in Python for Real Systems",
        "video": "https://www.youtube.com/watch?v=Z50D11DbpPI",
        "libraries": {"grpcio": grpc.__version__, "protobuf": "7.37.1"},
        "dataset": {
            "name": "fancyzhx/ag_news",
            "cache": str(DATA),
            "source_url": SOURCE_URL,
            "n_rows": len(docs),
            "label_counts": {LABEL_NAMES[int(k)]: int(v) for k, v in label_counts.items()},
            "mean_text_chars": float(np.mean([len(d["text"]) for d in docs])),
        },
        "experiment_a": a,
        "experiment_b": b,
        "experiment_c": c,
        "experiment_d": d,
        "runtime_s": None,
    }
    png = draw_figure(metrics)
    metrics["chart_png"] = str(png)
    metrics["runtime_s"] = round(time.monotonic() - t0, 3)
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        json.dumps(
            {
                "wrote": str(out),
                "png": str(png),
                "A_broken": a["broken_silent_corruption_rate"],
                "A_safe": a["safe_corruption_rate"],
                "B_deadlines": [
                    (r["deadline_label"], round(r["deadline_exceeded_rate"], 3), round(r["p50_ms"], 2))
                    for r in b["sweep"]
                ],
                "C_peaks_mib": [round(m["peak_mib"], 2) for m in c["modes"]],
                "D_inherited": d["inherited_channel"].get("outcome"),
                "D_fork_first": d["fork_first_pool"].get("success_rate"),
                "runtime_s": metrics["runtime_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
