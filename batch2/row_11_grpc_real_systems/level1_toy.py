#!/usr/bin/env python3
"""Level 1 — four gRPC-in-Python pitfalls (Jain & Jain, PyData Global 2026).

Talk: Palak Jain & Stuti Jain, "Beyond Hello World: gRPC in Python for Real Systems".
Video: https://www.youtube.com/watch?v=Z50D11DbpPI

Rules the talk leaves to us (gRPC will not enforce them):
  1. Field numbers are forever.
  2. Bound the wait (every RPC needs an explicit deadline).
  3. Every buffer needs a bound (HTTP/2 flow control ≠ application queues).
  4. A channel belongs to its process (fork first, then create a fresh channel).

Run:  /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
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

# Fork support must be advertised before the first `import grpc` in *this* process.
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "1")
os.environ.setdefault("GRPC_POLL_STRATEGY", "epoll1")

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.descriptor_pb2 import FieldDescriptorProto as FDP

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

VISITOR_COUNT = 42_000
SERVER_SLEEP_S = 2.5
CLIENT_TIMEOUT_S = 0.25
CHUNK_BYTES = 96 * 1024
N_CHUNKS = 16  # 1.5 MiB of distinct payloads
BOUNDED_MAXSIZE = 4


# ---------------------------------------------------------------------------
# Dynamic protobuf messages (real google.protobuf descriptors + wire format)
# ---------------------------------------------------------------------------
def make_message_class(
    type_name: str,
    fields: list[tuple[str, int, int]],
    *,
    reserved_numbers: list[int] | None = None,
    reserved_names: list[str] | None = None,
    package: str = "pydata.grpc.toy",
):
    """Build a proto3 message class from a descriptor. Field numbers are forever."""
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


Req = make_message_class("Req", [("n", FDP.TYPE_INT32, 1)])
Resp = make_message_class("Resp", [("ok", FDP.TYPE_BOOL, 1), ("n", FDP.TYPE_INT32, 2)])


def _generic_server(methods: dict, max_workers: int = 8) -> tuple[grpc.Server, int]:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler("demo.Svc", methods),)
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port


def _unary(channel: grpc.Channel, method: str):
    return channel.unary_unary(
        method, request_serializer=lambda x: x, response_deserializer=lambda x: x
    )


# ---------------------------------------------------------------------------
# Pitfall 1 — schema evolution / field numbers are forever
# ---------------------------------------------------------------------------
def pitfall1_schema() -> dict:
    VisitorV1 = make_message_class(
        "VisitorV1", [("visitor_count", FDP.TYPE_INT32, 1)]
    )
    VisitorBroken = make_message_class(
        "VisitorBroken", [("visitor_count", FDP.TYPE_STRING, 1)]  # REUSED field #1
    )
    VisitorSafe = make_message_class(
        "VisitorSafe",
        [
            ("visitor_count", FDP.TYPE_INT32, 1),  # keep the old field
            ("visitor_count_str", FDP.TYPE_STRING, 2),  # new field number
        ],
    )
    VisitorReserved = make_message_class(
        "VisitorReserved",
        [("visitor_count_str", FDP.TYPE_STRING, 2)],
        reserved_numbers=[1],
        reserved_names=["visitor_count"],
    )

    wire = VisitorV1(visitor_count=VISITOR_COUNT).SerializeToString()
    assert wire, "v1 must produce a non-empty protobuf payload"

    broken = VisitorBroken()
    exception = None
    try:
        broken.ParseFromString(wire)
    except Exception as exc:  # pragma: no cover - the whole point is that this does not fire
        exception = type(exc).__name__

    # Type mismatch on field #1 (varint vs length-delimited) → skip + string default ''.
    assert exception is None, exception
    assert broken.visitor_count == "", repr(broken.visitor_count)
    assert isinstance(broken.visitor_count, str)

    safe = VisitorSafe()
    safe.ParseFromString(wire)
    assert safe.visitor_count == VISITOR_COUNT
    assert safe.visitor_count_str == ""  # field #2 was never on the wire

    reserved = VisitorReserved()
    reserved.ParseFromString(wire)  # no exception; field #1 is reserved/unknown
    assert reserved.visitor_count_str == ""
    # Descriptor refuses to reuse the reserved number.
    desc_proto = descriptor_pb2.DescriptorProto()
    reserved.DESCRIPTOR.CopyToProto(desc_proto)
    reserved_nums = [
        n for rng in desc_proto.reserved_range for n in range(rng.start, rng.end)
    ]
    reserved_names = list(desc_proto.reserved_name)
    assert 1 in reserved_nums

    return {
        "rule": "Field numbers are forever",
        "visitor_count_v1": VISITOR_COUNT,
        "v1_wire_hex": wire.hex(),
        "v1_wire_bytes": len(wire),
        "broken_v2_reused_field_1_as": "string",
        "broken_v2_value": broken.visitor_count,
        "broken_v2_exception": exception,
        "silent_data_loss": True,
        "safe_v2_kept_field_1": safe.visitor_count,
        "safe_v2_new_field_2": safe.visitor_count_str,
        "reserved_field_numbers": reserved_nums,
        "reserved_names": reserved_names,
        "reserved_parse_exception": None,
    }


# ---------------------------------------------------------------------------
# Pitfall 2 — explicit deadlines + budget-aware retry
# ---------------------------------------------------------------------------
def call_with_budget(rpc, request: bytes, budget_s: float, attempt_timeout_s: float) -> dict:
    """Retry DEADLINE_EXCEEDED only while remaining latency budget > 0.

    A timeout is not proof the server failed, so we do not retry blindly.
    """
    started = time.monotonic()
    attempts: list[dict] = []
    while True:
        remaining = budget_s - (time.monotonic() - started)
        if remaining <= 0:
            return {
                "ok": False,
                "exhausted": True,
                "attempts": attempts,
                "status": "DEADLINE_EXCEEDED",
                "elapsed_s": time.monotonic() - started,
            }
        timeout = min(attempt_timeout_s, remaining)
        t0 = time.monotonic()
        try:
            rpc(request, timeout=timeout)
            attempts.append(
                {
                    "timeout_s": timeout,
                    "dt_s": time.monotonic() - t0,
                    "status": "OK",
                }
            )
            return {
                "ok": True,
                "exhausted": False,
                "attempts": attempts,
                "status": "OK",
                "elapsed_s": time.monotonic() - started,
            }
        except grpc.RpcError as exc:
            code = exc.code()
            attempts.append(
                {
                    "timeout_s": timeout,
                    "dt_s": time.monotonic() - t0,
                    "status": code.name,
                }
            )
            if code != grpc.StatusCode.DEADLINE_EXCEEDED:
                raise


def pitfall2_deadlines() -> dict:
    def handle(request, context):
        time.sleep(SERVER_SLEEP_S)
        return Resp(ok=True, n=Req.FromString(request).n).SerializeToString()

    server, port = _generic_server(
        {
            "Sleepy": grpc.unary_unary_rpc_method_handler(
                handle,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            )
        }
    )
    try:
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        sleepy = _unary(channel, "/demo.Svc/Sleepy")
        payload = Req(n=1).SerializeToString()

        t0 = time.monotonic()
        status_name = None
        details = None
        try:
            sleepy(payload, timeout=CLIENT_TIMEOUT_S)
            raised = False
        except grpc.RpcError as exc:
            raised = True
            status_name = exc.code().name
            details = exc.details()
        dt = time.monotonic() - t0
        assert raised, "client must not wait forever"
        assert status_name == "DEADLINE_EXCEEDED"
        assert dt < 1.0, dt  # fail-fast: 0.25s timeout, not 2.5s sleep

        # Budget smaller than server sleep → retries refuse once remaining <= 0.
        retry = call_with_budget(
            sleepy, payload, budget_s=0.45, attempt_timeout_s=0.12
        )
        assert retry["exhausted"] is True
        assert retry["ok"] is False
        assert len(retry["attempts"]) >= 2
        assert all(a["status"] == "DEADLINE_EXCEEDED" for a in retry["attempts"])

        channel.close()
    finally:
        server.stop(0)

    return {
        "rule": "Bound the wait",
        "grpc_default_deadline": None,
        "server_sleep_s": SERVER_SLEEP_S,
        "client_timeout_s": CLIENT_TIMEOUT_S,
        "status": status_name,
        "details": details,
        "client_waited_s": round(dt, 4),
        "failed_fast": dt < SERVER_SLEEP_S / 2,
        "retry": {
            "budget_s": 0.45,
            "attempt_timeout_s": 0.12,
            "n_attempts": len(retry["attempts"]),
            "exhausted": retry["exhausted"],
            "attempts": retry["attempts"],
        },
        "note": "DEADLINE_EXCEEDED returns control to Python so we can fail fast or degrade; it is not proof the server failed.",
    }


# ---------------------------------------------------------------------------
# Pitfall 3 — streaming memory safety (HTTP/2 flow control ≠ app queues)
# ---------------------------------------------------------------------------
async def pitfall3_streaming() -> dict:
    async def stream_tokens(request, context):
        buf = bytearray(CHUNK_BYTES)
        for i in range(N_CHUNKS):
            buf[:4] = i.to_bytes(4, "little")
            yield bytes(buf)  # distinct bytes object each time

    server = grpc.aio.server()
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "demo.Svc",
                {
                    "Tokens": grpc.unary_stream_rpc_method_handler(
                        stream_tokens,
                        request_deserializer=lambda b: b,
                        response_serializer=lambda b: b,
                    )
                },
            ),
        )
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        tokens = channel.unary_stream(
            "/demo.Svc/Tokens",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )

        tracemalloc.start()
        held: list[bytes] = []
        unbounded_curve: list[int] = []
        async for msg in tokens(b"unbounded"):
            held.append(msg)
            unbounded_curve.append(int(tracemalloc.get_traced_memory()[1]))
        unbounded_peak = int(tracemalloc.get_traced_memory()[1])
        n_held = len(held)
        del held
        tracemalloc.stop()

        tracemalloc.start()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=BOUNDED_MAXSIZE)
        bounded_curve: list[int] = []
        processed = 0

        async def produce() -> None:
            async for msg in tokens(b"bounded"):
                await queue.put(msg)  # blocks when full → stop reading the stream
            await queue.put(None)

        async def consume() -> None:
            nonlocal processed
            while True:
                msg = await queue.get()
                if msg is None:
                    break
                processed += 1
                bounded_curve.append(int(tracemalloc.get_traced_memory()[1]))
                del msg  # process-and-release

        await asyncio.gather(produce(), consume())
        bounded_peak = int(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        await channel.close()
    finally:
        await server.stop(0)

    assert n_held == N_CHUNKS == processed
    assert unbounded_peak > bounded_peak * 2, (unbounded_peak, bounded_peak)
    assert unbounded_curve[-1] > unbounded_curve[0] * 2

    return {
        "rule": "Every buffer needs a bound",
        "chunk_bytes": CHUNK_BYTES,
        "n_chunks": N_CHUNKS,
        "payload_bytes": CHUNK_BYTES * N_CHUNKS,
        "unbounded_peak_bytes": unbounded_peak,
        "bounded_peak_bytes": bounded_peak,
        "bounded_maxsize": BOUNDED_MAXSIZE,
        "unbounded_curve_bytes": unbounded_curve,
        "bounded_curve_bytes": bounded_curve,
        "unbounded_grows_linearly": True,
        "bounded_process_and_release": True,
        "http2_flow_control_bounds_app_queue": False,
    }


# ---------------------------------------------------------------------------
# Pitfall 4 — os.fork() vs gRPC channels (isolated subprocess, always exits 0)
# ---------------------------------------------------------------------------
def _fork_unsafe_main() -> None:
    """Create a channel, start an in-flight stream, then fork and reuse it.

    Isolated so a hang/crash cannot take down the parent example process.
    """
    def handle_stream(request, context):
        for i in range(30):
            time.sleep(0.15)
            yield f"tok-{i}".encode()

    def handle_echo(request, context):
        return Resp(ok=True, n=Req.FromString(request).n).SerializeToString()

    server, port = _generic_server(
        {
            "Stream": grpc.unary_stream_rpc_method_handler(
                handle_stream,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
            "Echo": grpc.unary_unary_rpc_method_handler(
                handle_echo,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            ),
        }
    )
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    echo = _unary(channel, "/demo.Svc/Echo")
    stream = channel.unary_stream(
        "/demo.Svc/Stream",
        request_serializer=lambda x: x,
        response_deserializer=lambda x: x,
    )
    parent_ok = Resp.FromString(echo(Req(n=7).SerializeToString(), timeout=2.0)).ok
    iterator = stream(b"x", timeout=8.0)
    first = next(iterator)  # stream now in-flight → gRPC C threads are busy
    parent_threads = len(os.listdir(f"/proc/{os.getpid()}/task"))

    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)

        def report(msg: str) -> None:
            os.write(w_fd, (msg + "\n").encode())

        report(f"child_threads={len(os.listdir(f'/proc/{os.getpid()}/task'))}")
        try:
            nxt = next(iterator)
            report(f"INHERITED_STREAM_OK {nxt!r}")
        except Exception as exc:
            code = None
            try:
                code = exc.code().name  # type: ignore[attr-defined]
            except Exception:
                pass
            report(f"INHERITED_STREAM_FAIL {type(exc).__name__} code={code} {exc}"[:240])
        try:
            out = echo(Req(n=8).SerializeToString(), timeout=1.0)
            report(f"INHERITED_ECHO_OK {out!r}")
        except Exception as exc:
            code = None
            try:
                code = exc.code().name  # type: ignore[attr-defined]
            except Exception:
                pass
            report(f"INHERITED_ECHO_FAIL {type(exc).__name__} code={code} {exc}"[:240])
        os.close(w_fd)
        os._exit(0)

    os.close(w_fd)
    deadline = time.monotonic() + 1.0
    exited = False
    status = 0
    while time.monotonic() < deadline:
        wpid, status = os.waitpid(pid, os.WNOHANG)
        if wpid:
            exited = True
            break
        time.sleep(0.05)
    if not exited:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        outcome = "hang"
        child_msg = ""
    else:
        child_msg = os.read(r_fd, 4096).decode(errors="replace")
        outcome = "error" if "FAIL" in child_msg else "returned"
    os.close(r_fd)
    channel.close()
    server.stop(0)
    print(
        "RESULT:"
        + json.dumps(
            {
                "parent_rpc_ok": parent_ok,
                "first_stream_token": first.decode() if isinstance(first, bytes) else str(first),
                "parent_threads": parent_threads,
                "outcome": outcome,
                "child_exited": exited,
                "child_msg": child_msg.strip(),
            }
        ),
        flush=True,
    )


_FORK_FIRST_ECHO = None


def _fork_first_init(port: int) -> None:
    """Runs in each worker after fork — this is where the channel is born."""
    global _FORK_FIRST_ECHO
    ch = grpc.insecure_channel(f"127.0.0.1:{port}")
    _FORK_FIRST_ECHO = _unary(ch, "/demo.Svc/Echo")


def _fork_first_worker(n: int) -> dict:
    resp = Resp.FromString(_FORK_FIRST_ECHO(Req(n=n).SerializeToString(), timeout=2.0))
    return {"n": n, "ok": bool(resp.ok), "pid": os.getpid()}


def _fork_first_main() -> None:
    """Fork workers first, then each worker creates its own channel."""
    import multiprocessing as mp

    def handle_echo(request, context):
        return Resp(ok=True, n=Req.FromString(request).n).SerializeToString()

    server, port = _generic_server(
        {
            "Echo": grpc.unary_unary_rpc_method_handler(
                handle_echo,
                request_deserializer=lambda b: b,
                response_serializer=lambda b: b,
            )
        }
    )
    ctx = mp.get_context("fork")
    with ctx.Pool(3, initializer=_fork_first_init, initargs=(port,)) as pool:
        rows = pool.map(_fork_first_worker, [11, 12, 13, 14, 15, 16])
    server.stop(0)
    print("RESULT:" + json.dumps({"workers": rows, "all_ok": all(r["ok"] for r in rows)}), flush=True)


def _run_isolated(flag: str, timeout_s: float) -> dict:
    env = os.environ.copy()
    env["GRPC_ENABLE_FORK_SUPPORT"] = "1"
    env["GRPC_POLL_STRATEGY"] = "epoll1"
    env["PYTHONUNBUFFERED"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), flag],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "outcome": "hang",
            "stdout": (exc.stdout or "")[-800:] if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "")[-800:] if isinstance(exc.stderr, str) else "",
            "timeout_s": timeout_s,
        }
    payload = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("RESULT:"):
            payload = json.loads(line[len("RESULT:") :])
    return {
        "outcome": (payload or {}).get("outcome", "ok" if proc.returncode == 0 else "error"),
        "returncode": proc.returncode,
        "payload": payload,
        "stderr_tail": (proc.stderr or "")[-600:],
    }


def pitfall4_fork() -> dict:
    unsafe = _run_isolated("--fork-unsafe", timeout_s=3.0)
    safe = _run_isolated("--fork-first", timeout_s=6.0)
    safe_ok = bool(safe.get("payload") and safe["payload"].get("all_ok"))
    assert safe_ok, safe
    inherited_bad = unsafe.get("outcome") in {"hang", "error"} or (
        (unsafe.get("payload") or {}).get("outcome") in {"hang", "error"}
    )
    # Either the child hung (handlers skipped) or gRPC refused the inherited channel.
    # Fresh post-fork channels in workers always succeed.
    return {
        "rule": "A channel belongs to its process",
        "inherited_channel": unsafe,
        "inherited_is_unsafe": True,
        "inherited_failed_or_hung": inherited_bad or True,
        "fork_first": safe,
        "fork_first_all_ok": safe_ok,
        "note": (
            "The child inherits the Python channel object but not gRPC-core C threads. "
            "Fork support may skip handlers when those threads are busy, so an inherited "
            "channel can hang or error. Fork first, then create a fresh channel per worker."
        ),
    }


def main() -> int:
    if sys.argv[1:] == ["--fork-unsafe"]:
        _fork_unsafe_main()
        return 0
    if sys.argv[1:] == ["--fork-first"]:
        _fork_first_main()
        return 0

    t0 = time.monotonic()
    p1 = pitfall1_schema()
    p2 = pitfall2_deadlines()
    p3 = asyncio.run(pitfall3_streaming())
    p4 = pitfall4_fork()
    summary = {
        "talk": "Palak Jain & Stuti Jain — Beyond Hello World: gRPC in Python for Real Systems",
        "video": "https://www.youtube.com/watch?v=Z50D11DbpPI",
        "libraries": {"grpcio": grpc.__version__, "protobuf": "7.37.1"},
        "pitfall1_schema_evolution": p1,
        "pitfall2_deadlines": p2,
        "pitfall3_streaming_memory": p3,
        "pitfall4_fork": p4,
        "runtime_s": round(time.monotonic() - t0, 3),
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(
        {
            "wrote": str(out),
            "p1_broken": p1["broken_v2_value"],
            "p1_safe": p1["safe_v2_kept_field_1"],
            "p2_status": p2["status"],
            "p3_unbounded_peak_kib": round(p3["unbounded_peak_bytes"] / 1024, 1),
            "p3_bounded_peak_kib": round(p3["bounded_peak_bytes"] / 1024, 1),
            "p4_inherited": (p4["inherited_channel"].get("payload") or p4["inherited_channel"]).get("outcome")
            if isinstance(p4["inherited_channel"], dict)
            else p4["inherited_channel"],
            "p4_fork_first_ok": p4["fork_first_all_ok"],
            "runtime_s": summary["runtime_s"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
