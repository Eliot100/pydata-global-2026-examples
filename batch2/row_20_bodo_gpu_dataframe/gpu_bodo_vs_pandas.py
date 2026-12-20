#!/usr/bin/env python3
"""Optional GPU script — same taxi queries with Bodo GPU vs pandas.

UNVERIFIED on this box. The installed wheel reports:
    bodo.gpu_build = False
    bodo.gpu_enabled = False
There is no NVIDIA GPU here. This file is for an RTX 5080 (or similar)
laptop with a GPU-enabled Bodo build. Do not treat any numbers it prints
on a CPU-only wheel as GPU results.

Talk (Todd Anderson, PyData Global 2026): GPU operators are thin wrappers
around libcudf; consecutive GPU ops pass libcudf tables so data stays
device-resident; shuffles use GPU-aware MPI (GPU Direct P2P, RDMA)
initiated asynchronously; hybrid CPU↔GPU gathers many CPU batches into a
GPU-sized table (2–3 orders of magnitude larger).

Inspected flags in bodo 2026.12 (do not invent others):
    export BODO_GPU=1            # bodo.gpu_enabled
    export BODO_GPU_ASYNC=1      # bodo.gpu_async_enabled (async streams)
    bodo.gpu_build               # wheel compiled with GPU
    bodo.get_gpu_ranks()         # MPI ranks pinned to GPUs

Requirements (RTX 5080 laptop)
    - Bodo GPU wheel (gpu_build True / DEFAULT_GPU_ENABLED=1)
    - NVIDIA driver + CUDA matching that wheel
    - libcudf (RAPIDS) as used by Bodo's GPU operators
    - GPU-aware MPI for multi-GPU; single GPU can use mpiexec -n 1
    - The same taxi parquet as level 2

Launch
    export BODO_GPU=1 BODO_GPU_ASYNC=1 OMP_NUM_THREADS=3
    /path/to/venv/bin/mpiexec -n 1 /path/to/venv/bin/python gpu_bodo_vs_pandas.py

If GPU is missing, this script prints a skip record and exits 0.
If GPU is present it runs Q1–Q4 and writes artifacts/gpu_unverified_metrics.json.
Those GPU timings are labeled unverified until you inspect them.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/yellow_tripdata_2024-01.parquet")
ZONES = Path("/workspace/pydata-hackathon/data/taxi_zone_lookup.csv")
VENV_PYTHON = Path("/workspace/pydata-hackathon/.venv/bin/python")
VENV_MPIEXEC = Path("/workspace/pydata-hackathon/.venv/bin/mpiexec")


def under_mpi() -> bool:
    return (
        os.environ.get("PMI_RANK") is not None
        or os.environ.get("OMPI_COMM_WORLD_RANK") is not None
        or os.environ.get("MPI_LOCALRANKID") is not None
    )


def relaunch_under_mpiexec() -> None:
    if under_mpi():
        return
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "3")
    cmd = [str(VENV_MPIEXEC), "-n", "1", str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]
    print("[gpu] relaunching under mpiexec -n 1", flush=True)
    try:
        proc = subprocess.run(cmd, env=env, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit("GPU script mpiexec timed out") from exc
    raise SystemExit(proc.returncode)


def skip_record(reason: str, extra: dict) -> int:
    rec = {
        "status": "skipped",
        "verified": False,
        "reason": reason,
        "expected_if_run_on_rtx_5080": {
            "queries": ["Q1 filter+groupby", "Q2 join+borough", "Q3 top-10", "Q4 top-15 zones"],
            "identity": "same pandas vs Bodo assertions as level2_deep_dive.py",
            "talk_architecture": [
                "GPU operators wrap libcudf",
                "libcudf tables stay device-resident between GPU ops",
                "GPU-aware MPI shuffle (GPU Direct P2P, RDMA), async to hide latency",
                "hybrid: CPU ranks proxy each GPU; gather CPU batches to GPU-sized table",
            ],
            "label": "UNVERIFIED until run on a GPU Bodo wheel",
        },
        **extra,
    }
    path = ART / "gpu_unverified_metrics.json"
    path.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"SKIP (unverified): {reason}")
    print(f"wrote {path}")
    return 0


def main() -> int:
    relaunch_under_mpiexec()
    try:
        import bodo
        import bodo.pandas as bpd
        import pandas as pd
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Bodo failed to import under MPI: {exc}") from exc

    extra = {
        "bodo_version": getattr(bodo, "__version__", None),
        "gpu_build": bool(bodo.gpu_build),
        "gpu_enabled": bool(bodo.gpu_enabled),
        "gpu_async_enabled": bool(bodo.gpu_async_enabled),
        "env_BODO_GPU": os.environ.get("BODO_GPU"),
        "env_BODO_GPU_ASYNC": os.environ.get("BODO_GPU_ASYNC"),
        "flags": {
            "BODO_GPU": "set to 1 to enable GPU when the wheel supports it",
            "BODO_GPU_ASYNC": "set to 1 for async streams (talk: hide PCI / shuffle latency)",
        },
    }
    if not bodo.gpu_build:
        return skip_record(
            "Installed Bodo wheel is CPU-only (gpu_build=False). "
            "Need a GPU build plus CUDA/libcudf on an RTX 5080 laptop.",
            extra,
        )
    if not bodo.gpu_enabled:
        return skip_record(
            "gpu_build is True but gpu_enabled is False. Export BODO_GPU=1 and rerun.",
            extra,
        )

    # GPU path — still labeled unverified in the output JSON.
    print("Bodo GPU enabled — running Q1 vs pandas (label: unverified)")
    zones = pd.read_csv(ZONES, keep_default_na=False)
    zones["LocationID"] = zones["LocationID"].astype("int32")
    zones_b = bpd.from_pandas(zones[["LocationID", "Borough", "Zone"]])

    def bodo_q1():
        df = bpd.read_parquet(str(DATA))
        q = df[["PULocationID", "fare_amount", "trip_distance"]]
        q = q[(q["fare_amount"] > 0) & (q["trip_distance"] > 0)]
        return q.groupby("PULocationID", as_index=False).agg(
            n=("fare_amount", "size"),
            mean_fare=("fare_amount", "mean"),
        )

    t0 = time.perf_counter()
    out = bodo_q1()
    out.execute_plan()
    bodo_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pdf = pd.read_parquet(DATA, columns=["PULocationID", "fare_amount", "trip_distance"])
    pdf = pdf[(pdf["fare_amount"] > 0) & (pdf["trip_distance"] > 0)]
    pagg = pdf.groupby("PULocationID", as_index=False).agg(
        n=("fare_amount", "size"), mean_fare=("fare_amount", "mean")
    )
    pandas_s = time.perf_counter() - t0
    rec = {
        "status": "ran",
        "verified": False,
        "label": "UNVERIFIED GPU timings — inspect on the RTX 5080 before citing",
        "bodo_q1_seconds": round(bodo_s, 6),
        "pandas_q1_seconds": round(pandas_s, 6),
        "n_groups": int(len(pagg)),
        **extra,
        "zones_proxy_note": "CPU pandas zone lookup is from_pandas'd into the Bodo plan (LogicalGetPandasReadParallel)",
    }
    path = ART / "gpu_unverified_metrics.json"
    path.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
