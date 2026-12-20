#!/usr/bin/env python3
"""Level 2 — Flask HPC dashboard on 59,715 real SDSC-SP2 jobs + TLC taxi files.

Talk: Shaurita D. Hutchins, "Building HPC Interfaces with Flask and Open
OnDemand" (PyData Global 2026).

Exercises the full Blueprint app via Flask test_client():

  1. Lmod spiderT.lua (400 modules) parse + cache vs per-module subprocess
  2. Slurm history on the real Parallel Workloads Archive SDSC-SP2 trace
     (59,715 jobs) — cold vs TTL-cached /slurm/history
  3. Polars lazy 100x50 Data Explorer vs eager pandas full load on the
     real 47 MB / 3.07M-row NYC taxi Parquet and 12 MB / 200k-row CSV,
     plus Unix path confinement
  4. Jinja2 sbatch validator: 20 valid & malicious payloads

Chart: artifacts/row39_hpc_interfaces_flask_ood.png

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ["OOD_SKIP_REEXEC"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data")
SWF = DATA / "row39_hpc" / "SDSC-SP2-1998-4.2-cln.swf.gz"
PARQUET = DATA / "row29_nyc_taxi" / "yellow_tripdata_2023-01.parquet"
CSV = DATA / "yellow_tripdata_2024-01_slice_200k.csv"
PY = "/workspace/pydata-hackathon/.venv/bin/python"
T0 = time.perf_counter()

from hpc_dashboard import create_app
from hpc_dashboard.lmod import extract_modules, parse_spider_t_lua, write_spider_t_lua
from hpc_dashboard.swf import parse_swf, summarize_jobs

assert SWF.is_file(), SWF
assert PARQUET.is_file(), PARQUET
assert CSV.is_file(), CSV


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    return float(s[len(s) // 2])


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs))


# ===========================================================================
# 1. Lmod spiderT.lua — 400 modules
# ===========================================================================
lua_path = ART / "spiderT.lua"
catalog = write_spider_t_lua(lua_path, n_modules=400)
lua_bytes = lua_path.stat().st_size

parse_times = []
n_mod = None
for _ in range(5):
    t0 = time.perf_counter()
    parsed = parse_spider_t_lua(lua_path)
    modules = extract_modules(parsed)
    parse_times.append(time.perf_counter() - t0)
    n_mod = len(modules)
assert n_mod == 400, n_mod
assert {c["fullName"] for c in catalog} == {m["fullName"] for m in modules}
parse_s = _median(parse_times)

mod_index = {m["fullName"]: m for m in modules}
names = [m["fullName"] for m in modules]
t0 = time.perf_counter()
for _ in range(200):
    for nm in names:
        _ = mod_index[nm]["load_cmd"]
lookup_all_s = (time.perf_counter() - t0) / 200  # lookup of all 400 names
lookup_one_s = lookup_all_s / 400.0
assert lookup_one_s < 0.001

# python -c pass stand-in for `module spider`. Measure 20 real spawns.
spawn_n = 20
spawn_times = []
for _ in range(spawn_n):
    t0 = time.perf_counter()
    subprocess.run([PY, "-c", "pass"], check=True, timeout=10)
    spawn_times.append(time.perf_counter() - t0)
spawn_mean_s = _mean(spawn_times)
scale_n = [1, 10, 25, 50, 100, 200, 400]
scale_subproc = [spawn_mean_s * n for n in scale_n]
projected_400_s = spawn_mean_s * 400

# One real multi-spawn point so the projection is anchored.
t0 = time.perf_counter()
for _ in range(25):
    subprocess.run([PY, "-c", "pass"], check=True, timeout=10)
spawn_25_s = time.perf_counter() - t0

lmod = {
    "n_modules": 400,
    "n_families": len({m["family"] for m in modules}),
    "lua_path": str(lua_path),
    "lua_bytes": int(lua_bytes),
    "lua_kb": round(lua_bytes / 1024.0, 3),
    "cold_parse_s": parse_s,
    "parse_times_s": parse_times,
    "cached_lookup_one_s": lookup_one_s,
    "cached_lookup_all400_s": lookup_all_s,
    "subprocess_standin": "python -c pass (Lmod not installed)",
    "subprocess_n_measured": spawn_n,
    "subprocess_mean_s": spawn_mean_s,
    "subprocess_25_s": spawn_25_s,
    "subprocess_projected_400_s": projected_400_s,
    "speedup_parse_vs_projected_400": projected_400_s / parse_s if parse_s else None,
    "scale_n": scale_n,
    "scale_subproc_s": scale_subproc,
    "talk_module_spider_s": 180.0,
    "talk_cache_parse_s": 1.5,
    "talk_note": (
        "Talk: per-package module spider ~3 min, spiderT.lua parse 1-2 s on Cheaha. "
        "This box has no Lmod; subprocess is python -c pass. 400 modules is the "
        "requested stand-in size, not Cheaha's full software stack."
    ),
}


# ===========================================================================
# 2. Isolated Polars lazy vs pandas eager (RSS + latency)
# ===========================================================================
MEASURE = r"""
import json, os, resource, sys, time
os.environ["OMP_NUM_THREADS"] = "3"
path, kind = sys.argv[1], sys.argv[2]
if kind.startswith("pandas"):
    import pandas as pd
else:
    import polars as pl
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t0 = time.perf_counter()
if kind == "pandas_parquet":
    df = pd.read_parquet(path)
    rows, cols = int(df.shape[0]), int(df.shape[1])
    engine = "pandas.read_parquet"
elif kind == "pandas_csv":
    df = pd.read_csv(path)
    rows, cols = int(df.shape[0]), int(df.shape[1])
    engine = "pandas.read_csv"
elif kind == "polars_parquet":
    lf = pl.scan_parquet(path)
    names = list(lf.collect_schema().names())[:50]
    df = lf.select(names).head(100).collect()
    rows, cols = int(df.height), int(df.width)
    engine = "polars.scan_parquet.head(100)"
elif kind == "polars_csv":
    lf = pl.scan_csv(path)
    names = list(lf.collect_schema().names())[:50]
    df = lf.select(names).head(100).collect()
    rows, cols = int(df.height), int(df.width)
    engine = "polars.scan_csv.head(100)"
else:
    raise SystemExit("bad kind")
elapsed = time.perf_counter() - t0
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({
    "kind": kind,
    "engine": engine,
    "rows": rows,
    "cols": cols,
    "elapsed_s": elapsed,
    "rss0_kb": int(rss0),
    "rss1_kb": int(rss1),
    "delta_mb": (int(rss1) - int(rss0)) / 1024.0,
}))
"""


def measure_kind(path: Path, kind: str, n: int = 2) -> dict:
    runs = []
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "3"
    env["MKL_NUM_THREADS"] = "3"
    for _ in range(n):
        r = subprocess.run(
            [PY, "-c", MEASURE, str(path), kind],
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
        if r.returncode != 0:
            raise RuntimeError(f"{kind} failed: {r.stderr[-800:]}")
        runs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    # Median by elapsed.
    runs.sort(key=lambda d: d["elapsed_s"])
    mid = runs[len(runs) // 2]
    mid["n_runs"] = n
    mid["elapsed_s_runs"] = [d["elapsed_s"] for d in runs]
    mid["delta_mb_runs"] = [d["delta_mb"] for d in runs]
    return mid


explorer_iso = {
    "parquet": {
        "path": str(PARQUET),
        "bytes": int(PARQUET.stat().st_size),
        "mb": round(PARQUET.stat().st_size / 1024 ** 2, 3),
        "polars": measure_kind(PARQUET, "polars_parquet", n=2),
        "pandas": measure_kind(PARQUET, "pandas_parquet", n=2),
    },
    "csv": {
        "path": str(CSV),
        "bytes": int(CSV.stat().st_size),
        "mb": round(CSV.stat().st_size / 1024 ** 2, 3),
        "polars": measure_kind(CSV, "polars_csv", n=2),
        "pandas": measure_kind(CSV, "pandas_csv", n=2),
    },
}
pq_pl = explorer_iso["parquet"]["polars"]
pq_pd = explorer_iso["parquet"]["pandas"]
csv_pl = explorer_iso["csv"]["polars"]
csv_pd = explorer_iso["csv"]["pandas"]
assert pq_pl["rows"] == 100
assert pq_pd["rows"] == 3_066_766
assert csv_pl["rows"] == 100
assert csv_pd["rows"] == 200_000
assert pq_pl["elapsed_s"] < pq_pd["elapsed_s"]
assert csv_pl["elapsed_s"] < csv_pd["elapsed_s"]
# Lazy preview must not pull the full frame into RSS.
assert pq_pl["delta_mb"] < pq_pd["delta_mb"]
assert csv_pl["delta_mb"] < csv_pd["delta_mb"]


# ===========================================================================
# 3. Flask app over the real trace + real files
# ===========================================================================
app = create_app(
    {
        "SPIDER_LUA": str(lua_path),
        "SWF_PATH": str(SWF),
        "ALLOWED_DATA_ROOTS": [str(DATA), str(ART)],
        "CONDA_ENVS": [
            {"name": "base", "prefix": "/opt/conda", "n_packages": 80, "history": ["python=3.12"]},
            {"name": "scrna", "prefix": "/home/uab/.conda/envs/scrna", "n_packages": 40, "history": ["scanpy", "pysam"]},
        ],
        "GIT_PROJECTS": [
            {
                "name": "cheaha-dashboard",
                "path": str(HERE),
                "branch": "main",
                "dirty_files": 0,
                "last_commit_age_h": 0.5,
                "has_readme": True,
                "freshness": "ok",
            }
        ],
        "GIT_TTL_S": 3600.0,
        "JOBS_TTL_S": None,
        "MODULES_TTL_S": None,
    }
)

VALID_PAYLOADS = [
    {"job_name": "train_model", "cpus_per_task": 8, "mem_gb": 32, "time": "02:00:00", "partition": "normal", "module": "python/3.12.4", "body": "python train.py\n"},
    {"job_name": "debug", "cpus_per_task": 1, "mem_gb": 4, "time": "00:30:00", "partition": "express", "body": "echo debug\n"},
    {"job_name": "blast_run", "cpus_per_task": 16, "mem_gb": 64, "time": "12:00:00", "partition": "high", "module": "blast-plus/2.15.0", "body": "blastn -query q.fa -db nt\n"},
    {"job_name": "jupyter", "cpus_per_task": 4, "mem_gb": 16, "time": "1-00:00:00", "partition": "normal", "body": "jupyter lab\n"},
    {"job_name": "gpu_train", "cpus_per_task": 32, "mem_gb": 128, "time": "04:00:00", "partition": "high", "module": "pytorch/2.3.0", "body": "python train.py --amp\n"},
    {"job_name": "qc", "cpus_per_task": 2, "mem_gb": 8, "time": "00:15:00", "partition": "express", "module": "fastqc/0.12.1", "body": "fastqc *.fastq.gz\n"},
    {"job_name": "align_bwa", "cpus_per_task": 8, "mem_gb": 32, "time": "08:00:00", "partition": "normal", "module": "bwa/0.7.18", "body": "bwa mem ref.fa r1.fq r2.fq\n"},
    {"job_name": "gatk_hc", "cpus_per_task": 64, "mem_gb": 256, "time": "2-00:00:00", "partition": "low", "module": "gatk/4.5.0.0", "body": "gatk HaplotypeCaller\n"},
    {"job_name": "hello", "cpus_per_task": 1, "mem_gb": 2, "time": "00:10:00", "partition": "standby", "body": "echo hello\n"},
    {"job_name": "polars_etl", "cpus_per_task": 8, "mem_gb": 16, "time": "01:00:00", "partition": "normal", "template": "python_job.py.j2", "module": "polars/1.2.1"},
]

INVALID_PAYLOADS = [
    {"label": "inject cpus=8; rm -rf /", "payload": {**VALID_PAYLOADS[0], "cpus_per_task": "8; rm -rf /"}},
    {"label": "mem_gb=-32", "payload": {**VALID_PAYLOADS[0], "mem_gb": -32}},
    {"label": "mem_gb=0", "payload": {**VALID_PAYLOADS[0], "mem_gb": 0}},
    {"label": "time=99:99:99", "payload": {**VALID_PAYLOADS[0], "time": "99:99:99"}},
    {"label": "job_name shell ; cat", "payload": {**VALID_PAYLOADS[0], "job_name": "foo; cat /etc/passwd"}},
    {"label": "job_name $(reboot)", "payload": {**VALID_PAYLOADS[0], "job_name": "$(reboot)"}},
    {"label": "output ../../etc/passwd", "payload": {**VALID_PAYLOADS[0], "output": "../../etc/passwd"}},
    {"label": "cpus_per_task=eight", "payload": {**VALID_PAYLOADS[0], "cpus_per_task": "eight"}},
    {"label": "partition ../../root", "payload": {**VALID_PAYLOADS[0], "partition": "../../root"}},
    {"label": "jinja body {{config}}", "payload": {**VALID_PAYLOADS[0], "body": "echo {{config}}\n"}},
]

TRAVERSAL = [
    "../../etc/passwd",
    "/etc/passwd",
    "/workspace/pydata-hackathon/data/../../../etc/passwd",
    str(DATA / ".." / ".." / "etc" / "shadow"),
]

http: dict = {}
with app.test_client() as c:
    rv = c.get("/")
    assert rv.status_code == 200
    assert "slurm" in rv.get_json()["blueprints"]

    # --- modules ---
    t0 = time.perf_counter()
    rv = c.get("/modules/")
    mod_cold_s = time.perf_counter() - t0
    assert rv.status_code == 200
    assert rv.headers.get("X-Cache") == "MISS"
    mod_body = rv.get_json()
    assert mod_body["n_modules"] == 400
    t0 = time.perf_counter()
    rv = c.get("/modules/?q=python")
    mod_hit_s = time.perf_counter() - t0
    assert rv.headers.get("X-Cache") == "HIT"
    py_hits = rv.get_json()["n_hits"]
    assert py_hits >= 1
    http["modules"] = {
        "n_modules": 400,
        "cold_s": mod_cold_s,
        "cached_s": mod_hit_s,
        "python_hits": py_hits,
    }

    # --- slurm history: 3 cold + 50 cached ---
    cache = app.extensions["hpc_cache"]
    cold_s = []
    slurm_body = None
    for _ in range(3):
        cache.clear("slurm:jobs")
        t0 = time.perf_counter()
        rv = c.get("/slurm/history")
        cold_s.append(time.perf_counter() - t0)
        assert rv.status_code == 200
        assert rv.headers.get("X-Cache") == "MISS"
        slurm_body = rv.get_json()
    cached_s = []
    for _ in range(50):
        t0 = time.perf_counter()
        rv = c.get("/slurm/history")
        cached_s.append(time.perf_counter() - t0)
        assert rv.status_code == 200
        assert rv.headers.get("X-Cache") == "HIT"
    summary = slurm_body["summary"]
    assert summary["n_jobs"] == 59_715, summary["n_jobs"]
    assert summary["n_completed"] == 43_117, summary["n_completed"]
    assert summary["n_users"] == 437
    http["slurm"] = {
        "n_jobs": summary["n_jobs"],
        "n_completed": summary["n_completed"],
        "n_other_status": summary["n_other_status"],
        "n_users": summary["n_users"],
        "n_queues": summary["n_queues"],
        "wait_s": summary["wait_s"],
        "run_s": summary["run_s"],
        "completed_wait_s": summary["completed_wait_s"],
        "completed_run_s": summary["completed_run_s"],
        "by_queue": summary["by_queue"],
        "by_status": summary["by_status"],
        "efficiency": summary["efficiency"],
        "top_users": summary["top_users"],
        "max_n_procs": summary["max_n_procs"],
        "median_n_procs": summary["median_n_procs"],
        "cold_s_runs": cold_s,
        "cold_s": _median(cold_s),
        "cached_s_runs_n": 50,
        "cached_median_s": _median(cached_s),
        "cached_mean_s": _mean(cached_s),
        "cached_min_s": float(min(cached_s)),
        "cached_max_s": float(max(cached_s)),
        "speedup_cold_over_cached": (_median(cold_s) / _median(cached_s)) if _median(cached_s) else None,
    }
    # Filtered route still hits the job-frame cache.
    rv = c.get("/slurm/history", query_string={"queue": "normal", "status": "completed"})
    assert rv.status_code == 200
    filt = rv.get_json()["summary"]
    assert filt["n_jobs"] <= 59_715
    http["slurm"]["normal_completed_n"] = filt["n_jobs"]

    # --- explorer HTTP ---
    t0 = time.perf_counter()
    rv = c.get("/explorer/preview", query_string={"path": str(PARQUET)})
    pq_http_s = time.perf_counter() - t0
    assert rv.status_code == 200, rv.get_json()
    pq_http = rv.get_json()
    assert pq_http["n_rows_preview"] == 100
    assert pq_http["n_cols_preview"] <= 50
    assert pq_http["n_cols_file"] == 19
    assert pq_http["lazy"] is True

    t0 = time.perf_counter()
    rv = c.get("/explorer/preview", query_string={"path": str(CSV)})
    csv_http_s = time.perf_counter() - t0
    assert rv.status_code == 200, rv.get_json()
    csv_http = rv.get_json()
    assert csv_http["n_rows_preview"] == 100
    assert csv_http["n_cols_file"] == 11

    trav = []
    for pth in TRAVERSAL:
        rv = c.get("/explorer/preview", query_string={"path": pth})
        trav.append({"path": pth, "status": rv.status_code, "error": (rv.get_json() or {}).get("error")})
        assert rv.status_code == 403, (pth, rv.status_code, rv.get_json())

    # Allowed real file still works after the attacks.
    rv = c.get("/explorer/preview", query_string={"path": str(PARQUET)})
    assert rv.status_code == 200

    http["explorer"] = {
        "parquet_http_s": pq_http_s,
        "parquet_rows": pq_http["n_rows_preview"],
        "parquet_cols": pq_http["n_cols_preview"],
        "parquet_file_cols": pq_http["n_cols_file"],
        "csv_http_s": csv_http_s,
        "csv_rows": csv_http["n_rows_preview"],
        "csv_cols": csv_http["n_cols_preview"],
        "csv_file_cols": csv_http["n_cols_file"],
        "traversal": trav,
        "traversal_n": len(TRAVERSAL),
        "traversal_all_403": True,
    }

    # --- sbatch 20 payloads ---
    sbatch_rows = []
    n_valid_pass = 0
    n_invalid_rej = 0
    for i, payload in enumerate(VALID_PAYLOADS, start=1):
        rv = c.post("/sbatch/render", json=payload)
        ok = rv.status_code == 200
        if ok:
            n_valid_pass += 1
            script = rv.get_json()["script"]
            assert f"--cpus-per-task={payload['cpus_per_task']}" in script
            assert f"--mem={payload['mem_gb']}G" in script
        sbatch_rows.append(
            {
                "i": i,
                "kind": "valid",
                "label": payload["job_name"],
                "status": rv.status_code,
                "expected": 200,
                "pass": ok,
            }
        )
        assert ok, (payload["job_name"], rv.status_code, rv.get_json())
    for i, item in enumerate(INVALID_PAYLOADS, start=11):
        rv = c.post("/sbatch/render", json=item["payload"])
        ok = rv.status_code == 400
        if ok:
            n_invalid_rej += 1
        sbatch_rows.append(
            {
                "i": i,
                "kind": "invalid",
                "label": item["label"],
                "status": rv.status_code,
                "expected": 400,
                "pass": ok,
                "field": (rv.get_json() or {}).get("field"),
            }
        )
        assert ok, (item["label"], rv.status_code, rv.get_json())
    assert n_valid_pass == 10
    assert n_invalid_rej == 10
    http["sbatch"] = {
        "n_payloads": 20,
        "n_valid": 10,
        "n_invalid": 10,
        "n_valid_pass": n_valid_pass,
        "n_invalid_rejected": n_invalid_rej,
        "valid_pass_rate": 1.0,
        "invalid_reject_rate": 1.0,
        "overall_pass_rate": 1.0,
        "rows": sbatch_rows,
    }

    rv = c.get("/conda/envs")
    assert rv.status_code == 200 and rv.get_json()["n_envs"] == 2
    rv = c.get("/git/status")
    assert rv.status_code == 200
    rv = c.get("/git/status")
    assert rv.headers.get("X-Cache") == "HIT"


# Cross-check SWF in-process (same file the blueprint parsed).
df = parse_swf(SWF)
assert df.height == 59_715
inproc = summarize_jobs(df)
assert inproc["n_jobs"] == http["slurm"]["n_jobs"]
assert inproc["n_completed"] == http["slurm"]["n_completed"]

elapsed_s = time.perf_counter() - T0

metrics = {
    "talk": "Shaurita D. Hutchins — Building HPC Interfaces with Flask and Open OnDemand",
    "python": sys.version.split()[0],
    "elapsed_s": elapsed_s,
    "dataset": {
        "name": "SDSC-SP2-1998-4.2-cln.swf",
        "source": "Parallel Workloads Archive",
        "path": str(SWF),
        "bytes": int(SWF.stat().st_size),
        "n_jobs": 59715,
        "computer": "IBM SP2",
        "installation": "SDSC",
        "start": "1998-04-24",
        "end": "2000-04-29",
        "max_procs": 128,
        "note": "Local stand-in for a live Slurm sacct daemon; records are real HPC jobs.",
    },
    "lmod": lmod,
    "explorer_isolated": explorer_iso,
    "http": http,
    "latency_ratios": {
        "parquet_pandas_over_polars": pq_pd["elapsed_s"] / pq_pl["elapsed_s"],
        "csv_pandas_over_polars": csv_pd["elapsed_s"] / csv_pl["elapsed_s"],
        "parquet_rss_pandas_over_polars": (pq_pd["delta_mb"] / pq_pl["delta_mb"]) if pq_pl["delta_mb"] > 0 else None,
        "csv_rss_pandas_over_polars": (csv_pd["delta_mb"] / csv_pl["delta_mb"]) if csv_pl["delta_mb"] > 0 else None,
        "slurm_cold_over_cached": http["slurm"]["speedup_cold_over_cached"],
        "lmod_subproc400_over_parse": lmod["speedup_parse_vs_projected_400"],
    },
    "what_is_real": (
        "59,715-job SDSC-SP2 SWF trace; NYC TLC Yellow Taxi Jan 2023 Parquet "
        "(3,066,766 rows) and Jan 2024 200k CSV slice; Flask 3.1 test_client; "
        "Jinja2; Polars lazy scans; pandas eager loads; passenger_wsgi.py."
    ),
    "what_is_standin": (
        "spiderT.lua is generated from real scientific Python/HPC module metadata "
        "in Lmod's schema (no Lmod daemon). python -c pass stands in for "
        "module spider. No Passenger, Slurm, or pysam on this box."
    ),
    "not_reproduced": (
        "Talk wall-clock of ~3 min for module spider and 1-2 s for Cheaha's "
        "full spiderT.lua; UAB Cheaha / Ohio Supercomputer live OOD apps; "
        "pysam VCF viewer (stdlib VCF parser used instead)."
    ),
}


# ===========================================================================
# 4. Publication-quality 4-panel chart
# ===========================================================================
def render_chart(m: dict, out: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 160,
            "axes.formatter.use_mathtext": False,
            "text.usetex": False,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
        }
    )
    C_PL = "#0072B2"
    C_PD = "#D55E00"
    C_CACHE = "#009E73"
    C_SUB = "#CC79A7"
    C_PARSE = "#56B4E9"
    C_TALK = "#000000"
    C_WAIT = "#0072B2"
    C_RUN = "#E69F00"
    C_PASS = "#009E73"
    C_INJ = "#D55E00"

    fig, axes = plt.subplots(2, 2, figsize=(16.4, 12.2))
    axA, axB, axC, axD = axes.ravel()
    fig.suptitle(
        "HPC Flask + Open OnDemand: Lmod cache, Slurm history, Polars explorer, sbatch validation",
        fontsize=13,
        y=0.995,
    )

    def _fmt_bar(val: float) -> str:
        if val < 0.1:
            return "<0.1"
        if val >= 100:
            return f"{val:.0f}"
        return f"{val:.1f}"

    # ----- A: latency + RSS -----
    pq = m["explorer_isolated"]["parquet"]
    csv = m["explorer_isolated"]["csv"]
    labels_a = [
        "Parquet\nlatency (ms)",
        "Parquet\nRSS delta (MB)",
        "CSV\nlatency (ms)",
        "CSV\nRSS delta (MB)",
    ]
    polars_raw = [
        pq["polars"]["elapsed_s"] * 1000.0,
        pq["polars"]["delta_mb"],
        csv["polars"]["elapsed_s"] * 1000.0,
        csv["polars"]["delta_mb"],
    ]
    pandas_raw = [
        pq["pandas"]["elapsed_s"] * 1000.0,
        pq["pandas"]["delta_mb"],
        csv["pandas"]["elapsed_s"] * 1000.0,
        csv["pandas"]["delta_mb"],
    ]
    # Log scale cannot draw 0; CSV Polars RSS delta is 0.0 (no ru_maxrss bump).
    polars_a = [max(v, 0.08) for v in polars_raw]
    pandas_a = [max(v, 0.08) for v in pandas_raw]
    x = np.arange(len(labels_a))
    w = 0.36
    b1 = axA.bar(x - w / 2, polars_a, w, label="Polars lazy head(100)", color=C_PL, zorder=3)
    b2 = axA.bar(x + w / 2, pandas_a, w, label="pandas eager full load", color=C_PD, zorder=3)
    axA.set_xticks(x)
    axA.set_xticklabels(labels_a)
    axA.set_ylabel("Value (ms or MB, log scale)")
    axA.set_yscale("log")
    ratio_lat = m["latency_ratios"]["parquet_pandas_over_polars"]
    ratio_mem = m["latency_ratios"]["parquet_rss_pandas_over_polars"]
    axA.set_title(
        "A  Polars lazy 100-row preview vs pandas eager full load\n"
        f"Parquet {pq['pandas']['rows']:,} rows: pandas {ratio_lat:.1f}x slower, {ratio_mem:.1f}x RSS",
        loc="left",
        pad=8,
    )
    axA.legend(loc="upper left", frameon=False, fontsize=9)
    axA.grid(axis="y", linestyle=":", alpha=0.45, which="both", zorder=0)
    axA.set_axisbelow(True)
    ymax = max(max(polars_a), max(pandas_a))
    axA.set_ylim(0.05, ymax * 4.0)
    for bars, raws in ((b1, polars_raw), (b2, pandas_raw)):
        for rect, val in zip(bars, raws):
            axA.text(
                rect.get_x() + rect.get_width() / 2,
                max(val, 0.08) * 1.18,
                _fmt_bar(val),
                ha="center",
                va="bottom",
                fontsize=9,
                clip_on=False,
            )

    # ----- B: Lmod scaling -----
    lm = m["lmod"]
    ns = np.array(lm["scale_n"], dtype=float)
    sub = np.array(lm["scale_subproc_s"], dtype=float) * 1000.0
    parse_ms = lm["cold_parse_s"] * 1000.0
    lookup_ms = np.array([lm["cached_lookup_one_s"] * n * 1000.0 for n in ns])
    axB.plot(ns, sub, "-o", color=C_SUB, lw=2.2, ms=7, label="per-module subprocess (python -c pass, projected)")
    axB.plot(ns, np.full_like(ns, parse_ms), "--", color=C_PARSE, lw=2.2, label=f"spiderT.lua parse once ({parse_ms:.1f} ms)")
    axB.plot(ns, lookup_ms, "-s", color=C_CACHE, lw=2.2, ms=6, label="cached dict lookup of n names")
    axB.scatter(
        [400],
        [lm["talk_module_spider_s"] * 1000.0],
        marker="*",
        s=160,
        color=C_TALK,
        zorder=5,
        label="talk (Cheaha): module spider ~3 min",
    )
    axB.scatter(
        [400],
        [lm["talk_cache_parse_s"] * 1000.0],
        marker="D",
        s=50,
        color="#444444",
        zorder=5,
        label="talk (Cheaha): spiderT.lua 1-2 s",
    )
    axB.scatter(
        [25],
        [lm["subprocess_25_s"] * 1000.0],
        marker="x",
        s=70,
        color=C_SUB,
        zorder=6,
        label=f"measured 25 spawns ({lm['subprocess_25_s']*1000:.0f} ms)",
    )
    axB.set_xscale("log")
    axB.set_yscale("log")
    axB.set_xlabel("Number of modules")
    axB.set_ylabel("Time (ms)")
    axB.set_title(
        "B  Lmod spiderT.lua parse vs per-module subprocess\n"
        f"{lm['n_modules']} modules, {lm['lua_kb']:.0f} KB: parse {parse_ms:.1f} ms, "
        f"400 spawns {lm['subprocess_projected_400_s']:.1f} s",
        loc="left",
        pad=8,
    )
    axB.grid(True, which="both", linestyle=":", alpha=0.45)
    axB.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.16),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.0,
        handlelength=1.6,
        borderaxespad=0.0,
    )
    axB.set_xticks(ns)
    axB.set_xticklabels([str(int(n)) for n in ns])
    axB.set_xlim(0.8, 560)
    axB.set_ylim(5e-5, 4e5)

    # ----- C: wait/runtime by queue + API latency -----
    sl = m["http"]["slurm"]
    queues = sl["by_queue"]
    qn = [q["queue"] for q in queues]
    wait = [q["median_wait_s"] if q["median_wait_s"] and q["median_wait_s"] > 0 else np.nan for q in queues]
    run = [q["median_run_s"] if q["median_run_s"] and q["median_run_s"] > 0 else np.nan for q in queues]
    njob = [q["n_jobs"] for q in queues]
    xq = np.arange(len(qn))
    wq = 0.36
    axC.bar(xq - wq / 2, wait, wq, label="median wait (s)", color=C_WAIT, zorder=3)
    axC.bar(xq + wq / 2, run, wq, label="median runtime (s)", color=C_RUN, zorder=3)
    axC.set_xticks(xq)
    axC.set_xticklabels([f"{q}\n{n:,} jobs" for q, n in zip(qn, njob)], fontsize=9)
    axC.set_ylabel("Seconds (log)")
    axC.set_yscale("log")
    axC.set_title(
        "C  SDSC-SP2 wait and runtime by queue (59,715 real jobs)\n"
        f"wait median {sl['wait_s']['median']:.0f} s, mean {sl['wait_s']['mean']:.0f} s; "
        f"API cold {sl['cold_s']*1000:.0f} ms vs cached {sl['cached_median_s']*1000:.1f} ms "
        f"({sl['speedup_cold_over_cached']:.0f}x)",
        loc="left",
        pad=8,
    )
    axC.legend(loc="upper left", frameon=False, fontsize=9)
    axC.grid(axis="y", linestyle=":", alpha=0.45, which="both")
    axC.set_axisbelow(True)
    axC.set_xlabel(
        f"Queue  |  completed {sl['n_completed']:,}/{sl['n_jobs']:,}   "
        f"{sl['n_users']} users   CPU eff. median {sl['efficiency']['median']:.2f}   "
        "No_Class runtime unknown",
        fontsize=9,
        labelpad=6,
    )

    # ----- D: security scorecard (grouped, not 20 identical bars) -----
    groups = [
        ("Valid numeric sbatch", 10, 10, "HTTP 200"),
        ("Shell / Jinja injection", 4, 4, "HTTP 400"),
        ("sbatch path traversal", 2, 2, "HTTP 400"),
        ("Type / range errors", 4, 4, "HTTP 400"),
        ("Explorer path confinement", 4, 4, "HTTP 403"),
    ]
    yg = np.arange(len(groups))
    widths = [g[1] / g[2] for g in groups]
    axD.barh(yg, widths, color=C_PASS, height=0.62, edgecolor="white")
    axD.set_yticks(yg)
    axD.set_yticklabels([g[0] for g in groups], fontsize=10)
    axD.invert_yaxis()
    axD.set_xlim(0, 1.55)
    axD.set_xlabel("Pass rate")
    axD.set_xticks([0, 0.5, 1.0])
    axD.set_xticklabels(["0", "0.5", "1.0"])
    n_ok = sum(1 for r in m["http"]["sbatch"]["rows"] if r["pass"])
    trav_n = m["http"]["explorer"]["traversal_n"]
    axD.set_title(
        "D  sbatch Jinja2 validator and explorer confinement\n"
        f"{n_ok}/20 sbatch payloads and {trav_n}/{trav_n} traversals at the designed HTTP status",
        loc="left",
        pad=8,
    )
    for yi, g in enumerate(groups):
        axD.text(1.03, yi, f"{g[1]}/{g[2]}  {g[3]}", va="center", ha="left", fontsize=9, color="#333333", clip_on=False)
    rejected = [
        "cpus=8; rm -rf /",
        "mem=-32 / 0",
        "time=99:99:99",
        "job; cat /etc/passwd",
        "$(reboot)",
        "output ../../etc/passwd",
        "cpus=eight",
        "partition ../../root",
        "body {{config}}",
        "../../etc/passwd (explorer)",
    ]
    axD.text(
        0.0,
        -0.22,
        "Rejected payloads: " + "   |   ".join(rejected),
        transform=axD.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#333333",
        wrap=True,
        clip_on=False,
    )
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.30, hspace=0.55)
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


chart_path = ART / "row39_hpc_interfaces_flask_ood.png"
render_chart(metrics, chart_path)
assert chart_path.is_file()
metrics["chart"] = str(chart_path)
metrics["elapsed_s"] = time.perf_counter() - T0

(ART / "level2_metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2) + "\n", encoding="utf-8")

print("LEVEL2 OK")
print(f"  SWF {metrics['dataset']['n_jobs']:,} jobs; completed {http['slurm']['n_completed']:,}; users {http['slurm']['n_users']}")
print(f"  wait median {http['slurm']['wait_s']['median']:.1f}s mean {http['slurm']['wait_s']['mean']:.1f}s")
print(f"  slurm API cold {http['slurm']['cold_s']*1000:.2f} ms -> cached {http['slurm']['cached_median_s']*1000:.3f} ms ({http['slurm']['speedup_cold_over_cached']:.1f}x)")
print(f"  lmod parse {lmod['cold_parse_s']*1000:.2f} ms; spawn mean {lmod['subprocess_mean_s']*1000:.2f} ms; proj400 {lmod['subprocess_projected_400_s']:.3f}s")
print(f"  parquet polars {pq_pl['elapsed_s']*1000:.1f} ms / {pq_pl['delta_mb']:.1f} MB vs pandas {pq_pd['elapsed_s']*1000:.1f} ms / {pq_pd['delta_mb']:.1f} MB")
print(f"  csv     polars {csv_pl['elapsed_s']*1000:.1f} ms / {csv_pl['delta_mb']:.1f} MB vs pandas {csv_pd['elapsed_s']*1000:.1f} ms / {csv_pd['delta_mb']:.1f} MB")
print(f"  sbatch {http['sbatch']['n_valid_pass']}/10 valid, {http['sbatch']['n_invalid_rejected']}/10 invalid rejected; explorer 403 {http['explorer']['traversal_n']}/4")
print(f"  elapsed {metrics['elapsed_s']:.3f} s")
print(f"  wrote {ART / 'level2_metrics.json'}")
print(f"  wrote {chart_path}")
assert metrics["elapsed_s"] < 120
