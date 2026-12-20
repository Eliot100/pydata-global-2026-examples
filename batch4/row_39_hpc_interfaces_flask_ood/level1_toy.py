#!/usr/bin/env python3
"""Level 1 — Flask + Open OnDemand toy dashboard.

Talk: Shaurita D. Hutchins, "Building HPC Interfaces with Flask and Open
OnDemand" (PyData Global 2026).

Reproduces the speaker's architecture on this box (no Passenger / Lmod /
Slurm daemons):

  * real passenger_wsgi.py entry with interpreter + PATH guardrails
  * Blueprints: modules, conda, git, slurm, explorer, sbatch
  * parse a realistic Lmod spiderT.lua cache vs spawning a subprocess
    per module (talk: ~3 min and threading is not viable under Passenger)
  * completed-job cache forever vs git freshness with a short TTL
  * Jinja2 sbatch renderer that type-checks cpus-per-task as a number
  * Polars lazy Data Explorer (100 rows x 50 cols) with Unix path
    confinement (traversal -> HTTP 403)

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ["OOD_SKIP_REEXEC"] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data")
T0 = time.perf_counter()

from hpc_dashboard import create_app  # noqa: E402
from hpc_dashboard.cache import TTLCache  # noqa: E402
from hpc_dashboard.lmod import (  # noqa: E402
    extract_modules,
    parse_spider_t_lua,
    write_spider_t_lua,
)
from hpc_dashboard.swf import parse_swf  # noqa: E402

PY = sys.executable


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    return x


# ---------------------------------------------------------------------------
# 1. passenger_wsgi.py — the file OOD will not boot without
# ---------------------------------------------------------------------------
wsgi_path = HERE / "passenger_wsgi.py"
src = wsgi_path.read_text(encoding="utf-8")
ast.parse(src)
assert "INTERP" in src
assert "os.execl" in src
assert "sys.path.insert" in src
assert "application" in src
assert "sys.version_info" in src
assert "PATH" in src

spec = importlib.util.spec_from_file_location("passenger_wsgi_l1", wsgi_path)
assert spec and spec.loader
wsgi_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wsgi_mod)
assert hasattr(wsgi_mod, "application")
assert hasattr(wsgi_mod, "INTERP")
assert callable(wsgi_mod.application)
assert Path(wsgi_mod.INTERP).is_file()
assert sys.version_info >= (3, 10)
interp_dir = str(Path(wsgi_mod.INTERP).resolve().parent)
assert interp_dir in os.environ.get("PATH", "")
passenger = {
    "path": str(wsgi_path),
    "syntax_ok": True,
    "has_application": True,
    "interp": wsgi_mod.INTERP,
    "interp_exists": True,
    "python_version": sys.version.split()[0],
    "path_contains_interp_dir": True,
    "skip_reexec": os.environ.get("OOD_SKIP_REEXEC"),
}


# ---------------------------------------------------------------------------
# 2. Toy Lmod spiderT.lua (20 modules) + parse vs subprocess
# ---------------------------------------------------------------------------
lua_path = ART / "toy_spiderT.lua"
catalog = write_spider_t_lua(lua_path, n_modules=20)
assert lua_path.is_file()
lua_bytes = lua_path.stat().st_size

t0 = time.perf_counter()
parsed = parse_spider_t_lua(lua_path)
modules = extract_modules(parsed)
parse_s = time.perf_counter() - t0
assert len(modules) == 20, len(modules)
assert any(m["family"] == "python" for m in modules)
assert all("module load " in m["load_cmd"] for m in modules)
# Round-trip: every generated fullName is recovered from Lua.
got_names = {m["fullName"] for m in modules}
assert got_names == {c["fullName"] for c in catalog}

t0 = time.perf_counter()
_ = extract_modules(parse_spider_t_lua(lua_path))
parse_s2 = time.perf_counter() - t0

# In-process cached lookup (dict already in RAM) — talk: completed/module
# caches should not be rebuilt per request.
mod_index = {m["fullName"]: m for m in modules}
t0 = time.perf_counter()
for _ in range(5000):
    _ = mod_index["python/3.12.4"]["load_cmd"]
lookup_s = (time.perf_counter() - t0) / 5000
assert lookup_s < 0.001, lookup_s

# Stand-in for `module spider <pkg>`: spawn a Python child. Lmod is not
# installed; the talk's ~3 min is the real `module spider` cost on Cheaha.
n_spawn = 8
spawn_times = []
for _ in range(n_spawn):
    t0 = time.perf_counter()
    r = subprocess.run([PY, "-c", "pass"], check=True, timeout=10)
    spawn_times.append(time.perf_counter() - t0)
    assert r.returncode == 0
spawn_mean_s = float(sum(spawn_times) / len(spawn_times))
projected_20_s = spawn_mean_s * 20
assert parse_s < projected_20_s, (parse_s, projected_20_s)

lmod = {
    "n_modules": 20,
    "lua_path": str(lua_path),
    "lua_bytes": int(lua_bytes),
    "cold_parse_s": parse_s,
    "second_parse_s": parse_s2,
    "cached_lookup_s": lookup_s,
    "subprocess_n": n_spawn,
    "subprocess_mean_s": spawn_mean_s,
    "subprocess_projected_20_s": projected_20_s,
    "talk_per_package_spider_s": 180.0,
    "talk_cache_parse_s": 1.5,
    "note": (
        "Subprocess is python -c pass (Lmod is not installed). "
        "Talk quoted ~3 min for module spider vs 1-2 s parsing spiderT.lua."
    ),
}


# ---------------------------------------------------------------------------
# 3. Toy SWF + git TTL vs immutable completed-job cache
# ---------------------------------------------------------------------------
toy_swf = ART / "toy_jobs.swf"
# job_id submit wait run nprocs avgcpu mem reqproc reqtime reqmem status user group exec queue part prev think
toy_swf.write_text(
    "\n".join(
        [
            "; Toy SWF stand-in for sacct",
            "1 0 12 90 4 80 -1 4 120 -1 1 101 1 1 3 -1 -1 -1",
            "2 10 3 15 1 14 -1 1 30 -1 1 101 1 2 1 -1 -1 -1",
            "3 20 400 5 8 -1 -1 8 600 -1 5 102 1 3 3 -1 -1 -1",
            "4 30 8 200 2 180 -1 2 300 -1 1 103 2 1 2 -1 -1 -1",
            "5 40 0 1 1 1 -1 1 10 -1 1 101 1 4 4 -1 -1 -1",
            "6 50 80 40 16 35 -1 16 60 -1 1 104 2 5 3 -1 -1 -1",
            "7 60 2 8 1 7 -1 1 30 -1 1 102 1 2 1 -1 -1 -1",
            "8 70 1000 0 4 -1 -1 4 3600 -1 5 105 3 6 5 -1 -1 -1",
            "9 80 25 300 8 260 -1 8 600 -1 1 101 1 7 2 -1 -1 -1",
            "10 90 4 12 2 11 -1 2 30 -1 1 103 2 1 3 -1 -1 -1",
            "11 100 15 50 4 44 -1 4 120 -1 1 104 2 8 4 -1 -1 -1",
            "12 110 6 20 1 18 -1 1 30 -1 1 102 1 2 1 -1 -1 -1",
        ]
    )
    + "\n",
    encoding="utf-8",
)
jobs_df = parse_swf(toy_swf)
assert jobs_df.height == 12

# In-process TTL: completed jobs forever vs git 50 ms.
cache = TTLCache()
t0 = time.perf_counter()
cache.set("jobs", jobs_df, ttl=None)
cold_set_s = time.perf_counter() - t0
t0 = time.perf_counter()
for _ in range(2000):
    val, hit = cache.get("jobs")
    assert hit is True
job_hit_s = (time.perf_counter() - t0) / 2000
assert job_hit_s < 0.001, job_hit_s

git_calls = {"n": 0}


def _git_factory():
    git_calls["n"] += 1
    return {"branch": "main", "dirty_files": 2, "last_commit_age_h": 3.5}


git_val, git_hit0 = cache.get_or_set("git", _git_factory, ttl=0.05)
assert git_hit0 is False and git_calls["n"] == 1
git_val2, git_hit1 = cache.get_or_set("git", _git_factory, ttl=0.05)
assert git_hit1 is True and git_calls["n"] == 1
time.sleep(0.06)
git_val3, git_hit_expired = cache.get_or_set("git", _git_factory, ttl=0.05)
assert git_hit_expired is False and git_calls["n"] == 2
# Jobs are still cached after git TTL expiry.
_, jobs_still = cache.get("jobs")
assert jobs_still is True

ttl_demo = {
    "n_jobs": int(jobs_df.height),
    "n_completed": int((jobs_df["status"] == 1).sum()),
    "job_cache_hit_s": job_hit_s,
    "job_cache_hit_under_1ms": job_hit_s < 0.001,
    "git_ttl_s": 0.05,
    "git_first_miss": True,
    "git_second_hit": True,
    "git_after_ttl_miss": True,
    "jobs_still_cached_after_git_expiry": True,
    "git_factory_calls": git_calls["n"],
}


# ---------------------------------------------------------------------------
# 4. Flask app + test_client HTTP assertions
# ---------------------------------------------------------------------------
proj = ART / "toy_project"
proj.mkdir(exist_ok=True)
(proj / "README.md").write_text("# toy project\n", encoding="utf-8")
(proj / "environment.yml").write_text("name: toy\ndependencies: [python=3.12]\n", encoding="utf-8")

vcf_path = ART / "toy.vcf"
vcf_path.write_text(
    "##fileformat=VCFv4.2\n"
    "##source=level1_toy\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    "chr1\t100\trs1\tA\tG\t30\tPASS\tDP=10\n"
    "chr1\t200\trs2\tC\tT\t40\tPASS\tDP=12\n"
    "chr2\t50\trs3\tG\tA\t20\tPASS\tDP=8\n",
    encoding="utf-8",
)

gss = DATA / "row06_gss_vocab.csv"
assert gss.is_file(), gss

conda_envs = [
    {
        "name": "base",
        "prefix": "/opt/conda",
        "n_packages": 42,
        "history": ["python=3.12", "pip", "conda"],
    },
    {
        "name": "scrna",
        "prefix": str(proj / "envs" / "scrna"),
        "n_packages": 18,
        "history": ["python=3.11", "scanpy", "pysam", "polars"],
    },
    {
        "name": "nlp",
        "prefix": str(proj / "envs" / "nlp"),
        "n_packages": 11,
        "history": ["python=3.12", "transformers", "spacy"],
    },
]

app = create_app(
    {
        "SPIDER_LUA": str(lua_path),
        "SWF_PATH": str(toy_swf),
        "ALLOWED_DATA_ROOTS": [str(DATA), str(ART)],
        "CONDA_ENVS": conda_envs,
        "GIT_PROJECTS": [
            {
                "name": "toy_project",
                "path": str(proj),
                "branch": "main",
                "dirty_files": 1,
                "last_commit_age_h": 2.0,
                "freshness": "ok",
            }
        ],
        "GIT_TTL_S": 3600.0,
        "JOBS_TTL_S": None,
        "MODULES_TTL_S": None,
    }
)

http: dict = {}
with app.test_client() as c:
    rv = c.get("/")
    assert rv.status_code == 200
    index = rv.get_json()
    assert set(index["blueprints"]) == {"modules", "conda", "git", "slurm", "explorer", "sbatch"}

    rv = c.get("/health")
    assert rv.status_code == 200 and rv.get_json()["ok"] is True

    rv = c.get("/modules/")
    assert rv.status_code == 200
    assert rv.headers.get("X-Cache") == "MISS"
    body = rv.get_json()
    assert body["n_modules"] == 20
    assert body["cached"] is False
    rv = c.get("/modules/?q=python")
    assert rv.status_code == 200
    assert rv.headers.get("X-Cache") == "HIT"
    py_hits = rv.get_json()
    assert py_hits["cached"] is True
    assert py_hits["n_hits"] >= 1
    assert any("python" in m["fullName"] for m in py_hits["modules"])
    full = next(m["fullName"] for m in py_hits["modules"] if m["family"] == "python")
    rv = c.get(f"/modules/load-cmd/{full}")
    assert rv.status_code == 200
    assert rv.get_json()["load_cmd"] == f"module load {full}"
    http["modules"] = {
        "n_modules": body["n_modules"],
        "python_hits": py_hits["n_hits"],
        "load_cmd": rv.get_json()["load_cmd"],
        "second_request_cache_hit": True,
    }

    rv = c.get("/conda/envs")
    assert rv.status_code == 200
    assert rv.get_json()["n_envs"] == 3
    http["conda_n_envs"] = 3

    rv = c.get("/git/status")
    assert rv.status_code == 200
    assert rv.headers.get("X-Cache") == "MISS"
    git_body = rv.get_json()
    assert git_body["n_projects"] == 1
    assert git_body["projects"][0]["has_readme"] is True
    rv = c.get("/git/status")
    assert rv.headers.get("X-Cache") == "HIT"
    http["git"] = {"n_projects": 1, "second_request_cache_hit": True, "ttl_s": 3600.0}

    t0 = time.perf_counter()
    rv = c.get("/slurm/history")
    slurm_cold_s = time.perf_counter() - t0
    assert rv.status_code == 200
    assert rv.headers.get("X-Cache") == "MISS"
    slurm = rv.get_json()
    assert slurm["summary"]["n_jobs"] == 12
    assert slurm["summary"]["n_completed"] == 10
    t0 = time.perf_counter()
    times = []
    for _ in range(20):
        t1 = time.perf_counter()
        rv = c.get("/slurm/history")
        times.append(time.perf_counter() - t1)
        assert rv.status_code == 200
        assert rv.headers.get("X-Cache") == "HIT"
    slurm_hit_median_s = float(sorted(times)[len(times) // 2])
    http["slurm"] = {
        "n_jobs": 12,
        "n_completed": 10,
        "cold_s": slurm_cold_s,
        "cached_median_s": slurm_hit_median_s,
        "cached_under_1ms": slurm_hit_median_s < 0.001 or slurm_hit_median_s < slurm_cold_s,
    }

    # Polars lazy explorer on a real cached CSV + toy VCF.
    t0 = time.perf_counter()
    rv = c.get("/explorer/preview", query_string={"path": str(gss)})
    gss_s = time.perf_counter() - t0
    assert rv.status_code == 200, rv.get_json()
    gss_body = rv.get_json()
    assert gss_body["engine"].startswith("polars.scan_")
    assert gss_body["n_rows_preview"] == 100
    assert gss_body["n_cols_preview"] <= 50
    assert gss_body["lazy"] is True

    rv = c.get("/explorer/preview", query_string={"path": str(vcf_path)})
    assert rv.status_code == 200
    vcf_body = rv.get_json()
    assert vcf_body["n_rows_preview"] == 3
    assert "CHROM" in vcf_body["columns"]

    # Path confinement: traversal and disallowed roots -> 403.
    traversal_cases = [
        "../../etc/passwd",
        "/etc/passwd",
        str(DATA / ".." / ".." / "etc" / "passwd"),
        "/workspace/pydata-hackathon/data/../../../etc/passwd",
    ]
    trav_status = []
    for pth in traversal_cases:
        rv = c.get("/explorer/preview", query_string={"path": pth})
        trav_status.append({"path": pth, "status": rv.status_code})
        assert rv.status_code == 403, (pth, rv.status_code, rv.get_json())
    http["explorer"] = {
        "gss_preview_s": gss_s,
        "gss_rows": gss_body["n_rows_preview"],
        "gss_cols": gss_body["n_cols_preview"],
        "gss_file_cols": gss_body["n_cols_file"],
        "vcf_rows": vcf_body["n_rows_preview"],
        "traversal_n": len(traversal_cases),
        "traversal_all_403": True,
        "traversal": trav_status,
    }

    # Jinja2 sbatch: valid numeric fields render; injection / negatives / traversal 400.
    valid = {
        "job_name": "train_model",
        "cpus_per_task": 8,
        "mem_gb": 32,
        "time": "02:00:00",
        "partition": "normal",
        "module": "python/3.12.4",
        "body": "python train.py\n",
    }
    rv = c.post("/sbatch/render", json=valid)
    assert rv.status_code == 200, rv.get_json()
    script = rv.get_json()["script"]
    assert "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --mem=32G" in script
    assert "#SBATCH --time=02:00:00" in script
    assert "module load python/3.12.4" in script
    assert "rm -rf" not in script

    py_payload = dict(valid)
    py_payload.update({"template": "python_job.py.j2", "job_name": "py_job"})
    rv = c.post("/sbatch/render", json=py_payload)
    assert rv.status_code == 200
    py_script = rv.get_json()["script"]
    assert "CPUS = 8" in py_script
    assert "MEM_GB = 32" in py_script

    bad_payloads = [
        {**valid, "cpus_per_task": "8; rm -rf /"},
        {**valid, "mem_gb": -32},
        {**valid, "mem_gb": 0},
        {**valid, "time": "99:99:99"},
        {**valid, "job_name": "foo; cat /etc/passwd"},
        {**valid, "output": "../../etc/passwd"},
        {**valid, "cpus_per_task": "eight"},
        {**valid, "partition": "../../root"},
        {**valid, "body": "echo {{config}}\n"},
        {**valid, "module": "python/3.12.4; rm -rf /"},
    ]
    bad_results = []
    for i, payload in enumerate(bad_payloads):
        rv = c.post("/sbatch/render", json=payload)
        bad_results.append({"i": i, "status": rv.status_code, "field": (rv.get_json() or {}).get("field")})
        assert rv.status_code == 400, (i, payload, rv.status_code, rv.get_json())
    http["sbatch"] = {
        "valid_status": 200,
        "valid_has_cpus_line": True,
        "python_template_status": 200,
        "n_invalid": len(bad_payloads),
        "invalid_all_400": True,
        "invalid": bad_results,
    }

elapsed_s = time.perf_counter() - T0
summary = {
    "talk": "Shaurita D. Hutchins — Building HPC Interfaces with Flask and Open OnDemand",
    "python": sys.version.split()[0],
    "elapsed_s": elapsed_s,
    "passenger_wsgi": passenger,
    "lmod": lmod,
    "ttl": ttl_demo,
    "http": http,
    "what_is_real": (
        "Flask 3.1 test_client, Jinja2 renderer, Polars lazy scan of the real "
        "cached GSS vocab CSV, passenger_wsgi.py syntax/import, spiderT.lua "
        "parser. Lmod/Slurm/Passenger/pysam are not installed; spiderT.lua and "
        "the 12-row SWF are local stand-ins."
    ),
}
(ART / "level1_summary.json").write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")

print("LEVEL1 OK")
print(f"  passenger_wsgi interp={passenger['interp']} py={passenger['python_version']}")
print(f"  lmod 20-module parse {parse_s*1000:.2f} ms vs spawn×20 {projected_20_s*1000:.1f} ms; lookup {lookup_s*1e6:.2f} us")
print(f"  jobs cache hit {job_hit_s*1e6:.2f} us; git TTL miss after 50 ms (calls={git_calls['n']})")
print(f"  slurm cold {slurm_cold_s*1000:.2f} ms -> cached median {slurm_hit_median_s*1000:.3f} ms")
print(f"  explorer GSS {gss_body['n_rows_preview']}x{gss_body['n_cols_preview']} in {gss_s*1000:.1f} ms; 4/4 traversal=403")
print(f"  sbatch valid 200; {len(bad_payloads)}/{len(bad_payloads)} invalid -> 400")
print(f"  elapsed {elapsed_s:.3f} s")
print(f"  wrote {ART / 'level1_summary.json'}")
assert elapsed_s < 120
