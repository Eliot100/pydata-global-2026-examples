# Slide Plan — Row 39: Building HPC Interfaces with Flask and Open OnDemand

- **Source Talk**: Shaurita D. Hutchins — *Building HPC Interfaces with Flask and Open OnDemand* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=9lZbuI7xbCQ
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/row39_hpc_interfaces_flask_ood.png`
- **GPU Needed**: No (Flask 3.1 `test_client`, Jinja2, Polars lazy scan, pandas eager load; CPU-only)
- **What is real**: Flask app with Blueprints + a real `passenger_wsgi.py` entry (syntax/import, interpreter on `PATH`); Jinja2 sbatch renderer with numeric field checks; Polars lazy 100×50 preview of real cached GSS CSV (Level 1) and NYC TLC Parquet/CSV (Level 2); 59,715-job Parallel Workloads Archive SDSC-SP2 trace.
- **What is stand-in / not reproduced**: No Open OnDemand Passenger, Lmod, Slurm, or pysam on this box. `spiderT.lua` is generated in Lmod’s schema from real scientific Python/HPC module names. `python -c pass` stands in for `module spider`. Talk wall-clock of ~3 min (per-package spider) and 1–2 s (Cheaha’s full spider cache) is Cheaha, not this box. VCF preview uses the stdlib (pysam is not installed).

---

## Slide 1 — Parse Lmod’s spider cache; type-check `#SBATCH` numbers

**Headline**: *Open OnDemand will not boot a Flask app without `passenger_wsgi.py` and the right Python on `PATH`. Do not shell out `module spider` per package — parse `spiderT.lua` and cache completed jobs forever.*

**Core Idea (Level 1 Toy — verified in `artifacts/level1_summary.json`, elapsed `0.4623` s, Python `3.12.16`)**:
- **Passenger entry**: `passenger_wsgi.py` parses, exports `application`, pins `INTERP=/workspace/pydata-hackathon/.venv/bin/python`, and puts the interpreter directory on `PATH`. Missing this file is a hard OOD failure (talk).
- **Lmod cache vs subprocess**: 20-module `spiderT.lua` (`13,350` bytes) parses in `0.001480` s. Cached dict lookup is `5.62e-08` s. Eight real `python -c pass` spawns average `0.01553` s; projected 20 spawns `0.3106` s. Talk: per-package `module spider` ~3 min (`180` s) and threading is not viable under Passenger memory limits.
- **TTL**: completed-job cache hit `3.35e-07` s (forever). Git freshness with TTL `0.05` s: miss, hit, then miss after expiry (`git_factory_calls=2`); jobs stay cached. Production git TTL in the app is `3600` s.
- **Explorer + security**: Polars lazy preview of real GSS vocab CSV is `100` rows × `9` cols in `0.01058` s. Four traversal paths (`../../etc/passwd`, `/etc/passwd`, …) return HTTP **403**. Valid `cpus_per_task=8`, `mem_gb=32`, `time='02:00:00'` renders `#SBATCH --cpus-per-task=8`; 10/10 injection and schema payloads (`8; rm -rf /`, negative memory, `../../etc/passwd` output, `{{config}}`) return HTTP **400**.

**Short Code Snippet**:
```python
# passenger_wsgi.py — OOD boots this file, not app.py
if sys.executable != INTERP:
    os.execl(INTERP, INTERP, *sys.argv)
application = create_app()   # WSGI callable

modules = extract_modules(parse_spider_t_lua("spiderT.lua"))  # 0.001480 s, n=20
# cpus_per_task must be an int in [1, 128] — "8; rm -rf /" is HTTP 400
fields, script = render_sbatch({"cpus_per_task": 8, "mem_gb": 32, "time": "02:00:00"})
```

**Bottom Takeaway**: *The dashboard is a memory-constrained Passenger process. Parse the Lmod cache, cache immutable Slurm rows forever, and refuse non-numeric `#SBATCH` fields before Jinja2 runs.*

---

## Slide 2 — 59,715 real SDSC-SP2 jobs: cache the history, lazy-scan the files

**Headline**: *On the real 59,715-job SDSC-SP2 trace, Flask `/slurm/history` drops from `0.2935` s cold to `0.00810` s cached (`36.22×`, 50 hits). Polars `scan_parquet().head(100)` is `0.03350` s / `21.35` MB vs pandas eager `0.5409` s / `1000.4` MB on 3,066,766 TLC rows (`16.14×` / `46.86×`).*

**Real Open-Source Dataset**:
- **Parallel Workloads Archive** `SDSC-SP2-1998-4.2-cln.swf.gz` (`1,205,570` bytes) — IBM SP2 at SDSC, 1998-04-24 to 2000-04-29, max 128 procs. **`59,715` jobs**, **`43,117` completed**, **`16,598` failed_to_start**, **`437` users**, **6** queues. Local stand-in for live `sacct`.
- **NYC TLC Yellow Taxi** Parquet Jan 2023 (`45.465` MB, `3,066,766` rows × `19` cols) and CSV slice Jan 2024 (`11.364` MB, `200,000` rows × `11` cols).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`; `OMP_NUM_THREADS=3`; elapsed `7.055` s):

| What | This box | Talk (Cheaha / OOD) |
|---|---|---|
| Lmod spiderT.lua | `400` modules, `228` families, `258.97` KB, parse `0.02825` s | 1–2 s on the full Cheaha cache |
| Per-module subprocess | `python -c pass` mean `0.01646` s; 25 spawns `0.3890` s; ×400 = `6.583` s (`233.0×` vs parse) | `module spider` ~3 min (`180` s) |
| Cached module lookup | all `400` names `2.78e-05` s | (in-process Flask cache) |
| `/slurm/history` | cold `0.2935` s → cached median `0.008103` s (`36.22×`, n=50) | completed jobs cached forever |
| Wait / runtime | median wait `121.0` s, mean `26474.2` s (max `5,398,691` s); median run `237.0` s | — |
| CPU efficiency | median `0.6857` on `41,425` completed jobs with `avg_cpu>0` | talk: efficiency tab still in progress |
| Parquet preview | Polars lazy `100×19` in `0.03350` s / `21.35` MB RSS Δ; HTTP `0.03404` s | first 100 rows × 50 cols, lazy |
| Parquet eager pandas | `3,066,766` rows in `0.5409` s / `1000.4` MB | Passenger cannot afford this |
| CSV 200k | Polars `0.01520` s / `0.0` MB RSS Δ vs pandas `0.02455` s / `52.77` MB (`1.615×`) | — |
| sbatch + explorer | `10/10` valid → 200, `10/10` invalid → 400; `4/4` traversals → 403 | type-check cpus-per-task |

Queue profile (median wait / run, jobs): express `23` / `62` s (`5,244`); high `374` / `287` s (`9,965`); normal `256` / `218` s (`30,141`, `22,474` completed); low `117` / `1,095` s (`14,009`); standby `23` / `35` s (`283`); No_Class wait `1,258` s (`73` jobs, `0` completed, runtime unknown). `/modules/?q=python` returns `62` hits after a `0.03342` s cold parse, then `0.000896` s cached.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/row39_hpc_interfaces_flask_ood.png` (4-panel: A. Polars lazy 100-row preview vs pandas eager full load — latency and RSS on the 3.07M Parquet and 200k CSV; B. Lmod spiderT.lua parse/cache vs per-module subprocess scaling, with Cheaha talk markers; C. SDSC-SP2 wait/runtime by queue plus Flask cold vs cached API latency; D. sbatch Jinja2 and explorer confinement scorecard, `20/20` + `4/4`).

**What is real vs simulated / not reproduced**:
- Real: SDSC-SP2 SWF job records; TLC Parquet/CSV; Flask 3.1 `test_client` HTTP; Jinja2 render; Polars lazy scans; pandas eager loads; `passenger_wsgi.py` import with `OOD_SKIP_REEXEC=1`.
- Stand-in: `spiderT.lua` generated from real package metadata (Lmod schema, no Lmod daemon); `python -c pass` for `module spider`; toy 12-row SWF and 20-module cache in Level 1; stdlib VCF reader.
- Not reproduced: UAB Cheaha / Ohio Supercomputer live OOD apps; Passenger memory envelope; pysam; talk’s ~3 min / 1–2 s wall-clock on Cheaha’s full module tree.

**Bottom Takeaway**: *A portal that lists modules, jobs, and parquet previews has to run inside Passenger’s RAM budget. Parse `spiderT.lua` once, cache completed jobs forever, lazy-scan `head(100)`, and reject `cpus_per_task='8; rm -rf /'` with HTTP 400 — the 59,715-job trace and the 3.07M-row taxi file both fit that pattern.*
