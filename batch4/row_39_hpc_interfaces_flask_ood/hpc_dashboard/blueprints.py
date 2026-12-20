"""Flask Blueprints for the HPC dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, request

from hpc_dashboard.explorer import preview_file
from hpc_dashboard.lmod import extract_modules, parse_spider_t_lua, search_modules
from hpc_dashboard.sbatch_render import render_sbatch
from hpc_dashboard.security import PathNotAllowed, ValidationError, confine_path
from hpc_dashboard.swf import filter_jobs, jobs_to_preview, parse_swf, summarize_jobs

modules_bp = Blueprint("modules", __name__)
conda_bp = Blueprint("conda", __name__)
git_bp = Blueprint("git", __name__)
slurm_bp = Blueprint("slurm", __name__)
explorer_bp = Blueprint("explorer", __name__)
sbatch_bp = Blueprint("sbatch", __name__)


def _cache():
    return current_app.extensions["hpc_cache"]


def _cache_headers(hit: bool) -> dict[str, str]:
    return {"X-Cache": "HIT" if hit else "MISS"}


# ---------------------------------------------------------------------------
# Lmod
# ---------------------------------------------------------------------------
def _load_modules() -> list[dict[str, Any]]:
    lua = current_app.config.get("SPIDER_LUA")
    if not lua:
        return []
    parsed = parse_spider_t_lua(lua)
    return extract_modules(parsed)


@modules_bp.get("/")
def modules_index():
    ttl = current_app.config.get("MODULES_TTL_S")
    q = request.args.get("q") or ""
    modules, hit = _cache().get_or_set("lmod:modules", _load_modules, ttl=ttl)
    hits = search_modules(modules, q)
    families = sorted({m["family"] for m in hits})
    categories = sorted({m["Category"] for m in hits if m.get("Category")})
    body = {
        "n_modules": len(modules),
        "n_hits": len(hits),
        "n_families": len({m["family"] for m in modules}),
        "q": q,
        "families": families[:80],
        "categories": categories,
        "modules": hits[:200],
        "cached": hit,
    }
    return jsonify(body), 200, _cache_headers(hit)


@modules_bp.get("/load-cmd/<path:full_name>")
def modules_load_cmd(full_name: str):
    ttl = current_app.config.get("MODULES_TTL_S")
    modules, hit = _cache().get_or_set("lmod:modules", _load_modules, ttl=ttl)
    rec = next((m for m in modules if m["fullName"] == full_name), None)
    if rec is None:
        return jsonify(error=f"unknown module {full_name}"), 404
    return jsonify({"fullName": full_name, "load_cmd": rec["load_cmd"], "cached": hit}), 200, _cache_headers(hit)


@modules_bp.post("/refresh")
def modules_refresh():
    _cache().clear("lmod:modules")
    modules, hit = _cache().get_or_set("lmod:modules", _load_modules, ttl=current_app.config.get("MODULES_TTL_S"))
    return jsonify({"n_modules": len(modules), "cached": hit, "refreshed": True})


# ---------------------------------------------------------------------------
# Conda
# ---------------------------------------------------------------------------
@conda_bp.get("/envs")
def conda_envs():
    def _load():
        return list(current_app.config.get("CONDA_ENVS") or [])

    envs, hit = _cache().get_or_set("conda:envs", _load, ttl=3600.0)
    return jsonify({"n_envs": len(envs), "envs": envs, "cached": hit}), 200, _cache_headers(hit)


# ---------------------------------------------------------------------------
# Git / project health (1 h TTL — repos change more often than completed jobs)
# ---------------------------------------------------------------------------
def _project_health(spec: dict[str, Any]) -> dict[str, Any]:
    root = Path(spec["path"])
    files = [p for p in root.rglob("*") if p.is_file()] if root.exists() else []
    large = [str(p) for p in files if p.stat().st_size > 10 * 1024 * 1024]
    return {
        "name": spec.get("name") or root.name,
        "path": str(root),
        "branch": spec.get("branch", "main"),
        "dirty_files": int(spec.get("dirty_files", 0)),
        "last_commit_age_h": float(spec.get("last_commit_age_h", 0.0)),
        "has_readme": (root / "README.md").exists() or bool(spec.get("has_readme")),
        "has_environment_yml": (root / "environment.yml").exists() or bool(spec.get("has_environment_yml")),
        "n_files": len(files) if root.exists() else int(spec.get("n_files", 0)),
        "large_files": large,
        "freshness": spec.get("freshness", "ok" if float(spec.get("last_commit_age_h", 0)) < 24 else "stale"),
    }


@git_bp.get("/status")
def git_status():
    ttl = float(current_app.config.get("GIT_TTL_S") or 3600.0)

    def _load():
        specs = list(current_app.config.get("GIT_PROJECTS") or [])
        return [_project_health(s) if isinstance(s, dict) else _project_health({"path": s}) for s in specs]

    projects, hit = _cache().get_or_set("git:status", _load, ttl=ttl)
    return (
        jsonify({"n_projects": len(projects), "projects": projects, "cached": hit, "ttl_s": ttl}),
        200,
        _cache_headers(hit),
    )


# ---------------------------------------------------------------------------
# Slurm history (completed jobs cached forever)
# ---------------------------------------------------------------------------
def _load_jobs():
    pre = current_app.config.get("JOBS_FRAME")
    if pre is not None:
        return pre
    path = current_app.config.get("SWF_PATH")
    if not path:
        from hpc_dashboard.swf import SWF_COLUMNS
        import polars as pl

        return pl.DataFrame(schema={c: pl.Int64 for c in SWF_COLUMNS})
    return parse_swf(path)


@slurm_bp.get("/history")
def slurm_history():
    ttl = current_app.config.get("JOBS_TTL_S")  # None = forever
    df, hit = _cache().get_or_set("slurm:jobs", _load_jobs, ttl=ttl)
    user = request.args.get("user_id", type=int)
    queue = request.args.get("queue")
    status = request.args.get("status")
    filtered = filter_jobs(df, user_id=user, queue=queue, status=status)
    summary = summarize_jobs(filtered)
    body = {
        "cached": hit,
        "ttl": "forever" if ttl is None else ttl,
        "filters": {"user_id": user, "queue": queue, "status": status},
        "summary": summary,
        "preview": jobs_to_preview(filtered, n=25),
    }
    return jsonify(body), 200, _cache_headers(hit)


@slurm_bp.post("/refresh")
def slurm_refresh():
    # Completed jobs do not need a refresh; this exists so an operator can
    # force a re-parse of a new trace file.
    _cache().clear("slurm:jobs")
    df, hit = _cache().get_or_set("slurm:jobs", _load_jobs, ttl=current_app.config.get("JOBS_TTL_S"))
    return jsonify({"n_jobs": int(df.height), "cached": hit, "refreshed": True})


# ---------------------------------------------------------------------------
# Data explorer
# ---------------------------------------------------------------------------
@explorer_bp.get("/preview")
def explorer_preview():
    user_path = request.args.get("path") or ""
    roots = current_app.config.get("ALLOWED_DATA_ROOTS") or []
    try:
        safe = confine_path(user_path, roots, must_exist=True, must_be_file=True)
    except PathNotAllowed as exc:
        return jsonify({"error": exc.reason, "path": exc.path}), 403
    except FileNotFoundError as exc:
        return jsonify({"error": "not found", "path": str(exc)}), 404
    except OSError as exc:
        return jsonify({"error": str(exc)}), 403

    n_rows = int(current_app.config.get("PREVIEW_ROWS") or 100)
    n_cols = int(current_app.config.get("PREVIEW_COLS") or 50)
    try:
        preview = preview_file(safe, n_rows=n_rows, n_cols=n_cols)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    preview["unix_readable"] = True
    return jsonify(preview)


# ---------------------------------------------------------------------------
# sbatch / Python template editor
# ---------------------------------------------------------------------------
@sbatch_bp.post("/render")
def sbatch_render():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "JSON body required"}), 400
    try:
        fields, script = render_sbatch(payload)
    except ValidationError as exc:
        return jsonify({"error": exc.message, "field": exc.field, "value": _json_safe(exc.value)}), 400
    except Exception as exc:  # Jinja2 StrictUndefined etc.
        return jsonify({"error": str(exc), "field": "template"}), 400

    # Numeric fields must appear as numbers in the rendered script, not strings
    # that could have been concatenated with shell metacharacters.
    assert isinstance(fields["cpus_per_task"], int)
    assert f"--cpus-per-task={fields['cpus_per_task']}" in script
    assert f"--mem={fields['mem_gb']}G" in script
    return jsonify({"ok": True, "fields": fields, "script": script})


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        return [ _json_safe(v) for v in list(value)[:20] ]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in list(value.items())[:20]}
    return str(value)
