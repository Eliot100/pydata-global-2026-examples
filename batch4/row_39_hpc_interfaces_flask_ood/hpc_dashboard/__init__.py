"""HPC dashboard Flask app — Open OnDemand style blueprints.

Blueprints
----------
modules   Lmod spiderT.lua cache (search + copyable `module load`)
conda     conda env inventory (history / prefix)
git       project health / git freshness (1 h TTL)
slurm     job history from an SWF trace (completed jobs cached forever)
explorer  Polars lazy 100×50 preview with Unix path confinement
sbatch    Jinja2 sbatch / Python script renderer with numeric validation
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify

from hpc_dashboard.cache import TTLCache

DATA_DEFAULT = Path("/workspace/pydata-hackathon/data")
HERE = Path(__file__).resolve().parent


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder=str(HERE / "templates"))
    app.config.from_mapping(
        SECRET_KEY="hpc-dashboard-dev",
        SPIDER_LUA=None,
        SWF_PATH=None,
        ALLOWED_DATA_ROOTS=[str(DATA_DEFAULT)],
        CONDA_ENVS=[],
        GIT_PROJECTS=[],
        GIT_TTL_S=3600.0,
        MODULES_TTL_S=None,  # spider cache is stable; manual refresh only
        JOBS_TTL_S=None,  # completed jobs never change
        PREVIEW_ROWS=100,
        PREVIEW_COLS=50,
    )
    if config:
        app.config.update(config)

    app.extensions["hpc_cache"] = TTLCache()

    from hpc_dashboard.blueprints import (
        conda_bp,
        explorer_bp,
        git_bp,
        modules_bp,
        sbatch_bp,
        slurm_bp,
    )

    app.register_blueprint(modules_bp, url_prefix="/modules")
    app.register_blueprint(conda_bp, url_prefix="/conda")
    app.register_blueprint(git_bp, url_prefix="/git")
    app.register_blueprint(slurm_bp, url_prefix="/slurm")
    app.register_blueprint(explorer_bp, url_prefix="/explorer")
    app.register_blueprint(sbatch_bp, url_prefix="/sbatch")

    @app.get("/")
    def index():
        return jsonify(
            {
                "app": "hpc-dashboard",
                "python": sys.executable,
                "version": sys.version.split()[0],
                "blueprints": ["modules", "conda", "git", "slurm", "explorer", "sbatch"],
                "passenger_wsgi": True,
            }
        )

    @app.get("/health")
    def health():
        cache = app.extensions["hpc_cache"]
        return jsonify(
            {
                "ok": True,
                "python": sys.executable,
                "path_head": os.environ.get("PATH", "").split(os.pathsep)[:3],
                "cache": cache.stats(),
            }
        )

    @app.errorhandler(400)
    def _400(err):
        return jsonify(error=str(err)), 400

    @app.errorhandler(403)
    def _403(err):
        return jsonify(error=str(err)), 403

    @app.errorhandler(404)
    def _404(err):
        return jsonify(error=str(err)), 404

    return app
