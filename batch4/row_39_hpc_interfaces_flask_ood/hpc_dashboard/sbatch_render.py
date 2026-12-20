"""Jinja2 renderer for sbatch bash scripts and Python job scripts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from hpc_dashboard.security import validate_sbatch_fields

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

_ENV = Environment(
    loader=FileSystemLoader(str(TEMPLATE_DIR)),
    autoescape=select_autoescape(default_for_string=False, default=False),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_sbatch(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    fields = validate_sbatch_fields(payload)
    tmpl = _ENV.get_template(fields["template"])
    script = tmpl.render(**fields)
    return fields, script
