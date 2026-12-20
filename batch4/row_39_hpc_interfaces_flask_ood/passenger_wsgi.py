"""Open OnDemand Passenger WSGI entry point.

If this file is missing, the portal will not boot the app. The
interpreter and PATH must match the Python that has Flask / Jinja2 /
Polars installed — OOD's wrapper has changed across versions, and
booting the system Python is a common failure mode.

This box has no Passenger daemon. The file is a real, importable WSGI
module: `application` is the Flask WSGI callable. Set OOD_SKIP_REEXEC=1
to import it from tests without os.execl.
"""
from __future__ import annotations

import os
import sys

APP_ROOT = os.path.dirname(os.path.abspath(__file__))

_CANDIDATES = [
    os.environ.get("OOD_PYTHON"),
    os.path.join(APP_ROOT, ".venv", "bin", "python"),
    "/workspace/pydata-hackathon/.venv/bin/python",
]
INTERP = next((p for p in _CANDIDATES if p and os.path.isfile(p)), sys.executable)


def _same_interp(a: str, b: str) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except OSError:
        return a == b


def _ensure_interp_on_path(interp: str) -> None:
    interp_dir = os.path.dirname(os.path.realpath(interp)) if os.path.isfile(interp) else os.path.dirname(interp)
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if interp_dir and interp_dir not in path_parts:
        os.environ["PATH"] = interp_dir + os.pathsep + os.environ.get("PATH", "")


# Re-exec into the OOD / venv interpreter so Passenger does not boot a
# system Python that is missing Flask (or is the wrong major version).
if os.environ.get("OOD_SKIP_REEXEC") != "1" and not _same_interp(sys.executable, INTERP):
    if not os.path.isfile(INTERP):
        raise RuntimeError(
            f"Open OnDemand Python interpreter not found: {INTERP!r}. "
            "Set OOD_PYTHON to a 3.10+ interpreter with Flask installed."
        )
    _ensure_interp_on_path(INTERP)
    os.execl(INTERP, INTERP, *sys.argv)

_ensure_interp_on_path(sys.executable)

if sys.version_info < (3, 10):
    raise RuntimeError(
        f"Open OnDemand Flask apps need Python >= 3.10; got {sys.version}. "
        "Fix INTERP in passenger_wsgi.py / OOD_PYTHON."
    )

if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from hpc_dashboard import create_app  # noqa: E402

application = create_app()
