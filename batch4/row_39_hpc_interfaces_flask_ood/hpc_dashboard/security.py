"""Path confinement and sbatch field validation.

The talk: the dashboard still follows Unix permissions, and the
template editor should type-check numeric fields such as cpus-per-task
so users cannot put improper text (or shell metacharacters) in the
wrong fields.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable


class PathNotAllowed(PermissionError):
    def __init__(self, path: str, reason: str) -> None:
        super().__init__(reason)
        self.path = path
        self.reason = reason


class ValidationError(ValueError):
    def __init__(self, field: str, message: str, value: Any = None) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message
        self.value = value


_SHELL_META = re.compile(r"[;&|`$<>(){}\\!\n\r\t]|\$\(|`")
_JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_TIME_RE = re.compile(r"^(?:(\d+)-)?(\d{1,2}):([0-5]\d):([0-5]\d)$")
_MODULE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+/-]*$")
_ALLOWED_PARTITIONS = ("express", "high", "normal", "low", "standby", "interactive")


def has_dotdot(user_path: str) -> bool:
    # Reject both POSIX and Windows separators before resolve().
    raw = str(user_path).replace("\\", "/")
    return any(part == ".." for part in Path(raw).parts) or "/../" in f"/{raw}/" or raw.startswith("../")


def confine_path(
    user_path: str,
    allowed_roots: Iterable[str | Path],
    *,
    must_exist: bool = True,
    must_be_file: bool = True,
) -> Path:
    if user_path is None or str(user_path).strip() == "":
        raise PathNotAllowed(str(user_path), "empty path")
    raw = str(user_path)
    if "\x00" in raw:
        raise PathNotAllowed(raw, "NUL byte in path")
    if has_dotdot(raw):
        raise PathNotAllowed(raw, "path traversal ('..') is not allowed")

    candidate = Path(raw)
    if not candidate.is_absolute():
        # Relative paths must still land inside an allowed root after resolve.
        candidate = Path.cwd() / candidate

    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise PathNotAllowed(raw, f"cannot resolve path: {exc}") from exc

    roots = [Path(r).resolve(strict=False) for r in allowed_roots]
    if not roots:
        raise PathNotAllowed(raw, "no allowed data roots configured")
    if not any(_is_relative_to(resolved, root) for root in roots):
        raise PathNotAllowed(raw, "path is outside configured data roots")

    if must_exist and not resolved.exists():
        raise FileNotFoundError(str(resolved))
    if must_exist and must_be_file and not resolved.is_file():
        raise PathNotAllowed(raw, "not a regular file")
    if must_exist and not os.access(resolved, os.R_OK):
        raise PathNotAllowed(raw, "unix permissions deny read")
    return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _as_int(field: str, value: Any, *, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValidationError(field, "must be an integer", value)
    if isinstance(value, str):
        if _SHELL_META.search(value) or not re.fullmatch(r"[+-]?\d+", value.strip()):
            raise ValidationError(field, "must be an integer (no shell metacharacters)", value)
        try:
            value = int(value.strip())
        except ValueError as exc:
            raise ValidationError(field, "must be an integer", value) from exc
    if isinstance(value, float):
        if not value.is_integer():
            raise ValidationError(field, "must be an integer", value)
        value = int(value)
    if value < lo or value > hi:
        raise ValidationError(field, f"must be between {lo} and {hi}", value)
    return int(value)


def _as_str(field: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValidationError(field, "must be a string", value)
    return value


def validate_sbatch_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Strict schema for the Jinja2 sbatch / Python-script renderer.

    Numeric fields (cpus_per_task, mem_gb, nodes, ntasks) must be numbers.
    Names, modules, partitions, and output paths cannot carry shell
    metacharacters or path traversal.
    """
    if not isinstance(payload, dict):
        raise ValidationError("body", "JSON object required", payload)

    extra = set(payload) - {
        "job_name",
        "cpus_per_task",
        "mem_gb",
        "time",
        "partition",
        "output",
        "module",
        "body",
        "nodes",
        "ntasks",
        "template",
    }
    if extra:
        raise ValidationError("body", f"unexpected fields: {sorted(extra)}", extra)

    job_name = _as_str("job_name", payload.get("job_name", "job"))
    if _SHELL_META.search(job_name) or not _JOB_NAME_RE.fullmatch(job_name):
        raise ValidationError(
            "job_name",
            "must match [A-Za-z0-9][A-Za-z0-9._-]* (no shell metacharacters)",
            job_name,
        )

    cpus = _as_int("cpus_per_task", payload.get("cpus_per_task", 1), lo=1, hi=128)
    mem_gb = _as_int("mem_gb", payload.get("mem_gb", 4), lo=1, hi=1024)
    nodes = _as_int("nodes", payload.get("nodes", 1), lo=1, hi=128)
    ntasks = _as_int("ntasks", payload.get("ntasks", 1), lo=1, hi=1024)

    time_s = _as_str("time", payload.get("time", "01:00:00"))
    m = _TIME_RE.fullmatch(time_s)
    if not m:
        raise ValidationError("time", "must be HH:MM:SS or D-HH:MM:SS", time_s)
    hh = int(m.group(2))
    if hh > 23 and m.group(1) is None:
        # bare HH:MM:SS with hour > 23 is a common injection/typo; SLURM
        # actually allows hours > 23, but we cap at 23 unless days are set
        # so "99:99:99" is rejected via the minutes/seconds class, and
        # "99:00:00" is rejected here.
        raise ValidationError("time", "hours must be 00-23 unless D-HH:MM:SS is used", time_s)

    partition = _as_str("partition", payload.get("partition", "normal"))
    if partition not in _ALLOWED_PARTITIONS:
        raise ValidationError(
            "partition",
            f"must be one of {list(_ALLOWED_PARTITIONS)}",
            partition,
        )

    output = payload.get("output", f"{job_name}-%j.out")
    output = _as_str("output", output)
    if has_dotdot(output) or output.startswith("/") or _SHELL_META.search(output):
        raise ValidationError("output", "must be a relative filename without traversal or metacharacters", output)
    if not re.fullmatch(r"[A-Za-z0-9._%+-]+", Path(output).name):
        raise ValidationError("output", "invalid output filename", output)

    module = payload.get("module") or ""
    if module:
        module = _as_str("module", module)
        if _SHELL_META.search(module) or not _MODULE_RE.fullmatch(module):
            raise ValidationError("module", "invalid module name", module)

    body = payload.get("body") or "echo start\n"
    body = _as_str("body", body)
    if len(body) > 8000:
        raise ValidationError("body", "script body too large", len(body))
    # Block obvious template / command injection in the free-text body.
    if "{{" in body or "{%" in body or "}}" in body:
        raise ValidationError("body", "Jinja2 delimiters are not allowed in the script body", body)
    if re.search(r"rm\s+-rf\s+/", body) or "/etc/passwd" in body or "/etc/shadow" in body:
        raise ValidationError("body", "refusing destructive or sensitive paths in script body", body)

    template = payload.get("template") or "sbatch.sh.j2"
    template = _as_str("template", template)
    if template not in {"sbatch.sh.j2", "python_job.py.j2"}:
        raise ValidationError("template", "unknown template", template)
    if has_dotdot(template):
        raise ValidationError("template", "path traversal", template)

    return {
        "job_name": job_name,
        "cpus_per_task": cpus,
        "mem_gb": mem_gb,
        "nodes": nodes,
        "ntasks": ntasks,
        "time": time_s,
        "partition": partition,
        "output": output,
        "module": module,
        "body": body,
        "template": template,
    }
