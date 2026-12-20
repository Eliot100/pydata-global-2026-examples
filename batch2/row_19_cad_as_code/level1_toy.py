#!/usr/bin/env python3
"""Level 1 — CAD as code: parametric plate from Takeo Shibata's talk.

Talk: Takeo Shibata, "CAD as Code — Reproducible Parametric 3D Design with Python"
(PyData Global 2026). https://www.youtube.com/watch?v=aytH6uxYiG0

The talk's toy part, captured as one Python function:

  1. Box 90 mm × 115 mm × 20 mm
  2. 8 mm fillets on the four vertical (thickness) edges
  3. Four 5 mm blind holes, 10 mm deep, one near each corner

Change thickness (3 → 5 mm) or hole depth by editing one parameter and
rerun. Same parameters produce an identical STEP hash (CAD-as-code
reproducibility). A simulated GUI miss-click (one hole offset 0.5 mm)
does not.

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

_GMSH_LIB = (
    "/workspace/pydata-hackathon/.venv/local_libs/usr/lib/x86_64-linux-gnu"
)


def _ensure_gmsh_libs() -> None:
    """gmsh needs libGLU.so.1, which is not on the default linker path."""
    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in current.split(":") if p]
    if parts[:1] != [_GMSH_LIB]:
        os.environ["LD_LIBRARY_PATH"] = (
            _GMSH_LIB + ((":" + current) if current else "")
        )
        os.execv(sys.executable, [sys.executable, *sys.argv])


_ensure_gmsh_libs()

from build123d import (  # noqa: E402
    Axis,
    Box,
    BuildPart,
    Hole,
    Locations,
    export_step,
    export_stl,
    fillet,
)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

STEEL_RHO = 7850.0  # kg / m^3  (S235 / S355 structural steel)


@dataclass(frozen=True)
class PlateParams:
    """Talk toy: 90 × 115 × 20 mm plate, 8 mm fillets, four 5 mm holes."""

    width: float = 90.0
    length: float = 115.0
    thickness: float = 20.0
    fillet_r: float = 8.0
    hole_d: float = 5.0
    hole_depth: float = 10.0
    hole_inset: float = 12.0  # centre of each hole from the two nearest edges


def analytical_volume(p: PlateParams) -> float:
    """Box minus four quarter-circle fillet leftovers minus four blind holes."""
    box = p.width * p.length * p.thickness
    fillet_cut = 4.0 * (1.0 - math.pi / 4.0) * p.fillet_r**2 * p.thickness
    depth = min(p.hole_depth, p.thickness)
    holes = 4.0 * math.pi * (p.hole_d / 2.0) ** 2 * depth
    return box - fillet_cut - holes


def make_plate(p: PlateParams, hole_dx: float = 0.0) -> object:
    """Build the filleted plate. hole_dx shifts one hole (simulated GUI miss)."""
    with BuildPart() as part:
        Box(p.width, p.length, p.thickness)
        fillet(part.edges().filter_by(Axis.Z), radius=p.fillet_r)
        z_top = p.thickness / 2.0
        xs = p.width / 2.0 - p.hole_inset
        ys = p.length / 2.0 - p.hole_inset
        centres = [
            (xs + hole_dx, ys, z_top),
            (xs, -ys, z_top),
            (-xs, ys, z_top),
            (-xs, -ys, z_top),
        ]
        for loc in centres:
            with Locations(loc):
                Hole(radius=p.hole_d / 2.0, depth=min(p.hole_depth, p.thickness))
    return part.part


def sha256_file(path: Path) -> str:
    """SHA-256 of a STEP file with the HEADER timestamp stripped.

    Open CASCADE writes FILE_NAME(..., 'YYYY-MM-DDThh:mm:ss', ...). Hashing
    the raw bytes would make two identical solids look different across runs.
    The DATA section is the geometry.
    """
    text = path.read_text(errors="replace")
    cut = text.find("DATA;")
    payload = text[cut:] if cut >= 0 else text
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mesh_volume_tets(step_path: Path, lc: float = 10.0) -> tuple[int, int]:
    """Mesh the STEP with gmsh; return (n_tets, n_nodes)."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("plate")
        gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc * 0.4)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)
        gmsh.model.mesh.generate(3)
        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
        n_tets = 0
        for et, en in zip(elem_types, elem_node_tags):
            if int(et) == 4:
                n_tets = len(en) // 4
        n_nodes = len(gmsh.model.mesh.getNodes()[0])
        return n_tets, n_nodes
    finally:
        gmsh.finalize()


def main() -> None:
    t0 = time.perf_counter()
    p = PlateParams()

    solid = make_plate(p)
    vol = float(solid.volume)
    expected = analytical_volume(p)
    rel_err = abs(vol - expected) / expected
    mass_kg = vol * 1e-9 * STEEL_RHO

    step_path = ART / "plate_90x115x20.step"
    stl_path = ART / "plate_90x115x20.stl"
    export_step(solid, str(step_path))
    export_stl(solid, str(stl_path))
    assert step_path.stat().st_size > 1000, "STEP export too small"
    assert stl_path.stat().st_size > 1000, "STL export too small"
    digest = sha256_file(step_path)

    # Reproducibility: rebuild from the same parameters → identical STEP hash.
    solid_b = make_plate(p)
    step_b = ART / "plate_90x115x20_rerun.step"
    export_step(solid_b, str(step_b))
    digest_b = sha256_file(step_b)
    hash_match = digest == digest_b
    vol_match = abs(float(solid_b.volume) - vol) < 1e-9

    # Simulated GUI edit: operator drags one hole 0.5 mm off the snap.
    solid_gui = make_plate(p, hole_dx=0.5)
    step_gui = ART / "plate_gui_miss.step"
    export_step(solid_gui, str(step_gui))
    digest_gui = sha256_file(step_gui)
    gui_hash_match = digest_gui == digest

    # One-parameter regenerations (the talk's 3 mm → 5 mm thickness change).
    thickness_sweep = []
    for t_mm in (3.0, 5.0, 10.0, 20.0):
        pt = PlateParams(thickness=t_mm, hole_depth=min(10.0, t_mm))
        s = make_plate(pt)
        thickness_sweep.append(
            {
                "thickness_mm": t_mm,
                "hole_depth_mm": pt.hole_depth,
                "volume_mm3": round(float(s.volume), 3),
                "mass_kg": round(float(s.volume) * 1e-9 * STEEL_RHO, 6),
                "analytical_mm3": round(analytical_volume(pt), 3),
            }
        )

    hole_sweep = []
    for depth in (5.0, 10.0, 15.0, 20.0):
        pd_ = PlateParams(hole_depth=depth)
        s = make_plate(pd_)
        hole_sweep.append(
            {
                "hole_depth_mm": depth,
                "volume_mm3": round(float(s.volume), 3),
                "mass_kg": round(float(s.volume) * 1e-9 * STEEL_RHO, 6),
            }
        )

    n_tets, n_nodes = mesh_volume_tets(step_path, lc=10.0)

    vol_3 = next(r["volume_mm3"] for r in thickness_sweep if r["thickness_mm"] == 3.0)
    vol_5 = next(r["volume_mm3"] for r in thickness_sweep if r["thickness_mm"] == 5.0)

    runtime_s = time.perf_counter() - t0
    summary = {
        "talk": "Takeo Shibata — CAD as Code — PyData Global 2026",
        "video": "https://www.youtube.com/watch?v=aytH6uxYiG0",
        "library": "build123d 0.15.0",
        "params_mm": asdict(p),
        "volume_mm3": round(vol, 6),
        "analytical_volume_mm3": round(expected, 6),
        "volume_rel_err": round(rel_err, 12),
        "mass_kg_steel_7850": round(mass_kg, 8),
        "step_path": str(step_path.name),
        "stl_path": str(stl_path.name),
        "step_bytes": step_path.stat().st_size,
        "stl_bytes": stl_path.stat().st_size,
        "step_sha256": digest,
        "rerun_sha256": digest_b,
        "reproducible_hash_match": hash_match,
        "reproducible_volume_match": vol_match,
        "gui_miss_sha256": digest_gui,
        "gui_miss_hash_match": gui_hash_match,
        "gui_miss_volume_mm3": round(float(solid_gui.volume), 6),
        "thickness_3_to_5_mm": {
            "volume_3mm": vol_3,
            "volume_5mm": vol_5,
            "ratio_5_over_3": round(vol_5 / vol_3, 6),
        },
        "thickness_sweep": thickness_sweep,
        "hole_depth_sweep": hole_sweep,
        "gmsh": {"n_tets": int(n_tets), "n_nodes": int(n_nodes), "lc_mm": 10.0},
        "runtime_s": round(runtime_s, 3),
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")

    # --- asserts (publication-quality toy must actually be right) ---
    assert rel_err < 1e-6, f"CAD volume drifted from closed-form: {rel_err}"
    assert hash_match and vol_match, "same parameters did not reproduce the STEP"
    assert not gui_hash_match, "GUI miss should change the STEP hash"
    assert vol_5 > vol_3, "5 mm plate must out-volume the 3 mm plate"
    assert abs((vol_5 / vol_3) - (5.0 / 3.0)) < 0.02, "thickness should scale volume"
    assert n_tets > 200, "gmsh produced an empty mesh"
    assert runtime_s < 30.0, f"level1 too slow: {runtime_s:.1f}s"

    print("level1_toy.py OK")
    print(f"  volume = {vol:.3f} mm^3  (analytical {expected:.3f}, err {rel_err:.2e})")
    print(f"  mass   = {mass_kg*1e3:.2f} g  (steel 7850 kg/m^3)")
    print(f"  STEP sha256 = {digest[:16]}…  rerun match={hash_match}")
    print(f"  GUI-miss hash match = {gui_hash_match}  (want False)")
    print(f"  thickness 3→5 mm volume {vol_3:.1f} → {vol_5:.1f} mm^3")
    print(f"  gmsh tets={n_tets} nodes={n_nodes}")
    print(f"  wrote {out}  runtime={runtime_s:.2f}s")


if __name__ == "__main__":
    main()
