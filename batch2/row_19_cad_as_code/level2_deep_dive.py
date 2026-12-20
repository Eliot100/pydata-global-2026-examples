#!/usr/bin/env python3
"""Level 2 — real EN 10365 beams: CAD family, gmsh, scikit-fem vs beam theory.

Talk: Takeo Shibata, "CAD as Code — Reproducible Parametric 3D Design with Python"
(PyData Global 2026). https://www.youtube.com/watch?v=aytH6uxYiG0

Real open-source data
  ArcelorMittal hot-rolled section table (IPE / HEA / HEB / HEM / UB / UC),
  dimensions to EN 10365, properties from the mill catalogue. Cached at
  /workspace/pydata-hackathon/data/row19_steel_sections.csv from
  https://gist.github.com/PedroBiel/980d8bc914d8abffca6d

Pipeline (all Python)
  1. Build a family of real IPE cantilevers in build123d from table (h, b, tw, tf).
  2. Mesh with gmsh, modal + static solve with scikit-fem (quadratic tets).
  3. Compare FEM f1 to Euler-Bernoulli cantilever
       f1 = (β² / 2π) √(E I / (ρ A L⁴)),   βL = 1.8751
     using the table's published I and A.
  4. Add a triangular reinforcing rib; measure frequency rise, tip-deflection
     drop, and the talk's ~154× resonance-amplification analogue
     (1 N drive at the unreinforced first mode).

Honest labels: CAD I-sections omit the mill root radius (table I includes it);
FEM is 3D linear elasticity (shear + Poisson), theory is Euler-Bernoulli;
the FRF uses modal superposition with a stated damping ratio, not a full
direct-frequency 3D sweep. The talk's 154× was an engine-mount bracket at
~1514 Hz; we compute the same analogue on a real IPE 80.

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

_GMSH_LIB = (
    "/workspace/pydata-hackathon/.venv/local_libs/usr/lib/x86_64-linux-gnu"
)


def _ensure_gmsh_libs() -> None:
    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in current.split(":") if p]
    if parts[:1] != [_GMSH_LIB]:
        os.environ["LD_LIBRARY_PATH"] = (
            _GMSH_LIB + ((":" + current) if current else "")
        )
        os.execv(sys.executable, [sys.executable, *sys.argv])


_ensure_gmsh_libs()

import gmsh  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from build123d import (  # noqa: E402
    Box,
    BuildLine,
    BuildPart,
    BuildSketch,
    Locations,
    Plane,
    Polyline,
    extrude,
    export_step,
    make_face,
)
from skfem import (  # noqa: E402
    Basis,
    BilinearForm,
    ElementTetP2,
    ElementVector,
    MeshTet,
    asm,
    condense,
    solve,
    solver_eigen_scipy_sym,
)
from skfem.helpers import dot  # noqa: E402
from skfem.models.elasticity import lame_parameters, linear_elasticity  # noqa: E402

from level1_toy import PlateParams, analytical_volume, make_plate  # noqa: E402

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row19_steel_sections.csv")
SOURCE_URL = (
    "https://gist.githubusercontent.com/PedroBiel/980d8bc914d8abffca6d/"
    "raw/686b55817d932167c852c26fb113338290301d70/sections_ArcelorMittal.csv"
)
GIST_PAGE = "https://gist.github.com/PedroBiel/980d8bc914d8abffca6d"

E_PA = 210.0e9
NU = 0.30
RHO = 7850.0
BETA_L = 1.8751040683510727  # first root of cos βL cosh βL = −1
L_MM = 400.0
L_M = L_MM / 1000.0
ZETA = 0.00325  # 0.325 % — Q = 1/(2ζ) ≈ 154, the talk's amplification figure
N_MODES = 6
F_DRIVE_N = 1.0
KEEP_SERIES = {"IPE", "HEA", "HEB", "HEM", "UB", "UC"}
IPE_FEM = ("IPE 80", "IPE 100", "IPE 120")
RIB_HOST = "IPE 80"

PAL = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "gold": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "ink": "#222222",
    "muted": "#5B6168",
    "fill": "#F4F7FB",
    "grid": "#D9E2EC",
}


def f1_euler_bernoulli(I_m4: float, A_m2: float, L_m: float) -> float:
    """Cantilever first frequency (Hz), Euler-Bernoulli, βL = 1.8751."""
    return (BETA_L**2 / (2.0 * math.pi)) * math.sqrt(
        E_PA * I_m4 / (RHO * A_m2 * L_m**4)
    )


def download_table(path: Path) -> None:
    """Fetch the public ArcelorMittal / EN 10365 table and cache a clean CSV."""
    raw = urllib.request.urlopen(SOURCE_URL, timeout=30).read().decode(
        "utf-8", errors="replace"
    )
    rows: list[dict[str, object]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = [c.strip() for c in line.split(",")]
        if len(p) < 23 or p[0] not in KEEP_SERIES:
            continue
        try:
            h, b, tw, tf, r = (float(p[i]) for i in (3, 4, 5, 6, 7))
            A, Iy, Wely, Iz, Welz = (float(p[i]) for i in (8, 16, 17, 21, 22))
            g = float(p[2])
        except ValueError:
            continue
        rows.append(
            {
                "designation": f"{p[0]} {p[1]}",
                "series": p[0],
                "nominal": p[1],
                "h_mm": h,
                "b_mm": b,
                "tw_mm": tw,
                "tf_mm": tf,
                "r_mm": r,
                "A_cm2": A,
                "mass_kg_m": round(A * 0.785, 3),
                "Iy_cm4": Iy,
                "Wely_cm3": Wely,
                "Iz_cm4": Iz,
                "Welz_cm3": Welz,
                "g_kN_m": g,
            }
        )
    if len(rows) < 80:
        raise RuntimeError(f"parsed only {len(rows)} steel sections from {SOURCE_URL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        fh.write("# European structural steel sections (IPE/HEA/HEB/HEM/UB/UC)\n")
        fh.write("# Dimensions: EN 10365. Properties: ArcelorMittal catalogue.\n")
        fh.write(f"# Source URL: {SOURCE_URL}\n")
        fh.write(f"# gist: {GIST_PAGE}\n")
        fh.write("# Units: mm, cm2, kg/m, cm4, cm3.\n")
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_table(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        download_table(path)
    rows: list[dict[str, object]] = []
    with path.open() as fh:
        reader = csv.DictReader(
            (ln for ln in fh if not ln.startswith("#"))
        )
        for r in reader:
            rows.append(
                {
                    **r,
                    **{
                        k: float(r[k])
                        for k in (
                            "h_mm",
                            "b_mm",
                            "tw_mm",
                            "tf_mm",
                            "r_mm",
                            "A_cm2",
                            "mass_kg_m",
                            "Iy_cm4",
                            "Wely_cm3",
                            "Iz_cm4",
                            "Welz_cm3",
                            "g_kN_m",
                        )
                    },
                }
            )
    assert len(rows) >= 80, f"expected a real section table, got {len(rows)}"
    return rows


def standard_ipe(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["series"] == "IPE" and str(r["nominal"]).isdigit():
            out.append(r)
    out.sort(key=lambda r: r["h_mm"])
    return out


def build_i_beam(
    h: float,
    b: float,
    tw: float,
    tf: float,
    length: float,
    rib: bool = False,
    rib_len: float | None = None,
    rib_h: float | None = None,
    rib_th: float | None = None,
) -> object:
    """I-section along +X, height along Y, flange width along Z. mm units.

    Optional full-width triangular haunch on the top flange (talk rib).
    Root mill radius is omitted — table Iy includes it; CAD I is a few % lower.
    """
    rib_len = 0.45 * length if rib_len is None else rib_len
    rib_h = 0.70 * h if rib_h is None else rib_h
    th = b if rib_th is None else rib_th
    with BuildPart() as part:
        with Locations((length / 2.0, 0.0, 0.0)):
            Box(length, h, tw)
            with Locations((0.0, (h - tf) / 2.0, 0.0)):
                Box(length, tf, b)
            with Locations((0.0, -(h - tf) / 2.0, 0.0)):
                Box(length, tf, b)
        if rib:
            with BuildSketch(Plane.XY):
                with BuildLine():
                    Polyline(
                        (0.0, h / 2.0),
                        (rib_len, h / 2.0),
                        (0.0, h / 2.0 + rib_h),
                        close=True,
                    )
                make_face()
            extrude(amount=th / 2.0, both=True)
    return part.part


def mesh_to_skfem(part, lc: float) -> MeshTet:
    """STEP → gmsh tet4 → skfem MeshTet in metres."""
    step = ART / "_tmp_beam.step"
    export_step(part, str(step))
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("beam")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc * 0.35)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)
        gmsh.model.mesh.generate(3)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        tags = np.asarray(tags, dtype=np.int64)
        xyz = np.asarray(coords, dtype=float).reshape(-1, 3)
        inv = np.empty(int(tags.max()) + 1, dtype=np.int64)
        inv[tags] = np.arange(tags.size)
        p = xyz.T.copy() / 1000.0  # mm → m
        tets = None
        elem_types, _, elem_nodes = gmsh.model.mesh.getElements(dim=3)
        for et, en in zip(elem_types, elem_nodes):
            if int(et) == 4:
                conn = np.asarray(en, dtype=np.int64).reshape(-1, 4)
                tets = inv[conn].T.copy()
        if tets is None:
            raise RuntimeError("gmsh produced no tetrahedra")
    finally:
        gmsh.finalize()
    return MeshTet(p, tets)


def assemble_system(mesh: MeshTet):
    ib = Basis(mesh, ElementVector(ElementTetP2()))
    K = asm(linear_elasticity(*lame_parameters(E_PA, NU)), ib)

    @BilinearForm
    def mass(u, v, _w):
        return dot(RHO * u, v)

    M = asm(mass, ib)
    xmin = float(mesh.p[0].min())
    D = ib.get_dofs(lambda x: x[0] <= xmin + 0.002)
    return ib, K, M, D


def modal(ib, K, M, D, k: int = N_MODES):
    evals, evecs = solve(
        *condense(K, M, D=D),
        solver=solver_eigen_scipy_sym(k=k, sigma=0.0),
    )
    freq = np.sqrt(np.clip(np.asarray(evals, dtype=float), 0.0, None)) / (
        2.0 * math.pi
    )
    return freq, np.asarray(evecs, dtype=float)


def classify_modes(ib, evecs) -> list[str]:
    """Label each mode 'weak' (uz) or 'strong' (uy) from RMS nodal amplitude."""
    labels = []
    uy = evecs[ib.nodal_dofs[1], :]
    uz = evecs[ib.nodal_dofs[2], :]
    for i in range(evecs.shape[1]):
        labels.append(
            "strong" if np.sqrt((uy[:, i] ** 2).mean())
            >= np.sqrt((uz[:, i] ** 2).mean())
            else "weak"
        )
    return labels


def tip_node(mesh: MeshTet) -> int:
    """Vertex closest to the free-end centroid (L, 0, 0)."""
    xmax = float(mesh.p[0].max())
    target = np.array([xmax, 0.0, 0.0])
    d2 = ((mesh.p - target[:, None]) ** 2).sum(0)
    return int(np.argmin(d2))


def static_tip(ib, K, D, mesh, component: int, force_n: float) -> float:
    """Distributed nodal force on the tip face, return displacement at tip vertex."""
    xmax = float(mesh.p[0].max())
    tip_verts = np.where(mesh.p[0] >= xmax - 0.004)[0]
    fvec = ib.zeros()
    dofs = ib.nodal_dofs[component, tip_verts]
    fvec[dofs] = force_n / dofs.size
    u = solve(*condense(K, fvec, D=D))
    return float(u[ib.nodal_dofs[component, tip_node(mesh)]])


def tip_load_vector(ib, mesh, component: int, force_n: float) -> np.ndarray:
    xmax = float(mesh.p[0].max())
    tip_verts = np.where(mesh.p[0] >= xmax - 0.004)[0]
    fvec = ib.zeros()
    dofs = ib.nodal_dofs[component, tip_verts]
    fvec[dofs] = force_n / dofs.size
    return fvec


def frf_tip(
    ib,
    mesh,
    evecs: np.ndarray,
    freq_hz: np.ndarray,
    fvec: np.ndarray,
    component: int,
    omega: np.ndarray,
    zeta: float,
) -> np.ndarray:
    """Modal superposition FRF of tip displacement. Eigenvectors are M-orthonormal."""
    tip = tip_node(mesh)
    tip_dof = ib.nodal_dofs[component, tip]
    wn = 2.0 * math.pi * freq_hz
    u = np.zeros_like(omega, dtype=complex)
    for n in range(freq_hz.size):
        phi = evecs[:, n]
        fn = float(phi @ fvec)
        phi_tip = float(phi[tip_dof])
        denom = (wn[n] ** 2 - omega**2) + 2j * zeta * wn[n] * omega
        u += phi_tip * fn / denom
    return u


def analyse_beam(row: dict, lc: float, rib: bool = False) -> dict:
    t0 = time.perf_counter()
    part = build_i_beam(
        row["h_mm"], row["b_mm"], row["tw_mm"], row["tf_mm"], L_MM, rib=rib
    )
    vol_mm3 = float(part.volume)
    tag = row["designation"].replace(" ", "_") + ("_rib" if rib else "")
    export_step(part, str(ART / f"{tag}.step"))
    mesh = mesh_to_skfem(part, lc=lc)
    ib, K, M, D = assemble_system(mesh)
    freq, evecs = modal(ib, K, M, D, k=N_MODES)
    labels = classify_modes(ib, evecs)
    f1_weak_fem = next(
        (float(f) for f, lab in zip(freq, labels) if lab == "weak"), float(freq[0])
    )
    f1_strong_fem = next(
        (float(f) for f, lab in zip(freq, labels) if lab == "strong"), float("nan")
    )
    Iy = row["Iy_cm4"] * 1e-8
    Iz = row["Iz_cm4"] * 1e-8
    A = row["A_cm2"] * 1e-4
    f1_weak_th = f1_euler_bernoulli(Iz, A, L_M)
    f1_strong_th = f1_euler_bernoulli(Iy, A, L_M)
    defl_z = static_tip(ib, K, D, mesh, component=2, force_n=F_DRIVE_N)
    defl_y = static_tip(ib, K, D, mesh, component=1, force_n=200.0)
    defl_y_th = 200.0 * L_M**3 / (3.0 * E_PA * Iy)
    fvec_z = tip_load_vector(ib, mesh, component=2, force_n=F_DRIVE_N)
    return {
        "designation": row["designation"] + (" + rib" if rib else ""),
        "rib": rib,
        "h_mm": row["h_mm"],
        "b_mm": row["b_mm"],
        "tw_mm": row["tw_mm"],
        "tf_mm": row["tf_mm"],
        "A_cm2": row["A_cm2"],
        "Iy_cm4": row["Iy_cm4"],
        "Iz_cm4": row["Iz_cm4"],
        "Wely_cm3": row["Wely_cm3"],
        "mass_kg_m": row["mass_kg_m"],
        "cad_volume_mm3": vol_mm3,
        "table_volume_mm3": row["A_cm2"] * 100.0 * L_MM,  # cm2 * 100 * mm
        "n_tets": int(mesh.t.shape[1]),
        "n_dof": int(ib.N),
        "freq_hz": [round(float(f), 4) for f in freq],
        "mode_labels": labels,
        "f1_weak_fem_hz": f1_weak_fem,
        "f1_strong_fem_hz": f1_strong_fem,
        "f1_weak_theory_hz": f1_weak_th,
        "f1_strong_theory_hz": f1_strong_th,
        "f1_weak_rel_err": (f1_weak_fem - f1_weak_th) / f1_weak_th,
        "f1_strong_rel_err": (f1_strong_fem - f1_strong_th) / f1_strong_th
        if f1_strong_fem == f1_strong_fem
        else float("nan"),
        "tip_defl_z_m_per_N": defl_z,
        "tip_defl_y_200N_m": defl_y,
        "tip_defl_y_200N_theory_m": defl_y_th,
        "runtime_s": time.perf_counter() - t0,
        "_ib": ib,
        "_mesh": mesh,
        "_evecs": evecs,
        "_freq": freq,
        "_fvec_z": fvec_z,
    }


def make_chart(
    family: list[dict],
    fem_rows: list[dict],
    plain: dict,
    ribbed: dict,
    omega: np.ndarray,
    u_plain: np.ndarray,
    u_rib: np.ndarray,
    amp_ratio: float,
    level1: dict,
    path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))
    fig.subplots_adjust(
        left=0.07, right=0.98, top=0.90, bottom=0.08, wspace=0.28, hspace=0.38
    )
    fig.suptitle(
        "CAD as code  ·  parametric steel sections, verified against Euler–Bernoulli",
        fontsize=13.2,
        fontweight="bold",
        color=PAL["ink"],
        y=0.97,
    )

    # ----- A: parametric plate (talk toy) -----
    ax = axes[0, 0]
    sweep = level1["thickness_sweep"]
    t_mm = [r["thickness_mm"] for r in sweep]
    v_mm = [r["volume_mm3"] / 1000.0 for r in sweep]
    ax.plot(
        t_mm,
        v_mm,
        "-o",
        color=PAL["blue"],
        lw=2.2,
        ms=8,
        zorder=3,
        label="build123d volume",
    )
    ax.plot(
        t_mm,
        [
            analytical_volume(PlateParams(thickness=t, hole_depth=min(10.0, t))) / 1000.0
            for t in t_mm
        ],
        "s",
        color=PAL["gold"],
        ms=7,
        zorder=4,
        label="closed-form (box − fillets − holes)",
    )
    ax.axvspan(3, 5, color=PAL["sky"], alpha=0.28, zorder=0, label="talk: 3 → 5 mm")
    v3 = level1["thickness_3_to_5_mm"]["volume_3mm"] / 1000.0
    v5 = level1["thickness_3_to_5_mm"]["volume_5mm"] / 1000.0
    ax.annotate(
        f"3 → 5 mm\n{v3:.1f} → {v5:.1f} cm³",
        xy=(5.0, v5),
        xytext=(7.2, 70),
        fontsize=8.2,
        color=PAL["ink"],
        arrowprops=dict(arrowstyle="->", color=PAL["orange"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PAL["grid"]),
    )
    ax.set_xlabel("thickness  (mm)")
    ax.set_ylabel("volume  (cm³)")
    ax.set_title(
        "A.  90×115 mm plate  —  one parameter, regenerate",
        fontweight="bold",
        loc="left",
        color=PAL["ink"],
        pad=8,
    )
    ax.set_xticks(t_mm)
    ax.set_ylim(0, 230)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax.grid(True, color=PAL["grid"], lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    hash_ok = "identical" if level1["reproducible_hash_match"] else "DIFFERS"
    gui_ok = "DIFFERS" if not level1["gui_miss_hash_match"] else "identical"
    ax.text(
        0.98,
        0.04,
        f"same params → STEP sha256 {hash_ok}\n"
        f"GUI miss-click (+0.5 mm hole) → hash {gui_ok}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PAL["fill"], edgecolor="none"),
    )

    # ----- B: FEM vs Euler-Bernoulli (weak axis only — same scale) -----
    ax = axes[0, 1]
    hs = [r["h_mm"] for r in family]
    f_weak = [
        f1_euler_bernoulli(r["Iz_cm4"] * 1e-8, r["A_cm2"] * 1e-4, L_M) for r in family
    ]
    ax.plot(
        hs,
        f_weak,
        "-",
        color=PAL["blue"],
        lw=2.2,
        label="Euler–Bernoulli  f1  (table Iz, A)",
        zorder=2,
    )
    for r in fem_rows:
        if r["rib"]:
            continue
        ax.scatter(
            [r["h_mm"]],
            [r["f1_weak_fem_hz"]],
            s=90,
            color=PAL["orange"],
            zorder=5,
            label="scikit-fem P2 tets" if r["designation"] == "IPE 80" else None,
        )
        err_pct = 100.0 * r["f1_weak_rel_err"]
        ax.annotate(
            f"{r['designation'].split()[1]}  {err_pct:+.1f} %",
            (r["h_mm"], r["f1_weak_fem_hz"]),
            textcoords="offset points",
            xytext=(8, -12),
            fontsize=8.0,
            color=PAL["ink"],
        )
    ax.set_xlabel("IPE depth h  (mm)    ·    L = 400 mm cantilever, weak axis")
    ax.set_ylabel("first natural frequency  (Hz)")
    ax.set_title(
        "B.  Real IPE family  —  FEM vs Euler–Bernoulli",
        fontweight="bold",
        loc="left",
        color=PAL["ink"],
        pad=8,
    )
    ax.set_xlim(70, 320)
    ax.set_ylim(150, 700)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, color=PAL["grid"], lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    errs = [abs(r["f1_weak_rel_err"]) * 100 for r in fem_rows if not r["rib"]]
    ax.text(
        0.02,
        0.96,
        f"|FEM − EB| / EB  ≤  {max(errs):.1f} %   on IPE 80 / 100 / 120\n"
        "Published I, A (EN 10365 / ArcelorMittal). CAD omits mill root radius.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PAL["fill"], edgecolor="none"),
    )

    # ----- C: rib raises frequencies, cuts tip deflection -----
    ax = axes[1, 0]
    n_show = 5
    x = np.arange(n_show)
    w = 0.36
    bars_p = ax.bar(
        x - w / 2,
        plain["freq_hz"][:n_show],
        w,
        color=PAL["blue"],
        label=f"IPE 80   f1 = {plain['freq_hz'][0]:.0f} Hz",
        zorder=3,
    )
    bars_r = ax.bar(
        x + w / 2,
        ribbed["freq_hz"][:n_show],
        w,
        color=PAL["orange"],
        label=f"IPE 80 + rib   f1 = {ribbed['freq_hz'][0]:.0f} Hz",
        zorder=3,
    )
    for b in list(bars_p) + list(bars_r):
        hbar = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            hbar + 25,
            f"{hbar:.0f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=PAL["muted"],
        )
    ax.set_xticks(x, [f"mode {i+1}" for i in range(n_show)])
    ax.set_ylabel("natural frequency  (Hz)")
    ax.set_title(
        "C.  Reinforcing rib  —  frequencies up, tip drop down",
        fontweight="bold",
        loc="left",
        color=PAL["ink"],
        pad=8,
    )
    ax.set_ylim(0, 1750)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, axis="y", color=PAL["grid"], lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    d_p = abs(plain["tip_defl_z_m_per_N"]) * 1e6
    d_r = abs(ribbed["tip_defl_z_m_per_N"]) * 1e6
    rise = ribbed["freq_hz"][0] / plain["freq_hz"][0]
    ax.text(
        0.98,
        0.97,
        f"f1 rise  ×{rise:.2f}\n"
        f"1 N static tip:  {d_p:.2f} → {d_r:.2f} µm\n"
        f"({100.0 * (1.0 - d_r / d_p):.0f} % less deflection)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAL["fill"], edgecolor="none"),
    )

    # ----- D: resonance amplification analogue -----
    ax = axes[1, 1]
    f_axis = omega / (2.0 * math.pi)
    ax.semilogy(
        f_axis, np.abs(u_plain) * 1e6, color=PAL["blue"], lw=2.0, label="IPE 80"
    )
    ax.semilogy(
        f_axis,
        np.abs(u_rib) * 1e6,
        color=PAL["orange"],
        lw=2.0,
        label="IPE 80 + rib",
    )
    f_drive = plain["freq_hz"][0]
    ax.axvline(f_drive, color=PAL["purple"], ls=":", lw=1.3, zorder=2)
    ax.set_xlabel("drive frequency  (Hz)    ·    1 N at the free end, weak axis")
    ax.set_ylabel("|tip displacement|  (µm / N)")
    ax.set_title(
        f"D.  Resonance analogue  —  {amp_ratio:.0f}× at unreinforced f1",
        fontweight="bold",
        loc="left",
        color=PAL["ink"],
        pad=8,
    )
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, which="both", color=PAL["grid"], lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(40, 900)
    ax.set_ylim(3e-3, 400)
    i_drive = int(np.argmin(np.abs(f_axis - f_drive)))
    y_drive = float(np.abs(u_plain[i_drive]) * 1e6)
    q_ann = 1.0 / (2.0 * ZETA)
    ax.annotate(
        f"1 N drive at f1,plain = {f_drive:.0f} Hz\n"
        f"|u_plain| / |u_rib| = {amp_ratio:.1f}×\n"
        f"ζ = {ZETA:.4f}   (Q ≈ {q_ann:.0f})",
        xy=(f_drive, y_drive),
        xytext=(360, 80),
        fontsize=8.0,
        color=PAL["ink"],
        arrowprops=dict(arrowstyle="->", color=PAL["purple"], lw=1.15),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=PAL["grid"]),
    )
    ax.text(
        0.98,
        0.04,
        "First 6 3D modes, modal superposition. Talk ~154× was an\n"
        "engine-mount bracket at ~1514 Hz (same 1 N protocol).",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=PAL["muted"],
    )

    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    rows = load_table(DATA)
    family = standard_ipe(rows)
    assert len(family) >= 10, family
    by_name = {r["designation"]: r for r in rows}
    for name in IPE_FEM:
        assert name in by_name, f"missing {name} in {DATA}"

    # Spot-check published IPE 300 / HEA 200 against the mill table.
    ipe300 = by_name["IPE 300"]
    hea200 = by_name["HEA 200"]
    assert abs(ipe300["h_mm"] - 300) < 0.1 and abs(ipe300["Iy_cm4"] - 8356) < 5
    assert abs(hea200["h_mm"] - 190) < 0.1 and abs(hea200["Iy_cm4"] - 3692) < 5
    # W_el,y = Iy / (h/2)  (h mm → cm = /10, so h/20)
    for r in family:
        pred = r["Iy_cm4"] / (r["h_mm"] / 20.0)
        rel = abs(pred - r["Wely_cm3"]) / r["Wely_cm3"]
        assert rel < 0.03, (r["designation"], rel)

    fem_rows = []
    lc_map = {"IPE 80": 12.0, "IPE 100": 13.0, "IPE 120": 14.0}
    for name in IPE_FEM:
        print(f"  FEM {name} …", flush=True)
        fem_rows.append(analyse_beam(by_name[name], lc=lc_map[name], rib=False))
        r = fem_rows[-1]
        print(
            f"    f1 weak FEM {r['f1_weak_fem_hz']:.1f} Hz  "
            f"EB {r['f1_weak_theory_hz']:.1f} Hz  "
            f"err {100*r['f1_weak_rel_err']:+.1f}%  "
            f"tets={r['n_tets']} dof={r['n_dof']}  {r['runtime_s']:.1f}s",
            flush=True,
        )

    print(f"  FEM {RIB_HOST} + rib …", flush=True)
    ribbed = analyse_beam(by_name[RIB_HOST], lc=lc_map[RIB_HOST], rib=True)
    print(
        f"    f1 {ribbed['freq_hz'][0]:.1f} Hz  "
        f"tets={ribbed['n_tets']}  {ribbed['runtime_s']:.1f}s",
        flush=True,
    )
    plain = next(r for r in fem_rows if r["designation"] == RIB_HOST)

    # FRF at 1 N, weak axis, first 6 modes. Cluster points on every
    # eigenfrequency so the resonance peak is not skipped by the grid
    # (a 5 Hz miss drops |H| from Q≈154 down to ~20).
    f1p = float(plain["freq_hz"][0])
    f_max = max(plain["freq_hz"][4], ribbed["freq_hz"][4]) * 1.20
    base = np.linspace(20.0, f_max, 180)
    peaks = np.concatenate(
        [np.asarray(plain["freq_hz"][:6]), np.asarray(ribbed["freq_hz"][:6])]
    )
    cluster = np.concatenate(
        [p * np.linspace(0.985, 1.015, 31) for p in peaks]
    )
    f_axis = np.unique(np.sort(np.concatenate([base, peaks, cluster, [f1p]])))
    omega = 2.0 * math.pi * f_axis
    u_plain = frf_tip(
        plain["_ib"],
        plain["_mesh"],
        plain["_evecs"],
        plain["_freq"],
        plain["_fvec_z"],
        2,
        omega,
        ZETA,
    )
    u_rib = frf_tip(
        ribbed["_ib"],
        ribbed["_mesh"],
        ribbed["_evecs"],
        ribbed["_freq"],
        ribbed["_fvec_z"],
        2,
        omega,
        ZETA,
    )
    idx = int(np.argmin(np.abs(f_axis - f1p)))
    amp_ratio = float(np.abs(u_plain[idx]) / np.abs(u_rib[idx]))
    q_factor = 1.0 / (2.0 * ZETA)

    # Level 1 numbers for panel A (recompute if JSON missing).
    l1_path = ART / "level1_summary.json"
    if l1_path.exists():
        level1 = json.loads(l1_path.read_text())
    else:
        level1 = {
            "thickness_sweep": [],
            "thickness_3_to_5_mm": {},
            "reproducible_hash_match": True,
            "gui_miss_hash_match": False,
        }
        for t_mm in (3.0, 5.0, 10.0, 20.0):
            pt = PlateParams(thickness=t_mm, hole_depth=min(10.0, t_mm))
            s = make_plate(pt)
            level1["thickness_sweep"].append(
                {"thickness_mm": t_mm, "volume_mm3": float(s.volume)}
            )
        v3 = next(r["volume_mm3"] for r in level1["thickness_sweep"] if r["thickness_mm"] == 3)
        v5 = next(r["volume_mm3"] for r in level1["thickness_sweep"] if r["thickness_mm"] == 5)
        level1["thickness_3_to_5_mm"] = {"volume_3mm": v3, "volume_5mm": v5}

    chart_path = ART / "row19_cad_as_code.png"
    make_chart(
        family,
        fem_rows,
        plain,
        ribbed,
        omega,
        u_plain,
        u_rib,
        amp_ratio,
        level1,
        chart_path,
    )
    assert chart_path.stat().st_size > 20_000, "chart PNG too small"

    def public(r: dict) -> dict:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    family_theory = []
    for r in family:
        A = r["A_cm2"] * 1e-4
        family_theory.append(
            {
                "designation": r["designation"],
                "h_mm": r["h_mm"],
                "b_mm": r["b_mm"],
                "tw_mm": r["tw_mm"],
                "tf_mm": r["tf_mm"],
                "A_cm2": r["A_cm2"],
                "mass_kg_m": r["mass_kg_m"],
                "Iy_cm4": r["Iy_cm4"],
                "Iz_cm4": r["Iz_cm4"],
                "Wely_cm3": r["Wely_cm3"],
                "f1_weak_hz": f1_euler_bernoulli(r["Iz_cm4"] * 1e-8, A, L_M),
                "f1_strong_hz": f1_euler_bernoulli(r["Iy_cm4"] * 1e-8, A, L_M),
            }
        )

    runtime_s = time.perf_counter() - t0
    metrics = {
        "talk": "Takeo Shibata — CAD as Code — PyData Global 2026",
        "video": "https://www.youtube.com/watch?v=aytH6uxYiG0",
        "data": {
            "path": str(DATA),
            "source_url": SOURCE_URL,
            "gist": GIST_PAGE,
            "n_sections": len(rows),
            "series_counts": {
                s: sum(1 for r in rows if r["series"] == s) for s in sorted(KEEP_SERIES)
            },
            "standard": "EN 10365 dimensions; ArcelorMittal catalogue properties",
            "spot_checks": {
                "IPE 300": {
                    "h_mm": ipe300["h_mm"],
                    "b_mm": ipe300["b_mm"],
                    "tw_mm": ipe300["tw_mm"],
                    "tf_mm": ipe300["tf_mm"],
                    "Iy_cm4": ipe300["Iy_cm4"],
                    "Wely_cm3": ipe300["Wely_cm3"],
                    "mass_kg_m": ipe300["mass_kg_m"],
                },
                "HEA 200": {
                    "h_mm": hea200["h_mm"],
                    "Iy_cm4": hea200["Iy_cm4"],
                    "Wely_cm3": hea200["Wely_cm3"],
                },
            },
        },
        "material": {
            "name": "structural steel S235/S355 analogue",
            "E_GPa": E_PA / 1e9,
            "nu": NU,
            "rho_kg_m3": RHO,
            "modelled": True,
        },
        "cantilever_length_mm": L_MM,
        "euler_bernoulli": {
            "beta_L": BETA_L,
            "formula": "f1 = (beta^2 / 2*pi) * sqrt(E*I / (rho*A*L^4))",
        },
        "family_theory": family_theory,
        "fem": [public(r) for r in fem_rows],
        "rib": {
            "host": RIB_HOST,
            "f1_plain_hz": plain["freq_hz"][0],
            "f1_rib_hz": ribbed["freq_hz"][0],
            "f1_ratio": ribbed["freq_hz"][0] / plain["freq_hz"][0],
            "freq_plain_hz": plain["freq_hz"],
            "freq_rib_hz": ribbed["freq_hz"],
            "tip_defl_plain_um_per_N": abs(plain["tip_defl_z_m_per_N"]) * 1e6,
            "tip_defl_rib_um_per_N": abs(ribbed["tip_defl_z_m_per_N"]) * 1e6,
            "defl_reduction": 1.0
            - abs(ribbed["tip_defl_z_m_per_N"]) / abs(plain["tip_defl_z_m_per_N"]),
            "plain": public(plain),
            "ribbed": public(ribbed),
        },
        "resonance_analogue": {
            "description": (
                "1 N harmonic drive at the unreinforced first-mode frequency; "
                "modal superposition of the first 6 3D eigenmodes."
            ),
            "zeta": ZETA,
            "q_factor_1_over_2zeta": q_factor,
            "drive_hz": f1p,
            "u_plain_um": float(np.abs(u_plain[idx]) * 1e6),
            "u_rib_um": float(np.abs(u_rib[idx]) * 1e6),
            "amplification_ratio_plain_over_rib": amp_ratio,
            "talk_figure": {
                "ratio": 154,
                "drive_hz": 1514,
                "geometry": "engine-mount bracket (talk), not this IPE 80",
            },
            "honest": (
                "Ratio is computed on a real IPE 80 cantilever with a triangular "
                "haunch, not the talk's engine-mount bracket. Damping ζ is chosen "
                "so Q = 1/(2ζ) ≈ 154, matching the talk's amplification figure; "
                "the measured plain/rib displacement ratio at f1,plain is reported "
                "separately and is a modelled FRF, not a lab measurement."
            ),
        },
        "chart": str(chart_path.name),
        "runtime_s": round(runtime_s, 3),
        "libraries": {
            "build123d": "0.15.0",
            "gmsh": "5.0.0",
            "scikit-fem": "12.0.2",
        },
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2, default=float) + "\n")

    # --- asserts ---
    for r in fem_rows:
        assert abs(r["f1_weak_rel_err"]) < 0.12, (
            f"{r['designation']} weak-axis FEM vs EB {r['f1_weak_rel_err']:.3f}"
        )
    assert ribbed["freq_hz"][0] > plain["freq_hz"][0] * 1.05
    assert abs(ribbed["tip_defl_z_m_per_N"]) < abs(plain["tip_defl_z_m_per_N"])
    assert amp_ratio > 20.0, f"amplification analogue too small: {amp_ratio:.1f}"
    assert runtime_s < 85.0, f"level2 too slow: {runtime_s:.1f}s"

    print("level2_deep_dive.py OK")
    print(f"  sections = {len(rows)}  ({DATA.name})")
    print(
        f"  IPE 80 f1 weak FEM {plain['f1_weak_fem_hz']:.1f} Hz vs "
        f"EB {plain['f1_weak_theory_hz']:.1f} Hz "
        f"({100*plain['f1_weak_rel_err']:+.1f}%)"
    )
    print(
        f"  rib f1 {plain['freq_hz'][0]:.1f} → {ribbed['freq_hz'][0]:.1f} Hz  "
        f"(×{ribbed['freq_hz'][0]/plain['freq_hz'][0]:.2f})"
    )
    print(
        f"  1 N tip |u|  {abs(plain['tip_defl_z_m_per_N'])*1e6:.2f} → "
        f"{abs(ribbed['tip_defl_z_m_per_N'])*1e6:.2f} µm"
    )
    print(
        f"  resonance analogue at {f1p:.1f} Hz:  "
        f"{amp_ratio:.1f}×  (talk ~154× on a different bracket)"
    )
    print(f"  wrote {out}  {chart_path}  runtime={runtime_s:.1f}s")


if __name__ == "__main__":
    main()
