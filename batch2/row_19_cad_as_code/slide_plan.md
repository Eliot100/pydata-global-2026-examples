# Slide Plan — Row 19: CAD as Code — Reproducible Parametric 3D Design with Python

- **Source Talk**: Takeo Shibata — *CAD as Code: Reproducible Parametric 3D Design with Python* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=aytH6uxYiG0
- **Audience**: NLP / Data Science community (talk DS/NLP relevance: **Low** — frame as experiment reproducibility, parametric sweeps, and verification against a closed-form check)
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/level2_deep_dive.py`
  - Verified metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/artifacts/row19_cad_as_code.png`
- **GPU Needed**: No. build123d 0.15.0 + gmsh 5.0.0 + scikit-fem 12.0.2 on CPU (`OMP_NUM_THREADS=3`). Combined runtime **~35 s**, both scripts exit 0.
- **Real vs modelled**: Geometry and the EN 10365 / ArcelorMittal section table are **real**. Steel E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³, Euler–Bernoulli cantilever theory, and the modal-superposition FRF (ζ = 0.00325) are **modelled**. CAD I-sections omit the mill root radius (table I includes it). The talk’s 154× figure was an engine-mount bracket at ~1514 Hz; we compute the same 1 N protocol on a real IPE 80.

---

## Slide 1 — Same parameters, same STEP hash. A GUI miss-click is a different artifact.

**Headline**: *CAD as code is the experiment-reproducibility contract: one Python function, one parameter table, a hash you can test.*

**Core Idea (Level 1 Toy — talk plate 90 × 115 × 20 mm)**:

1. **Three steps, one function.** Box → 8 mm fillets on the four vertical edges → four 5 mm holes, 10 mm deep. Closed-form volume **205 115.840 mm³** matches build123d to **0.00e+00** relative error (steel mass **1.610 kg** at 7850 kg/m³).
2. **One parameter, regenerate.** Thickness **3 → 5 mm** (talk’s example) scales volume **30 650 → 51 083 mm³**, ratio **5/3** exactly once holes are through-thickness. Hole depth 5/10/15/20 mm is the same lever.
3. **Hash is the test.** Two reruns, identical params → **identical SHA-256 of the STEP DATA section** (HEADER timestamp stripped). A simulated GUI miss (one hole dragged **+0.5 mm**) → **different hash**, even though volume is unchanged. That is the DS analogue of a silent schema change: the number looked fine, the artifact did not.

**Short Code Snippet (talk geometry, one thickness knob)**:

```python
def make_plate(thickness=20, hole_depth=10, fillet_r=8):
    with BuildPart() as p:
        Box(90, 115, thickness)
        fillet(p.edges().filter_by(Axis.Z), radius=fillet_r)
        for loc in corner_centres:
            with Locations(loc):
                Hole(radius=2.5, depth=min(hole_depth, thickness))
    return p.part
# same params → same STEP sha256; thickness=3 vs 5 is one argument
```

**Bottom Takeaway**: *If the design lives in Python, a parameter sweep is a script and a regression test is a hash — the same discipline we already want for DS pipelines.*

---

## Slide 2 — Real IPE table → family of beams → FEM vs Euler–Bernoulli, then a rib.

**Headline**: *273 published EN 10365 sections. Quadratic tets recover f1 to ≤ 1.7 %. A rib raises f1 ×1.29, cuts tip drop 42 %, and a 1 N drive at the unreinforced mode is 113× louder than the ribbed part.*

**Real Open-Source Dataset**:
- **Source**: ArcelorMittal hot-rolled section table compiled by Pedro Biel (2016-02-01) from `http://sections.arcelormittal.com/`, gist `https://gist.github.com/PedroBiel/980d8bc914d8abffca6d`. Dimensions **EN 10365**; properties from the mill catalogue.
- Cached at `/workspace/pydata-hackathon/data/row19_steel_sections.csv` (**273** rows: IPE 23, HEA 24, HEB 24, HEM 24, UB 136, UC 42).
- Spot checks against published values: **IPE 300** h=300, b=150, tw=7.1, tf=10.7, Iy=8356 cm⁴, Wel,y=557 cm³, 42.2 kg/m; **HEA 200** h=190, Iy=3692 cm⁴. Every IPE row satisfies Wel,y = Iy / (h/2) within 3 %.

**Verified Deep-Dive Metrics** (L = 400 mm cantilever, E = 210 GPa, ρ = 7850 kg/m³; **modelled** material / BCs):

- **(A) Toy plate** — thickness sweep 3 / 5 / 10 / 20 mm; CAD volume sits on the closed-form line; STEP hash identity vs GUI miss (panel A).
- **(B) Family vs theory** — Euler–Bernoulli `f1 = (β² / 2π) √(E I / (ρ A L⁴))` with **βL = 1.8751** and the table’s real Iz, A. scikit-fem P2 tets (gmsh) on IPE 80 / 100 / 120:
  | Section | FEM f1 (Hz) | EB theory (Hz) | rel. err |
  |---------|-------------:|---------------:|---------:|
  | IPE 80  | 194.0 | 190.7 | **+1.7 %** |
  | IPE 100 | 225.4 | 224.8 | **+0.3 %** |
  | IPE 120 | 258.6 | 262.0 | **−1.3 %** |
- **(C) Triangular haunch on IPE 80** — first five 3D modes all rise (194→250, 295→445, 531→825, 1096→1238, 1296→1358 Hz). 1 N static tip: **1.22 → 0.70 µm** (**42 %** less). f1 **×1.29**.
- **(D) Resonance analogue** — 1 N harmonic drive at unreinforced f1 = 194 Hz, modal superposition of 6 modes, ζ = 0.00325 (Q ≈ 154, the talk’s figure). **|u_plain| / |u_rib| = 113×**. Talk reported ~154× on a *different* engine-mount bracket at ~1514 Hz; this is the same protocol on a real IPE 80.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/artifacts/row19_cad_as_code.png` (4-panel: A. parametric plate volume vs thickness + STEP hash identity, B. IPE family FEM vs Euler–Bernoulli, C. five modes plain vs ribbed + tip deflection, D. FRF 1 N drive, 113× at unreinforced f1).

**Bottom Takeaway**: *A versioned parameter table plus an analytical check is the verification suite. Here the table is EN 10365, the check is Euler–Bernoulli, and the hash is the STEP — the same pattern as a frozen DS experiment: data → code → metric, with the closed form as the unit test.*
