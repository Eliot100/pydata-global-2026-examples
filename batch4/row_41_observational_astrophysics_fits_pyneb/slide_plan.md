# Slide Plan — Row 41: Data Science in Observational Astrophysics

- **Source Talk**: Alain Andrade Valenzuela — *Data Science in Observational Astrophysics* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=PwGGzeQC8Zk
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/row41_observational_astrophysics_fits_pyneb.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/level1_ifs_toy.png`
- **GPU Needed**: No (CPU; astropy 8.0.3, specutils 2.5.0, PyNeb 1.1.32)

---

## Slide 1 — A FITS cube is a NumPy array: median-combine, Gaussian1D, ring photometry

**Headline**: *Two simulated 1-hour VIMOS-style exposures reconstruct a 12×12×161 cube; 2-frame CR rejection leaves a 0.0007 residual (naive mean keeps 0.50), recovered Hβ / [O III] 5007 fluxes match truth to 11%, and oxygen is more compact than hydrogen (half-light 2.61 vs 3.82 spaxels).*

**Core Idea (Level 1 toy — simulated Leo A pointing, labelled as such)**:
- **FITS is parquet-with-a-telescope.** Primary header carries `OBJECT=LeoA_toy`, `TELESCOP=VLT`, `INSTRUME=VIMOS`, `EXPTIME=3600` s, and a TAN WCS at RA **149.858**°, Dec **30.746**°. HDU `STACK2D` is the fiber×wavelength product; `FIBERMAP` maps each `(y, x)` to a fiber (`−1` = missing).
- **Talk ETL, as a 3-D matrix problem.** Two 1-hour cubes, **36** cosmic-ray spikes each, **10** fibers missing in exp 1 only, **10** in exp 2 only, **6** missing in both. Combine: median of the pair when both exist (with min-of-pair when `|a−b|` flags a CR — median of two samples *is* the mean and would not reject spikes); copy the one available fiber; write **0** for the **6** missing-both spaxels (`n_zero_filled=6`).
- **CR rejection is a data-quality test.** Median residual at CR pixels = **0.0007** of the spike; a naive `nanmean` of the two frames leaves **0.50**.
- **Science on the cube.** Slice at Hβ **4862** Å and [O III] **5006** Å. Per-spaxel `astropy.modeling.Gaussian1D` (plus a `specutils.Spectrum` on the central spaxel) integrates the line. Median relative error vs ground truth: Hβ **0.113**, [O III] 5007 **0.111** on **75** high-SNR spaxels.
- **Talk morphology.** Half-light radius Hβ **3.82** pix > [O III] **2.61** pix. Ring photometry: [O III]/Hβ = **0.830** in the inner two rings vs **0.122** in the outer two — oxygen more centrally concentrated, hydrogen more extended.

**Short Code Snippet (reconstruct + Gaussian1D area)**:
```python
cube = robust_combine(exp1, exp2)          # median of two; min-of-pair on CR spikes
cube[missing_in_both] = 0.0                # talk: leave the array as zeros
spec = Spectrum(flux=cube[y, x] * u.adu, spectral_axis=wave * u.AA)
g = models.Gaussian1D(amplitude=peak, mean=4861.33, stddev=2.4)  # local window
fit = LevMarLSQFitter()(g, w_window, spec_minus_cont)
area = fit.amplitude * fit.stddev * np.sqrt(2 * np.pi)           # ADU Å
```

**Bottom Takeaway**: *The industry ETL analogy in this talk is literal: header + WCS is the schema, the cube is the table, and a Gaussian integral per spaxel is the metric you actually publish.*

---

## Slide 2 — Real SDSS DR17 spectra, PyNeb 2000-draw O/H, and why Leo A needs outflows

**Headline**: *On two real SDSS DR17 galaxies, Gaussian1D + PyNeb give PP04 O3N2 12+log(O/H) = 8.502 (star-forming, 266-51630-1) and 8.602 (starburst, 275-51910-275). Closed-box / accretion overpredict Leo A by +0.60 dex; leaky-box (−0.033) and the gas-regulator (+0.002) land on 7.38.*

**Real Open-Source Data (not synthetic)**:
- Cached SDSS DR17 `spSpec` FITS at `/workspace/pydata-hackathon/data/row41_astro/`:
  - `sdss_spec_0266_51630_0001.fits` — `CLASS=GALAXY`, `SUBCLASS=STARFORMING`, `z=0.02122`, **3818** pixels, `TELESCOP=SDSS 2.5-M`, `EXPTIME=3600` s, `SN_MEDIAN_ALL=39.05`. Rest-frame **3745–9019** Å (no [O II] 3727).
  - `sdss_spec_0275_51910_0275.fits` — `CLASS=GALAXY`, `SUBCLASS=STARBURST`, `z=0.10670`, **3820** pixels, `SN_MEDIAN_ALL=24.52`. Rest-frame **3446–8302** Å.
- Wrapped as `specutils.Spectrum` (`lambda_rest = 10**loglam / (1+z)`). Lines fit with `Gaussian1D` + `Linear1D` in the observed frame (tied widths; [O III] 4959/5007 = 1/2.98; [N II] 6548/6583 = 1/2.95). Cross-checked against HDU 3 `SPZLINE`.
- Talk instrument was VLT/VIMOS IFS of Leo A. That cube is **not** in the cache; Leo A enters as the talk’s literature point (`log M*=6.8`, `12+log(O/H)=7.38`, `μ=0.85`).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

PyNeb Case B Hα/Hβ at `T_e=10,000 K`, `n_e=100 cm^-3` = **2.863**. **2000** flux MC draws; **1000** GCE tracks.

| Galaxy | log M*_fiber | Hβ / [O III] 5007 / Hα (ours vs SPZLINE rel. diff) | Hα/Hβ | c(Hβ) | PP04 O3N2 | PyNeb Te=10 kK |
|---|---|---|---|---|---|---|
| STARFORMING 266-51630-1 | **9.787** | 23.3 (20.4%) / 84.2 (3.3%) / 385.5 (22.0%) | **16.57** (stellar Hβ absorption; c set to **0**) | 0.00 | **8.502** [8.452, 8.543] | 8.105 (O++ only, lower limit) |
| STARBURST 275-51910-275 | **10.252** | 165.9 (14.2%) / 298.5 (17.7%) / 815.1 (15.8%) | **4.91** | **0.788** | **8.602** [8.591, 8.612] | **8.493** [8.456, 8.532] (O+ + O++) |

- Fiber M* is Bell+2003 M/L_r from fiber g−r (SF **0.826**, SB **0.509**), Chabrier −0.15 dex, Planck18 D_L (**95.6** and **510.0** Mpc) — a **3-arcsec fiber proxy**, not a Petrosian total mass. Tremonti et al. 2004 MZR at those masses: **8.897** and **9.008**; PP04 sits **0.395 / 0.406** dex lower (known T04 R23 vs PP04 O3N2 scale offset). At Leo A’s `log M*=6.8` the T04 polynomial (extrapolated below its fitted range) is **7.356**, next to the talk value **7.38**.
- Starburst [O II] 3726+3729 integrated flux **329.7**. No high-S/N auroral [O III] 4363, so PyNeb `getIonAbundance` uses assumed `T_e=10,000 K` and `12,000 K` (SB 12 kK: **8.190**). PP04 N2: SF **8.810**, SB **8.800**.
- GCE toys (`y=0.007`, `η=3.3`) at a Gaussian `μ` prior around **0.85**. Median 12+log(O/H) vs Leo A **7.38**: closed-box **7.979** (**+0.599** dex), accretion **7.977** (**+0.597**), leaky-box **7.347** (**−0.033**), gas-regulator **7.382** (**+0.002**). Star formation plus inflows/outflows beat closed-box/accretion for Leo A, as in the talk.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/row41_observational_astrophysics_fits_pyneb.png` (4-panel: A. both real SDSS rest-frame spectra + Gaussian1D on Hβ / [O III] 4959/5007; B. 2000-draw PP04 O3N2 posteriors + PyNeb ionic for the starburst; C. Tremonti 2004 MZR with the 2 SDSS fiber-M* points and Leo A; D. 1000-track closed-box / accretion / leaky-box / gas-regulator vs Leo A).
- Extra toy pipeline: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/level1_ifs_toy.png`.

**What is real vs simulated / not reproduced**:
- Real: both SDSS DR17 `spSpec` FITS (headers, `COADD` log-λ flux/ivar, `SPECOBJ` z/class, `SPZLINE` catalog); `specutils.Spectrum`; `astropy.modeling.Gaussian1D`; PyNeb `RecAtom('H',1)`, `Atom('O',3)`, `Atom('O',2)`, `RedCorr(law='CCM89')`; 2000-draw flux MC; 1000-draw GCE.
- Simulated / modelled: Level 1 VIMOS-style cube (the talk’s Leo A IFS cube is not cached); fiber stellar-mass proxy (Bell M/L, not an SDSS photometric catalog mass); GCE tracks are analytic toys with a Gaussian gas-fraction prior, not a hydro simulation; T04 curve below `log M*~8.5` is an extrapolation.
- Not reproduced: the VLT/VIMOS (or MUSE) Leo A data cube and the talk’s own 2000-draw PyNeb measurement on that cube; direct `T_e` from [O III] 4363; total-galaxy (Petrosian/cModel) stellar masses.

**Bottom Takeaway**: *Convert photons to a cube, fit Gaussians, push the line fluxes through PyNeb with their errors — and a dwarf like Leo A only sits at 12+log(O/H)=7.38 if the box is leaky.*
