#!/usr/bin/env python3
"""Level 1 toy — VIMOS-style IFS cube reconstruction (simulated).

Talk pipeline (Alain Andrade Valenzuela, PyData Global 2026):
  two 1-hour exposures + fiber correspondence map
  -> per-pixel robust combination (median of two; min-of-pair on CR spikes)
  -> zero-fill missing fibers
  -> slice at H-beta 4861 A and [O III] 5007 A
  -> astropy Gaussian1D (+ specutils.Spectrum) integrated line flux per spaxel
  -> radial ring photometry, oxygen more centrally concentrated than hydrogen.

This cube is simulated. Real SDSS DR17 spectra live in level2_deep_dive.py.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.modeling import fitting, models
from astropy.wcs import WCS
from scipy.ndimage import median_filter
from specutils import Spectrum

START = time.perf_counter()
RNG = np.random.default_rng(41)
ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# --- toy IFS geometry --------------------------------------------------------
NY, NX = 12, 12
WAVE = np.arange(4750.0, 5070.0 + 0.01, 2.0)  # Angstrom, rest frame
NWAVE = WAVE.size
HB, O3_4959, O3_5007 = 4861.33, 4958.91, 5006.84
LINE_SIG = 2.4  # Angstrom
YC, XC = 5.6, 5.8
CR_ADU = 8000.0
CR_THRESH = 400.0  # ADU; 2-frame min-of-pair when |a-b| exceeds this
EXPTIME = 3600.0

FITTER = fitting.LevMarLSQFitter()


def _j(obj):
    if isinstance(obj, dict):
        return {str(k): _j(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_j(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if np.isfinite(x) else None
    if isinstance(obj, np.ndarray):
        return _j(obj.tolist())
    return obj


def spatial_amp(sigma, peak):
    yy, xx = np.indices((NY, NX))
    r2 = (yy - YC) ** 2 + (xx - XC) ** 2
    return peak * np.exp(-0.5 * r2 / sigma**2)


def gaussian_line(wave, center, amp, sig=LINE_SIG):
    return amp * np.exp(-0.5 * ((wave - center) / sig) ** 2)


def integrated_gauss(amp, sig=LINE_SIG):
    return amp * sig * np.sqrt(2.0 * np.pi)


def make_truth():
    """H-beta more extended than [O III] (talk: O more centrally concentrated)."""
    cont = spatial_amp(4.2, 55.0) + 18.0
    amp_hb = spatial_amp(3.4, 140.0)
    amp_4959 = spatial_amp(2.1, 45.0)
    amp_5007 = spatial_amp(2.1, 45.0 * 2.98)
    cube = np.empty((NY, NX, NWAVE), dtype=np.float64)
    for y in range(NY):
        for x in range(NX):
            spec = (
                cont[y, x]
                + gaussian_line(WAVE, HB, amp_hb[y, x])
                + gaussian_line(WAVE, O3_4959, amp_4959[y, x])
                + gaussian_line(WAVE, O3_5007, amp_5007[y, x])
            )
            cube[y, x] = spec
    truth_flux = {
        "H_beta": integrated_gauss(amp_hb),
        "OIII_5007": integrated_gauss(amp_5007),
        "OIII_4959": integrated_gauss(amp_4959),
    }
    return cube, cont, amp_hb, amp_5007, truth_flux


def make_fiber_maps():
    """VIMOS-style fiber correspondence: fiber id per (y, x), -1 = missing."""
    fiber_id = np.arange(NY * NX, dtype=np.int32).reshape(NY, NX)
    all_pix = [(y, x) for y in range(NY) for x in range(NX)]
    RNG.shuffle(all_pix)
    miss_both = set(all_pix[:6])
    miss_e1 = set(all_pix[6:16])
    miss_e2 = set(all_pix[16:26])
    fid1 = fiber_id.copy()
    fid2 = fiber_id.copy()
    for y, x in miss_both:
        fid1[y, x] = -1
        fid2[y, x] = -1
    for y, x in miss_e1:
        fid1[y, x] = -1
    for y, x in miss_e2:
        fid2[y, x] = -1
    return fid1, fid2, miss_both, miss_e1, miss_e2


def observe(truth, fiber_id, n_cr=36):
    """One 1-hour exposure: Poisson + readout noise + cosmic-ray spikes."""
    cube = RNG.poisson(np.clip(truth, 0, None)).astype(np.float64)
    cube += RNG.normal(0.0, 3.5, size=cube.shape)
    cube[fiber_id < 0] = np.nan
    cr_idx = []
    valid = np.argwhere(fiber_id >= 0)
    for _ in range(n_cr):
        y, x = valid[RNG.integers(0, len(valid))]
        k = int(RNG.integers(0, NWAVE))
        cube[y, x, k] += CR_ADU
        cr_idx.append((int(y), int(x), int(k)))
    return cube, cr_idx


def despike_spec(spec, size=5, nsig=7.0):
    """Replace isolated positive spikes with a spectral running median."""
    s = np.asarray(spec, dtype=np.float64).copy()
    finite = np.isfinite(s)
    if finite.sum() < size + 2:
        return s
    work = np.where(finite, s, np.nanmedian(s[finite]))
    med = median_filter(work, size=size, mode="nearest")
    mad = np.median(np.abs(work - med))
    scale = 1.4826 * mad + 3.0
    spike = finite & (s > med + nsig * scale)
    s[spike] = med[spike]
    return s


def despike_cube(cube):
    out = cube.copy()
    for y in range(cube.shape[0]):
        for x in range(cube.shape[1]):
            if np.isfinite(cube[y, x]).any() and np.nanmax(cube[y, x]) > 0:
                out[y, x] = despike_spec(cube[y, x])
    return out


def robust_combine(a, b):
    """Per-pixel combination of two 1-hour exposures.

    Median of two samples equals the mean and would leave 50% of a CR spike.
    Talk: take the median when both fibers exist, else the one available,
    else 0. We keep that structure and add the standard 2-frame CR rule:
    if |a-b| > CR_THRESH, take min (positive spikes).
    """
    out = np.zeros_like(a, dtype=np.float64)
    fa, fb = np.isfinite(a), np.isfinite(b)
    only_a, only_b, both = fa & ~fb, fb & ~fa, fa & fb
    out[only_a] = a[only_a]
    out[only_b] = b[only_b]
    aa, bb = a[both], b[both]
    med = 0.5 * (aa + bb)
    spike = (np.maximum(aa, bb) - np.minimum(aa, bb)) > CR_THRESH
    med = np.where(spike, np.minimum(aa, bb), med)
    out[both] = med
    # missing in both stay 0
    n_spike = int(np.sum(spike))
    return out, n_spike, int(np.sum(both)), int(np.sum(only_a) + np.sum(only_b))


def spatial_header():
    hdr = fits.Header()
    hdr["OBJECT"] = ("LeoA_toy", "simulated VIMOS-style IFS pointing")
    hdr["TELESCOP"] = ("VLT", "talk instrument host (simulated)")
    hdr["INSTRUME"] = ("VIMOS", "simulated")
    hdr["EXPTIME"] = (EXPTIME, "seconds")
    hdr["DATE-OBS"] = "2014-11-18T03:00:00"
    hdr["BUNIT"] = "ADU"
    hdr["TARGET"] = "Leo A (toy reconstruction, not the real cube)"
    hdr["CRPIX1"] = NX / 2 + 0.5
    hdr["CRPIX2"] = NY / 2 + 0.5
    hdr["CRVAL1"] = 149.858  # Leo A RA deg
    hdr["CRVAL2"] = 30.746  # Leo A Dec deg
    hdr["CDELT1"] = -0.0000556  # ~0.2 arcsec
    hdr["CDELT2"] = 0.0000556
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["EQUINOX"] = 2000.0
    return hdr


def write_exposure(path, cube, fiber_id, exp_id):
    """VIMOS-style products: spatial map + stacked 2D spectra + fiber map."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        white = np.nanmean(cube, axis=2)
    n_fib = NY * NX
    stacked = np.zeros((n_fib, NWAVE), dtype=np.float32)
    for y in range(NY):
        for x in range(NX):
            fid = int(fiber_id[y, x])
            if fid >= 0:
                stacked[fid] = cube[y, x]
    h0 = spatial_header()
    h0["EXTNAME"] = "SPATIAL"
    h0["EXPID"] = exp_id
    hdu0 = fits.PrimaryHDU(data=np.nan_to_num(white, nan=0.0).astype(np.float32), header=h0)
    h1 = fits.Header()
    h1["EXTNAME"] = "STACK2D"
    h1["CTYPE1"] = "WAVE"
    h1["CRVAL1"] = float(WAVE[0])
    h1["CDELT1"] = float(WAVE[1] - WAVE[0])
    h1["CRPIX1"] = 1
    h1["CUNIT1"] = "Angstrom"
    h1["CTYPE2"] = "FIBER"
    hdu1 = fits.ImageHDU(data=stacked, header=h1)
    h2 = fits.Header()
    h2["EXTNAME"] = "FIBERMAP"
    h2["MISSVAL"] = -1
    hdu2 = fits.ImageHDU(data=fiber_id.astype(np.int16), header=h2)
    fits.HDUList([hdu0, hdu1, hdu2]).writeto(path, overwrite=True)


def reconstruct_from_products(path1, path2):
    """Solve the 3-D matrix problem from the talk's three data products."""
    with fits.open(path1) as a, fits.open(path2) as b:
        assert a[0].header["OBJECT"] == "LeoA_toy"
        assert a[0].header["TELESCOP"] == "VLT"
        assert a[0].header["INSTRUME"] == "VIMOS"
        assert float(a[0].header["EXPTIME"]) == EXPTIME
        wcs = WCS(a[0].header, naxis=2)
        stacked1, stacked2 = a["STACK2D"].data.astype(np.float64), b["STACK2D"].data.astype(
            np.float64
        )
        fid1, fid2 = a["FIBERMAP"].data.astype(np.int32), b["FIBERMAP"].data.astype(np.int32)
        crval = a["STACK2D"].header["CRVAL1"]
        cdelt = a["STACK2D"].header["CDELT1"]
        wave = crval + cdelt * np.arange(stacked1.shape[1])
        cube1 = np.full((NY, NX, stacked1.shape[1]), np.nan)
        cube2 = np.full_like(cube1, np.nan)
        for y in range(NY):
            for x in range(NX):
                if fid1[y, x] >= 0:
                    cube1[y, x] = stacked1[fid1[y, x]]
                if fid2[y, x] >= 0:
                    cube2[y, x] = stacked2[fid2[y, x]]
        cube, n_spike, n_both, n_single = robust_combine(cube1, cube2)
    return cube, wave, wcs, n_spike, n_both, n_single, fid1, fid2


def fit_spaxel(spec, center, window=14.0):
    m = (WAVE > center - window) & (WAVE < center + window) & np.isfinite(spec)
    if m.sum() < 6:
        return 0.0, 0.0, np.nan
    w, s = WAVE[m], spec[m]
    edge = np.r_[s[:3], s[-3:]]
    cont = float(np.median(edge))
    y = s - cont
    amp0 = float(np.max(y))
    if amp0 < 8.0:
        return 0.0, cont, np.nan
    amp_max = max(amp0 * 2.5, 20.0)
    g = models.Gaussian1D(
        amplitude=amp0,
        mean=center,
        stddev=LINE_SIG,
        bounds={
            "amplitude": (0.0, amp_max),
            "mean": (center - 4, center + 4),
            "stddev": (1.2, 5.0),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = FITTER(g, w, y, maxiter=80)
    area = float(fit.amplitude.value * fit.stddev.value * np.sqrt(2.0 * np.pi))
    dlam = float(np.median(np.diff(w))) if w.size > 1 else 2.0
    window_sum = float(np.sum(np.clip(y, 0, None)) * dlam)
    if window_sum > 0 and area > 3.0 * window_sum:
        area = window_sum
    return max(area, 0.0), cont, float(fit.mean.value)


def fit_maps(cube):
    hb = np.zeros((NY, NX))
    o3 = np.zeros((NY, NX))
    for y in range(NY):
        for x in range(NX):
            spec = cube[y, x]
            if not np.any(spec > 1.0):
                continue
            hb[y, x], _, _ = fit_spaxel(spec, HB)
            o3[y, x], _, _ = fit_spaxel(spec, O3_5007)
    return hb, o3


def half_light_radius(img):
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - YC, xx - XC)
    order = np.argsort(r.ravel())
    csum = np.cumsum(np.clip(img.ravel()[order], 0, None))
    if csum[-1] <= 0:
        return float("nan")
    k = int(np.searchsorted(csum, 0.5 * csum[-1]))
    return float(r.ravel()[order][min(k, r.size - 1)])


def ring_profile(img, valid, n_rings=6):
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - YC, xx - XC)
    rmax = r.max()
    edges = np.linspace(0, rmax, n_rings + 1)
    radii, vals = [], []
    for i in range(n_rings):
        m = (r >= edges[i]) & (r < edges[i + 1]) & valid & np.isfinite(img)
        radii.append(0.5 * (edges[i] + edges[i + 1]))
        vals.append(float(np.mean(img[m])) if m.any() else 0.0)
    return np.array(radii), np.array(vals)


def slice_at(cube, wave, center):
    k = int(np.argmin(np.abs(wave - center)))
    return cube[:, :, k], float(wave[k]), k


def main():
    truth, cont, amp_hb, amp_5007, truth_flux = make_truth()
    fid1, fid2, miss_both, miss_e1, miss_e2 = make_fiber_maps()
    cub1, cr1 = observe(truth, fid1, n_cr=36)
    cub2, cr2 = observe(truth, fid2, n_cr=36)

    p1 = ART / "toy_vimos_exp1.fits"
    p2 = ART / "toy_vimos_exp2.fits"
    write_exposure(p1, cub1, fid1, 1)
    write_exposure(p2, cub2, fid2, 2)

    cube, wave, wcs, n_spike, n_both, n_single, f1, f2 = reconstruct_from_products(p1, p2)
    cube_before_despike = cube.copy()
    cube = despike_cube(cube)
    assert cube.shape == (NY, NX, NWAVE)
    assert np.allclose(wave, WAVE)

    # missing in both -> exact zeros
    for y, x in miss_both:
        assert np.all(cube[y, x] == 0.0), (y, x, cube[y, x].max())

    # CR rejection: spike pixel in only one exposure should land near truth
    cr_resid = []
    for y, x, k in cr1:
        if fid2[y, x] >= 0 and np.isfinite(cub2[y, x, k]):
            cr_resid.append(abs(cube[y, x, k] - truth[y, x, k]) / CR_ADU)
    for y, x, k in cr2:
        if fid1[y, x] >= 0 and np.isfinite(cub1[y, x, k]):
            cr_resid.append(abs(cube[y, x, k] - truth[y, x, k]) / CR_ADU)
    cr_resid = np.array(cr_resid) if cr_resid else np.array([0.0])
    cr_frac = float(np.median(cr_resid))
    assert cr_frac < 0.08, f"CR residual fraction {cr_frac:.3f} too high"
    assert float(np.percentile(cr_resid, 90)) < 0.15

    # naive mean of two would keep ~0.5 of each unique CR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        naive = np.nanmean(np.stack([cub1, cub2], axis=0), axis=0)
    naive_resid = []
    for y, x, k in cr1:
        if fid2[y, x] >= 0:
            naive_resid.append(abs(naive[y, x, k] - truth[y, x, k]) / CR_ADU)
    naive_frac = float(np.median(naive_resid)) if naive_resid else 0.5
    assert cr_frac < 0.5 * naive_frac, "robust combine should beat naive mean on CRs"

    hb_slice, hb_w, hb_k = slice_at(cube, wave, HB)
    o3_slice, o3_w, o3_k = slice_at(cube, wave, O3_5007)
    assert abs(hb_w - HB) <= 2.0
    assert abs(o3_w - O3_5007) <= 2.0

    hb_map, o3_map = fit_maps(cube)
    # central spaxel as specutils.Spectrum + Gaussian1D (talk stack)
    cy, cx = int(round(YC)), int(round(XC))
    spec = Spectrum(
        flux=cube[cy, cx] * u.adu,
        spectral_axis=WAVE * u.AA,
    )
    assert spec.flux.shape == (NWAVE,)
    g0 = models.Gaussian1D(amplitude=100.0, mean=HB, stddev=LINE_SIG) + models.Linear1D(
        slope=0.0, intercept=50.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gfit = FITTER(g0, WAVE, cube[cy, cx])
    central_hb_area = float(gfit.amplitude_0.value * gfit.stddev_0.value * np.sqrt(2 * np.pi))
    assert central_hb_area > 0

    # recovered vs truth on valid, high-SNR spaxels (no missing-both)
    valid = np.ones((NY, NX), dtype=bool)
    for y, x in miss_both:
        valid[y, x] = False
    snr_mask = valid & (truth_flux["H_beta"] > 0.35 * truth_flux["H_beta"].max())
    rel_hb = np.abs(hb_map[snr_mask] - truth_flux["H_beta"][snr_mask]) / np.clip(
        truth_flux["H_beta"][snr_mask], 1e-6, None
    )
    snr_o = valid & (truth_flux["OIII_5007"] > 0.35 * truth_flux["OIII_5007"].max())
    rel_o3 = np.abs(o3_map[snr_o] - truth_flux["OIII_5007"][snr_o]) / np.clip(
        truth_flux["OIII_5007"][snr_o], 1e-6, None
    )
    med_rel_hb = float(np.median(rel_hb))
    med_rel_o3 = float(np.median(rel_o3))
    assert med_rel_hb < 0.18, med_rel_hb
    assert med_rel_o3 < 0.18, med_rel_o3

    r_hb = half_light_radius(hb_map)
    r_o3 = half_light_radius(o3_map)
    assert r_hb > r_o3, (r_hb, r_o3)

    rad, hb_prof = ring_profile(hb_map, valid)
    _, o3_prof = ring_profile(o3_map, valid)
    inner = slice(0, 2)
    outer = slice(-2, None)
    ratio_in = float(np.mean(o3_prof[inner]) / np.clip(np.mean(hb_prof[inner]), 1e-6, None))
    ratio_out = float(np.mean(o3_prof[outer]) / np.clip(np.mean(hb_prof[outer]), 1e-6, None))
    assert ratio_in > ratio_out, (ratio_in, ratio_out)

    n_zero = int(np.sum([np.all(cube[y, x] == 0.0) for y, x in miss_both]))
    runtime = time.perf_counter() - START

    summary = {
        "simulated": True,
        "description": (
            "Toy VIMOS-style IFS: two 1-hour FITS exposures with cosmic-ray spikes "
            "and missing fibers, reconstructed to a (y, x, wavelength) cube."
        ),
        "shape": [NY, NX, NWAVE],
        "wave_start_A": float(WAVE[0]),
        "wave_end_A": float(WAVE[-1]),
        "wave_step_A": float(WAVE[1] - WAVE[0]),
        "n_spaxels": int(NY * NX),
        "n_missing_both": len(miss_both),
        "n_missing_exp1_only": len(miss_e1),
        "n_missing_exp2_only": len(miss_e2),
        "n_zero_filled": n_zero,
        "n_cosmic_rays_exp1": len(cr1),
        "n_cosmic_rays_exp2": len(cr2),
        "n_pair_pixels_wavelength": n_both,
        "n_single_fiber_pixels_wavelength": n_single,
        "n_cr_flagged_pairs": n_spike,
        "cr_residual_frac_median": cr_frac,
        "cr_residual_frac_p90": float(np.percentile(cr_resid, 90)),
        "naive_mean_cr_residual_frac_median": naive_frac,
        "header_object": "LeoA_toy",
        "header_telescope": "VLT",
        "header_instrument": "VIMOS",
        "header_exptime_s": EXPTIME,
        "wcs_crval_ra_deg": 149.858,
        "wcs_crval_dec_deg": 30.746,
        "slice_hbeta_A": hb_w,
        "slice_oiii5007_A": o3_w,
        "central_spaxel": [cy, cx],
        "central_hbeta_gauss_area_aduA": central_hb_area,
        "median_rel_err_hbeta": med_rel_hb,
        "median_rel_err_oiii5007": med_rel_o3,
        "half_light_radius_hbeta_pix": r_hb,
        "half_light_radius_oiii_pix": r_o3,
        "o_over_h_inner_rings": ratio_in,
        "o_over_h_outer_rings": ratio_out,
        "ring_radius_pix": [float(x) for x in rad],
        "ring_hbeta": [float(x) for x in hb_prof],
        "ring_oiii5007": [float(x) for x in o3_prof],
        "runtime_s": runtime,
        "n_hbeta_snr_spaxels": int(snr_mask.sum()),
        "specutils_class": type(spec).__name__,
    }
    with open(ART / "level1_summary.json", "w") as f:
        json.dump(_j(summary), f, indent=2)

    # extra diagnostic figure (main 4-panel is Level 2)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.9), dpi=150)
    fig.suptitle(
        "Level 1 toy (simulated VIMOS-style IFS) — median-combine, Gaussian1D, ring photometry",
        fontsize=11,
    )
    white = np.nanmean(np.where(np.isfinite(cube), cube, np.nan), axis=2)
    im0 = axes[0, 0].imshow(white, origin="lower", cmap="viridis")
    axes[0, 0].set_title("A. Reconstructed white-light (ADU)", fontsize=10)
    axes[0, 0].set_xlabel("x (spaxel)")
    axes[0, 0].set_ylabel("y (spaxel)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
    for y, x in miss_both:
        axes[0, 0].plot(x, y, "rx", ms=6, mew=1.2, label="missing fiber" if (y, x) == next(iter(miss_both)) else None)
    axes[0, 0].legend(fontsize=7, loc="lower right", frameon=True)

    vmax_hb = float(np.percentile(hb_map[valid], 99)) if valid.any() else 1.0
    im1 = axes[0, 1].imshow(hb_map, origin="lower", cmap="plasma", vmin=0, vmax=max(vmax_hb, 1.0))
    lev = np.percentile(o3_map[valid & (o3_map > 0)], [50, 70, 85, 95]) if np.any(valid & (o3_map > 0)) else [1]
    axes[0, 1].contour(o3_map, levels=lev, origin="lower", colors="cyan", linewidths=1.0)
    axes[0, 1].set_title(r"B. Integrated H$\beta$ map; [O III] 5007 contours", fontsize=10)
    axes[0, 1].set_xlabel("x (spaxel)")
    axes[0, 1].set_ylabel("y (spaxel)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    example = next((t for t in cr1 if fid2[t[0], t[1]] >= 0), cr1[0])
    y0, x0, k0 = example
    axes[1, 0].plot(WAVE, truth[y0, x0], color="0.25", lw=1.6, label="truth")
    axes[1, 0].plot(WAVE, cub1[y0, x0], color="C3", lw=0.9, alpha=0.85, label="exp 1 (CR)")
    axes[1, 0].plot(WAVE, cub2[y0, x0], color="C0", lw=0.9, alpha=0.85, label="exp 2")
    axes[1, 0].plot(WAVE, cube_before_despike[y0, x0], color="C2", lw=1.5, label="2-frame combine")
    cr_peak = float(np.nanmax(cub1[y0, x0]))
    axes[1, 0].annotate(
        f"CR spike {cr_peak:.0f} ADU",
        xy=(WAVE[k0], min(cr_peak, 240)),
        xytext=(WAVE[k0] + 15, 210),
        fontsize=8,
        color="C3",
        arrowprops=dict(arrowstyle="->", color="C3", lw=0.8),
    )
    axes[1, 0].set_ylim(0, 250)
    axes[1, 0].set_title(f"C. Cosmic-ray rejection at spaxel ({y0},{x0})", fontsize=10)
    axes[1, 0].set_xlabel(r"wavelength ($\mathrm{\AA}$)")
    axes[1, 0].set_ylabel("ADU")
    axes[1, 0].legend(fontsize=8, loc="upper left", frameon=True)
    axes[1, 0].set_xlim(WAVE[0], WAVE[-1])

    axes[1, 1].plot(rad, hb_prof, "o-", color="C0", label=r"H$\beta$", ms=6)
    axes[1, 1].plot(rad, o3_prof, "s-", color="C3", label=r"[O III] 5007", ms=6)
    axes[1, 1].set_title("D. Radial ring photometry (mean integrated flux)", fontsize=10)
    axes[1, 1].set_xlabel("radius (spaxels from centre)")
    axes[1, 1].set_ylabel(r"mean Gaussian area (ADU $\mathrm{\AA}$)")
    axes[1, 1].legend(fontsize=8, loc="upper right")

    for ax in axes.ravel():
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(ART / "level1_ifs_toy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("LEVEL1 TOY SUMMARY")
    print(f"  cube {NY}x{NX}x{NWAVE}  missing_both={len(miss_both)} zero_filled={n_zero}")
    print(f"  CR residual median={cr_frac:.4f}  naive={naive_frac:.4f}")
    print(f"  median rel err Hbeta={med_rel_hb:.4f}  OIII={med_rel_o3:.4f}")
    print(f"  r_half Hbeta={r_hb:.3f} > OIII={r_o3:.3f} pix")
    print(f"  O/H inner={ratio_in:.3f} outer={ratio_out:.3f}")
    print(f"  runtime={runtime:.2f}s")
    assert runtime < 120
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
