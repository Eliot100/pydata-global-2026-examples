#!/usr/bin/env python3
"""Level 2 — real SDSS DR17 spectra, PyNeb oxygen abundance, Tremonti MZR, GCE toys.

Data (cached, not downloaded):
  /workspace/pydata-hackathon/data/row41_astro/sdss_spec_0266_51630_0001.fits
  /workspace/pydata-hackathon/data/row41_astro/sdss_spec_0275_51910_0275.fits

Talk (Alain Andrade Valenzuela, PyData Global 2026) used a public VIMOS IFS cube
of Leo A. That cube is not in the cache; we reproduce the same *analysis* on
two real SDSS DR17 optical spectra (star-forming + starburst) with astropy,
specutils, and PyNeb, and place Leo A as a literature reference on the MZR
and chemical-evolution panel.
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
import pyneb as pn
from astropy import units as u
from astropy.cosmology import Planck18
from astropy.io import fits
from astropy.modeling import fitting, models
from astropy.nddata import StdDevUncertainty
from specutils import Spectrum
from specutils.fitting import fit_lines

START = time.perf_counter()
RNG = np.random.default_rng(41)
ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row41_astro")

N_MC_OH = 2000
N_MC_GCE = 1000
FITTER = fitting.LevMarLSQFitter()

# Rest wavelengths (air, SDSS convention-ish)
REST = {
    "H_beta": 4861.333,
    "OIII_4959": 4958.911,
    "OIII_5007": 5006.843,
    "H_alpha": 6562.819,
    "NII_6548": 6548.05,
    "NII_6583": 6583.460,
    "OII_3726": 3726.032,
    "OII_3729": 3728.815,
}

LEO_A = {
    "log_mstar": 6.8,
    "oh12": 7.38,
    "mu_gas": 0.85,
    "source": "talk literature reference (Leo A dwarf irregular)",
}

# Oxygen yield (mass fraction) and hydrogen mass fraction for Z -> 12+log(O/H)
Y_OXYGEN = 0.007
X_HYDROGEN = 0.73
ETA_WIND = 3.3  # mass-loading; leaky-box / regulator match Leo A at mu=0.85
R_RETURN = 0.30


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


def oh_from_Z(Z):
    """12+log(O/H) from oxygen mass fraction Z = m_O / m_gas."""
    Z = np.clip(np.asarray(Z, dtype=np.float64), 1e-30, None)
    return 12.0 + np.log10(Z / (16.0 * X_HYDROGEN))


def load_sdss(path: Path) -> dict:
    with fits.open(path) as hdul:
        prim = hdul[0].header
        coadd = hdul[1].data
        specobj = hdul[2].data
        spz = hdul[3].data
        flux = np.asarray(coadd["flux"], dtype=np.float64)
        loglam = np.asarray(coadd["loglam"], dtype=np.float64)
        ivar = np.asarray(coadd["ivar"], dtype=np.float64)
        z = float(np.asarray(specobj["Z"]).ravel()[0])
        zerr = float(np.asarray(specobj["Z_ERR"]).ravel()[0])
        cls = str(np.asarray(specobj["CLASS"]).ravel()[0]).strip()
        sub = str(np.asarray(specobj["SUBCLASS"]).ravel()[0]).strip()
        plate = int(np.asarray(specobj["PLATE"]).ravel()[0]) if "PLATE" in specobj.columns.names else int(prim["PLATEID"])
        mjd = int(np.asarray(specobj["MJD"]).ravel()[0]) if "MJD" in specobj.columns.names else int(prim["MJD"])
        fiber = int(np.asarray(specobj["FIBERID"]).ravel()[0])
        sn = float(np.asarray(specobj["SN_MEDIAN_ALL"]).ravel()[0])
        spzlines = {}
        for row in spz:
            name = str(row["LINENAME"]).strip()
            spzlines[name] = {
                "wave": float(row["LINEWAVE"]),
                "area": float(row["LINEAREA"]),
                "area_err": float(row["LINEAREA_ERR"]),
                "ew": float(row["LINEEW"]),
                "cont": float(row["LINECONTLEVEL"]),
            }
        header = {
            "TELESCOP": prim.get("TELESCOP"),
            "PLATEID": int(prim.get("PLATEID")),
            "MJD": int(prim.get("MJD")),
            "FIBERID": int(prim.get("FIBERID")),
            "RA": float(prim.get("RA")),
            "DEC": float(prim.get("DEC")),
            "EXPTIME": float(prim.get("EXPTIME")),
            "NEXP": int(prim.get("NEXP", 0)),
        }
    wave_obs = 10.0 ** loglam
    wave_rest = wave_obs / (1.0 + z)
    sigma = np.full_like(flux, np.inf)
    good = ivar > 0
    sigma[good] = 1.0 / np.sqrt(ivar[good])
    spec = Spectrum(
        flux=flux * u.Unit("1e-17 erg / (s cm2 Angstrom)"),
        spectral_axis=wave_rest * u.AA,
        uncertainty=StdDevUncertainty(sigma * u.Unit("1e-17 erg / (s cm2 Angstrom)")),
        redshift=z,
    )
    return {
        "path": str(path),
        "file": path.name,
        "flux": flux,
        "ivar": ivar,
        "sigma": sigma,
        "loglam": loglam,
        "wave_obs": wave_obs,
        "wave_rest": wave_rest,
        "z": z,
        "z_err": zerr,
        "cls": cls,
        "subclass": sub,
        "plate": plate,
        "mjd": mjd,
        "fiber": fiber,
        "sn_median_all": sn,
        "spzlines": spzlines,
        "header": header,
        "n_pix": int(flux.size),
        "spectrum": spec,
    }


def _window(wave, lo, hi, z=0.0):
    return (wave >= lo * (1 + z)) & (wave <= hi * (1 + z))


def fit_gaussians_obs(wave_obs, flux, ivar, z, rest_centers, amp_ties=None, lo=None, hi=None, sig0=2.0, mean_span=7.0):
    """Joint Gaussian1D + Linear1D in the *observed* frame so area matches SPZLINE units.

    rest_centers: list of rest wavelengths.
    amp_ties: {i: (ref, ratio)} so amp_i = ratio * amp_ref (e.g. 4959 = 5007/2.98).
    Returns list of dicts with observed-frame integrated flux (1e-17 erg/s/cm^2).
    """
    obs_cen = [c * (1.0 + z) for c in rest_centers]
    lo_obs = (lo if lo is not None else min(rest_centers) - 28.0) * (1.0 + z)
    hi_obs = (hi if hi is not None else max(rest_centers) + 28.0) * (1.0 + z)
    m = (wave_obs >= lo_obs) & (wave_obs <= hi_obs) & np.isfinite(flux) & (ivar > 0)
    if m.sum() < 10:
        return None
    w, f, iv = wave_obs[m], flux[m], ivar[m]
    edge = np.concatenate([f[: max(4, len(f) // 6)], f[-max(4, len(f) // 6) :]])
    cont0 = float(np.median(edge))
    gs = []
    for oc in obs_cen:
        amp0 = max(float(np.interp(oc, w, f) - cont0), 0.8)
        gs.append(
            models.Gaussian1D(
                amplitude=amp0,
                mean=oc,
                stddev=sig0 * (1.0 + z),
                bounds={
                    "mean": (oc - mean_span * (1 + z), oc + mean_span * (1 + z)),
                    "stddev": (0.7 * (1 + z), 7.5 * (1 + z)),
                    "amplitude": (0.0, None),
                },
            )
        )
    model = gs[0]
    for g in gs[1:]:
        model = model + g
    model = model + models.Linear1D(slope=0.0, intercept=cont0)
    n_g = len(gs)
    for i in range(1, n_g):
        getattr(model, f"stddev_{i}").tied = lambda m, i=i: getattr(m, "stddev_0")
    if amp_ties:
        for i, (ref, ratio) in amp_ties.items():
            getattr(model, f"amplitude_{i}").tied = (
                lambda m, ref=ref, ratio=ratio: ratio * getattr(m, f"amplitude_{ref}")
            )
    wt = np.sqrt(iv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = FITTER(model, w, f, weights=wt, maxiter=300)
    dlam = float(np.median(np.diff(w)))
    rows = []
    resid = f - fit(w)
    rms = float(np.sqrt(np.average(resid**2, weights=wt**2)))
    for i, oc in enumerate(obs_cen):
        amp = float(getattr(fit, f"amplitude_{i}").value)
        mu = float(getattr(fit, f"mean_{i}").value)
        sig = float(getattr(fit, f"stddev_{i}").value)
        area = amp * sig * np.sqrt(2.0 * np.pi)
        # 1-sigma from ivar in a +/- 3 sigma window (prompt: use ivar error spectrum)
        band = np.abs(w - mu) <= 3.0 * max(sig, dlam)
        err_ivar = float(np.sqrt(np.sum(dlam**2 / np.clip(iv[band], 1e-12, None)))) if band.any() else rms * sig
        # residual-based floor so weak lines are not over-confident
        err_rms = rms * sig * np.sqrt(2.0 * np.pi) / np.sqrt(max(band.sum(), 4) / 3.0)
        err = max(err_ivar, err_rms, 0.04 * abs(area), 1.0)
        intercept = float(getattr(fit, f"intercept_{n_g}").value)
        slope = float(getattr(fit, f"slope_{n_g}").value)
        rows.append(
            {
                "amp": amp,
                "mu_obs": mu,
                "mu_rest": mu / (1.0 + z),
                "sig_obs": sig,
                "area": float(area),
                "area_err": float(err),
                "intercept": intercept,
                "slope": slope,
                "cont_at_mu": intercept + slope * mu,
                "n_pix": int(m.sum()),
                "rms": rms,
            }
        )
    return rows, fit, w, f


def fiber_log_mstar(wave_rest, flux, z):
    """Bell+2003 M/L_r from fiber g-r, Planck18 distance. Fiber aperture, not total M*."""
    def ab_mag(mask):
        w, fl = wave_rest[mask], flux[mask]
        flam = fl * 1e-17  # erg/s/cm2/A
        c_A = 2.99792458e18
        fnu = np.median(flam * w**2 / c_A)  # erg/s/cm2/Hz
        fnu = max(fnu, 1e-32)
        return -2.5 * np.log10(fnu) - 48.60

    gmask = (wave_rest > 4000) & (wave_rest < 5500)
    rmask = (wave_rest > 5500) & (wave_rest < 7000)
    g_ab, r_ab = float(ab_mag(gmask)), float(ab_mag(rmask))
    dl_pc = Planck18.luminosity_distance(z).to(u.pc).value
    dm = 5.0 * np.log10(dl_pc / 10.0)
    Mr = r_ab - dm
    gmr = g_ab - r_ab
    log_ml_diet = -0.306 + 1.097 * gmr  # Bell+2003 diet Salpeter
    log_ml = log_ml_diet - 0.15  # ~Chabrier
    log_Lr = -0.4 * (Mr - 4.65)  # AB M_r,sun ~ 4.65
    log_m = log_ml + log_Lr
    return {
        "fiber_g_ab": g_ab,
        "fiber_r_ab": r_ab,
        "fiber_g_minus_r": gmr,
        "Mr_fiber": Mr,
        "log_ml_r_chabrier": log_ml,
        "log_mstar_fiber": log_m,
        "dl_Mpc": float(Planck18.luminosity_distance(z).to(u.Mpc).value),
        "method": (
            "Bell+2003 M/L_r from fiber g-r, Chabrier -0.15 dex, Planck18 D_L; "
            "3-arcsec SDSS fiber aperture (lower bound on total M*)"
        ),
    }


def tremonti_mzr(logm):
    logm = np.asarray(logm, dtype=np.float64)
    return -1.492 + 1.847 * logm - 0.08026 * logm**2


def pp04_o3n2(o3_5007, hb, nii_6583, ha):
    o3n2 = np.log10((o3_5007 / hb) / (nii_6583 / ha))
    return 8.73 - 0.32 * o3n2, o3n2


def pp04_n2(nii_6583, ha):
    n2 = np.log10(nii_6583 / ha)
    return 8.90 + 0.57 * n2, n2


def pyneb_setup():
    """Atomic data + CCM89 reddening curve evaluated at c(Hbeta)=1 (then **c)."""
    pn.log_.level = 3
    H1 = pn.RecAtom("H", 1)
    ha_em = float(H1.getEmissivity(tem=1.0e4, den=100.0, wave=6563))
    hb_em = float(H1.getEmissivity(tem=1.0e4, den=100.0, wave=4861))
    case_b = ha_em / hb_em
    rc = pn.RedCorr(law="CCM89")
    rc.cHbeta = 1.0
    corr1 = {lam: float(rc.getCorr(lam)) for lam in (3727, 4861, 4959, 5007, 6563, 6583)}
    O3 = pn.Atom("O", 3)
    O2 = pn.Atom("O", 2)
    # linear scale factors: ionic abundance per unit (line / Hbeta) at fixed Te, ne
    factors = {}
    for te, tag in ((1.0e4, "10kK"), (1.2e4, "12kK")):
        factors[f"O3_5007_{tag}"] = float(
            O3.getIonAbundance(int_ratio=100.0, tem=te, den=100.0, wave=5007, Hbeta=100.0)
        )
        factors[f"O3_4959_{tag}"] = float(
            O3.getIonAbundance(int_ratio=100.0, tem=te, den=100.0, wave=4959, Hbeta=100.0)
        )
        factors[f"O2_3726_{tag}"] = float(
            O2.getIonAbundance(int_ratio=100.0, tem=te, den=100.0, wave=3726, Hbeta=100.0)
        )
        factors[f"O2_3729_{tag}"] = float(
            O2.getIonAbundance(int_ratio=100.0, tem=te, den=100.0, wave=3729, Hbeta=100.0)
        )
    return {
        "case_b_ha_hb": case_b,
        "corr1": corr1,
        "factors": factors,
        "H1": H1,
        "O3": O3,
        "O2": O2,
        "rc": rc,
    }


def deredden(flux, wave_key, c_hb, corr1):
    return flux * (corr1[wave_key] ** c_hb)


def c_hbeta_from_decrement(ha, hb, case_b, corr1):
    """c(Hbeta) such that (Ha/Hb)_corr = Case B. 0 if decrement is below Case B."""
    ratio = ha / np.clip(hb, 1e-12, None)
    if ratio <= case_b:
        return 0.0, ratio
    # (Ha/Hb)_obs * (C6563/C4861)^c = case_b
    # c = log(ratio/case_b) / log(C4861/C6563)
    c = np.log(ratio / case_b) / np.log(corr1[4861] / corr1[6563])
    return float(max(c, 0.0)), float(ratio)


def measure_galaxy(gal, atomic):
    z = gal["z"]
    wave, flux, ivar = gal["wave_obs"], gal["flux"], gal["ivar"]
    out = {"id": f"{gal['plate']}-{gal['mjd']}-{gal['fiber']}", "subclass": gal["subclass"], "z": z}

    hb = fit_gaussians_obs(wave, flux, ivar, z, [REST["H_beta"]], lo=4828, hi=4895, sig0=2.1)
    o3 = fit_gaussians_obs(
        wave, flux, ivar, z,
        [REST["OIII_4959"], REST["OIII_5007"]],
        amp_ties={0: (1, 1.0 / 2.98)},
        lo=4928, hi=5045, sig0=2.2,
    )
    ha = fit_gaussians_obs(
        wave, flux, ivar, z,
        [REST["NII_6548"], REST["H_alpha"], REST["NII_6583"]],
        amp_ties={0: (2, 1.0 / 2.95)},
        lo=6508, hi=6625, sig0=2.0,
    )
    # [O II] only if the rest frame covers 3727
    o2 = None
    if gal["wave_rest"][0] < 3715:
        o2 = fit_gaussians_obs(
            wave, flux, ivar, z,
            [REST["OII_3726"], REST["OII_3729"]],
            lo=3708, hi=3750, sig0=1.4, mean_span=1.3,
        )

    def pack(fit_out, idx=0):
        if fit_out is None:
            return None
        r = fit_out[0][idx]
        return r

    lines = {
        "H_beta": pack(hb, 0),
        "OIII_4959": pack(o3, 0),
        "OIII_5007": pack(o3, 1),
        "NII_6548": pack(ha, 0),
        "H_alpha": pack(ha, 1),
        "NII_6583": pack(ha, 2),
        "OII_3726": pack(o2, 0) if o2 else None,
        "OII_3729": pack(o2, 1) if o2 else None,
    }
    out["lines"] = lines
    out["oii_covered"] = o2 is not None

    # specutils.fit_lines on rest-frame H-beta window (talk stack; used for panel A)
    wr, fl = gal["wave_rest"], gal["flux"]
    mhb = (wr > 4835) & (wr < 4890)
    spec_win = Spectrum(
        flux=fl[mhb] * u.Unit("1e-17 erg / (s cm2 Angstrom)"),
        spectral_axis=wr[mhb] * u.AA,
    )
    g_init = models.Gaussian1D(
        amplitude=max(float(np.max(fl[mhb]) - np.median(fl[mhb])), 1.0),
        mean=REST["H_beta"],
        stddev=1.8,
    ) + models.Linear1D(slope=0.0, intercept=float(np.median(fl[mhb])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_spec = fit_lines(spec_win, g_init, window=None)
    out["specutils_hbeta_mean_A"] = float(g_spec.mean_0.value)
    out["specutils_hbeta_amp"] = float(g_spec.amplitude_0.value)

    # SPZLINE cross-check (observed-frame LINEAREA)
    spz_map = {
        "H_beta": "H_beta",
        "OIII_4959": "[O_III] 4959",
        "OIII_5007": "[O_III] 5007",
        "H_alpha": "H_alpha",
        "NII_6583": "[N_II] 6583",
    }
    cross = {}
    for k, spn in spz_map.items():
        ours = lines[k]
        sp = gal["spzlines"].get(spn)
        if ours is None or sp is None:
            continue
        sp_area, sp_err = sp["area"], sp["area_err"]
        rel = None
        if sp_area > 5 and sp_err > 0:
            rel = abs(ours["area"] - sp_area) / max(abs(sp_area), 1e-6)
        cross[k] = {
            "ours": ours["area"],
            "ours_err": ours["area_err"],
            "spz": sp_area,
            "spz_err": sp_err,
            "rel_abs_diff": rel,
            "mu_rest": ours["mu_rest"],
        }
    out["spz_crosscheck"] = cross

    mass = fiber_log_mstar(gal["wave_rest"], gal["flux"], z)
    out["mass"] = mass
    return out, (hb, o3, ha, o2)


def mc_abundance(meas, atomic, n=N_MC_OH):
    L = meas["lines"]
    need = ["H_beta", "H_alpha", "OIII_5007", "NII_6583"]
    for k in need:
        assert L[k] is not None and L[k]["area"] > 0, k

    def draw(key):
        a, e = L[key]["area"], L[key]["area_err"]
        x = RNG.normal(a, e, size=n)
        return np.clip(x, 1e-6, None)

    hb, ha = draw("H_beta"), draw("H_alpha")
    o3 = draw("OIII_5007")
    o3b = draw("OIII_4959") if L["OIII_4959"] is not None else np.full(n, np.nan)
    nii = draw("NII_6583")
    have_o2 = L["OII_3726"] is not None and L["OII_3729"] is not None
    if have_o2:
        o2 = draw("OII_3726") + draw("OII_3729")
        o2_3726, o2_3729 = draw("OII_3726"), draw("OII_3729")
    else:
        o2 = o2_3726 = o2_3729 = None

    case_b = atomic["case_b_ha_hb"]
    corr1 = atomic["corr1"]
    ratio = ha / hb
    # Unphysical decrement (stellar H-beta absorption filling) cannot be used as dust.
    absorption_flag = float(np.median(ratio)) > 6.0  # Case B is ~2.86
    c = np.zeros(n)
    if not absorption_flag:
        ok_dec = ratio > case_b
        c[ok_dec] = np.log(ratio[ok_dec] / case_b) / np.log(corr1[4861] / corr1[6563])
        c = np.clip(c, 0.0, 2.0)

    def corr(arr, wave):
        return arr * (corr1[wave] ** c)

    hb_c, ha_c = corr(hb, 4861), corr(ha, 6563)
    o3_c, o3b_c = corr(o3, 5007), corr(o3b, 4959)
    nii_c = corr(nii, 6583)

    fac = atomic["factors"]
    post = {}
    for te_tag in ("10kK", "12kK"):
        o3h = fac[f"O3_5007_{te_tag}"] * (o3_c / hb_c)
        if have_o2:
            o2_c26 = corr(o2_3726, 3727)
            o2_c29 = corr(o2_3729, 3727)
            o2h = fac[f"O2_3726_{te_tag}"] * (o2_c26 / hb_c) + fac[f"O2_3729_{te_tag}"] * (
                o2_c29 / hb_c
            )
            oh = o3h + o2h
        else:
            o2h = np.full(n, np.nan)
            oh = o3h  # lower limit (no O+)
        post[te_tag] = {
            "Oplusplus_H": o3h,
            "Oplus_H": o2h,
            "OH": oh,
            "oh12": 12.0 + np.log10(np.clip(oh, 1e-30, None)),
        }

    o3n2_oh, o3n2 = pp04_o3n2(o3_c, hb_c, nii_c, ha_c)
    n2_oh, n2 = pp04_n2(nii_c, ha_c)

    def pct(a):
        a = np.asarray(a, dtype=np.float64)
        a = a[np.isfinite(a)]
        return {
            "median": float(np.median(a)),
            "p16": float(np.percentile(a, 16)),
            "p84": float(np.percentile(a, 84)),
        }

    c_med, ratio_med = c_hbeta_from_decrement(
        float(np.median(ha)), float(np.median(hb)), case_b, corr1
    )
    result = {
        "n_mc": n,
        "case_b_ha_hb": case_b,
        "ha_over_hb_obs_median": float(np.median(ratio)),
        "c_hbeta_median": float(np.median(c)),
        "c_hbeta_p16": float(np.percentile(c, 16)),
        "c_hbeta_p84": float(np.percentile(c, 84)),
        "balmer_decrement_unphysical": absorption_flag,
        "oii_used": have_o2,
        "ionic_note": (
            "PyNeb Atom('O',3)/Atom('O',2) getIonAbundance at fixed Te, ne=100 cm^-3; "
            "no auroral [O III] 4363 so Te is assumed, not measured. "
            + ("O/H = O+ + O++ (no extra ICF)." if have_o2 else "No [O II] 3727 coverage: O/H = O++ only (lower limit).")
        ),
        "pyneb_Te_10kK_oh12": pct(post["10kK"]["oh12"]),
        "pyneb_Te_12kK_oh12": pct(post["12kK"]["oh12"]),
        "pyneb_Te_10kK_Oplusplus": pct(12.0 + np.log10(np.clip(post["10kK"]["Oplusplus_H"], 1e-30, None))),
        "pp04_o3n2_oh12": pct(o3n2_oh),
        "pp04_n2_oh12": pct(n2_oh),
        "o3n2_median": float(np.median(o3n2)),
        "n2_median": float(np.median(n2)),
        "samples_o3n2": o3n2_oh,
        "samples_ionic_10kK": post["10kK"]["oh12"],
        "samples_ionic_12kK": post["12kK"]["oh12"],
        "samples_n2": n2_oh,
    }
    # headline metallicity: PP04 O3N2 (reddening-insensitive ratio of ratios)
    result["headline_oh12"] = result["pp04_o3n2_oh12"]
    result["headline_scale"] = "Pettini & Pagel 2004 O3N2"
    return result


def gce_models(mu, y=Y_OXYGEN, eta=ETA_WIND, R=R_RETURN):
    mu = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, 0.999)
    closed = y * np.log(1.0 / mu)
    accretion = y * (1.0 - np.exp(-(1.0 - mu) / mu))  # Larson constant-Mg infall
    leaky = (y / (1.0 + eta)) * np.log(1.0 / mu)
    # gas regulator / bathtub (Lilly+2013 style): Z = y/(1+η) * M_star/M_gas
    regulator = (y / (1.0 + eta)) * (1.0 - mu) / mu
    return {
        "closed_box": oh_from_Z(closed),
        "accretion": oh_from_Z(accretion),
        "leaky_box": oh_from_Z(leaky),
        "gas_regulator": oh_from_Z(regulator),
    }


def gce_mc(n=N_MC_GCE):
    mu_grid = np.linspace(0.50, 0.97, 48)
    tracks = {k: np.zeros((n, mu_grid.size)) for k in ("closed_box", "accretion", "leaky_box", "gas_regulator")}
    y_s = np.clip(RNG.normal(Y_OXYGEN, 0.0008, n), 0.003, 0.012)
    eta_s = np.clip(RNG.normal(ETA_WIND, 0.55, n), 0.8, 8.0)
    mu_leo = np.clip(RNG.normal(LEO_A["mu_gas"], 0.04, n), 0.55, 0.96)
    at_leo = {k: np.zeros(n) for k in tracks}
    for i in range(n):
        m = gce_models(mu_grid, y=y_s[i], eta=eta_s[i])
        for k in tracks:
            tracks[k][i] = m[k]
        m_leo = gce_models(np.array([mu_leo[i]]), y=y_s[i], eta=eta_s[i])
        for k in tracks:
            at_leo[k][i] = m_leo[k][0]
    med = {k: np.median(tracks[k], axis=0) for k in tracks}
    p16 = {k: np.percentile(tracks[k], 16, axis=0) for k in tracks}
    p84 = {k: np.percentile(tracks[k], 84, axis=0) for k in tracks}
    at_stats = {}
    for k in tracks:
        a = at_leo[k]
        at_stats[k] = {
            "median": float(np.median(a)),
            "p16": float(np.percentile(a, 16)),
            "p84": float(np.percentile(a, 84)),
            "abs_offset_from_leo": float(abs(np.median(a) - LEO_A["oh12"])),
        }
    # talk takeaway: leaky-box / regulator beat closed-box / accretion for Leo A
    assert at_stats["leaky_box"]["abs_offset_from_leo"] < at_stats["closed_box"]["abs_offset_from_leo"]
    assert at_stats["gas_regulator"]["abs_offset_from_leo"] < at_stats["accretion"]["abs_offset_from_leo"]
    return {
        "mu_grid": mu_grid,
        "tracks": tracks,
        "median": med,
        "p16": p16,
        "p84": p84,
        "at_leo_mu": at_stats,
        "n": n,
        "y_oxygen": Y_OXYGEN,
        "eta": ETA_WIND,
        "R_return": R_RETURN,
        "mu_prior_mean": LEO_A["mu_gas"],
        "mu_prior_std": 0.04,
    }


def spz_ok(cross, key, rel_tol, center, center_tol=2.0):
    c = cross[key]
    assert abs(c["mu_rest"] - center) < center_tol, (key, c["mu_rest"], center)
    if c["rel_abs_diff"] is not None and c["spz"] > 20 and c["spz_err"] > 0:
        # H-alpha blend can differ vs SDSS stellar-continuum pipeline; keep a looser cap
        assert c["rel_abs_diff"] < rel_tol, (key, c)


def make_chart(gals_meas, gals_oh, gce, gal_raw):
    fig = plt.figure(figsize=(12.4, 10.2), dpi=160)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32, left=0.07, right=0.98, top=0.93, bottom=0.08)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "SDSS DR17 star-forming / starburst spectra: Gaussian1D lines, PyNeb O/H, Tremonti MZR, GCE toys",
        fontsize=11,
        y=0.98,
    )

    # ---- A: rest-frame 4800-5050 + Gaussian1D fits ----
    colors = {"STARFORMING": "#1f77b4", "STARBURST": "#d62728"}
    offsets = {"STARFORMING": 100.0, "STARBURST": 0.0}
    labels = {
        "STARFORMING": "266-51630-1  STARFORMING  z=0.0212  (+100)",
        "STARBURST": "275-51910-275  STARBURST  z=0.1067",
    }
    for gal, meas in zip(gal_raw, gals_meas):
        sub = gal["subclass"]
        wr, fl = gal["wave_rest"], gal["flux"]
        off = offsets[sub]
        m = (wr > 4800) & (wr < 5055)
        axA.plot(wr[m], fl[m] + off, color=colors[sub], lw=0.95, label=labels[sub])
        L = meas["lines"]
        z = gal["z"]
        for key, ls, lw in (
            ("H_beta", "--", 1.35),
            ("OIII_4959", "-.", 1.15),
            ("OIII_5007", "--", 1.35),
        ):
            row = L[key]
            if row is None:
                continue
            wgrid = np.linspace(row["mu_rest"] - 14, row["mu_rest"] + 14, 250)
            sig_rest = row["sig_obs"] / (1.0 + z)
            g = row["amp"] * np.exp(-0.5 * ((wgrid - row["mu_rest"]) / sig_rest) ** 2)
            cont = row["intercept"] + row["slope"] * wgrid * (1.0 + z)
            axA.plot(wgrid, g + cont + off, color="0.1", lw=lw, ls=ls)
    axA.plot([], [], color="0.1", lw=1.3, ls="--", label="Gaussian1D + linear continuum")
    axA.set_xlim(4800, 5055)
    axA.set_ylim(-8, 280)
    axA.set_xlabel(r"rest wavelength ($\mathrm{\AA}$)", fontsize=10)
    axA.set_ylabel(r"$F_\lambda$  ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$) + offset", fontsize=9)
    axA.set_title(r"A. Real SDSS DR17 spectra + Gaussian1D  (H$\beta$, [O III] 4959/5007)", fontsize=10)
    axA.legend(fontsize=7.3, loc="upper left", frameon=True, borderaxespad=0.35)
    for x in (REST["H_beta"], REST["OIII_4959"], REST["OIII_5007"]):
        axA.axvline(x, color="0.55", ls=":", lw=0.7, zorder=0)
    axA.text(REST["H_beta"] - 18, 72, r"H$\beta$", fontsize=8, color="0.2")
    axA.text(REST["OIII_4959"] - 6, 48, "4959", fontsize=8, color="0.2")
    axA.text(REST["OIII_5007"] + 6, 78, "5007", fontsize=8, color="0.2")

    # ---- B: 2000-draw posteriors ----
    bins = np.linspace(7.7, 9.15, 40)
    for meas, oh, sub in zip(gals_meas, gals_oh, [g["subclass"] for g in gal_raw]):
        samp = oh["samples_o3n2"]
        axB.hist(
            samp,
            bins=bins,
            density=True,
            histtype="stepfilled",
            alpha=0.38,
            color=colors[sub],
            label=f"{sub}  PP04 O3N2  {oh['pp04_o3n2_oh12']['median']:.2f}",
        )
        axB.hist(samp, bins=bins, density=True, histtype="step", color=colors[sub], lw=1.5)
        axB.axvline(oh["pp04_o3n2_oh12"]["median"], color=colors[sub], ls="-", lw=1.4)
        if sub == "STARBURST":
            ionic = oh["samples_ionic_10kK"]
            ionic = ionic[np.isfinite(ionic)]
            axB.hist(
                ionic,
                bins=bins,
                density=True,
                histtype="step",
                color=colors[sub],
                lw=1.3,
                ls="--",
                label=f"STARBURST  PyNeb ionic Te=10kK  {oh['pyneb_Te_10kK_oh12']['median']:.2f}",
            )
    axB.set_xlabel(r"$12+\log(\mathrm{O/H})$", fontsize=10)
    axB.set_ylabel("density of 2000 MC draws", fontsize=10)
    axB.set_title("B. Oxygen abundance: PP04 O3N2 (both) + PyNeb ionic (starburst)", fontsize=10)
    axB.legend(fontsize=7.2, loc="upper left", frameon=True)
    axB.set_xlim(7.7, 9.15)

    # ---- C: Tremonti MZR ----
    logm = np.linspace(6.4, 11.4, 200)
    oh_t = tremonti_mzr(logm)
    axC.plot(logm, oh_t, color="0.15", lw=2.0, label="Tremonti et al. 2004 MZR")
    axC.fill_between(logm, oh_t - 0.10, oh_t + 0.10, color="0.15", alpha=0.08, label="T04  0.10 dex band")
    # original T04 range ~8.5-11.5
    axC.axvspan(6.4, 8.5, color="0.85", alpha=0.35, zorder=0)
    axC.text(7.45, 9.25, "T04 fitted range\nstarts at log M*~8.5", fontsize=7.5, color="0.3", ha="center")
    # Leo A
    axC.scatter(
        [LEO_A["log_mstar"]],
        [LEO_A["oh12"]],
        marker="*",
        s=220,
        color="k",
        zorder=5,
        label=rf"Leo A  (talk)  log $M_*$={LEO_A['log_mstar']},  $12+\log$(O/H)={LEO_A['oh12']}",
    )
    for gal, meas, oh in zip(gal_raw, gals_meas, gals_oh):
        sub = gal["subclass"]
        x = meas["mass"]["log_mstar_fiber"]
        y = oh["headline_oh12"]["median"]
        ylo = y - oh["headline_oh12"]["p16"]
        yhi = oh["headline_oh12"]["p84"] - y
        axC.errorbar(
            [x],
            [y],
            xerr=[[0.30], [0.30]],
            yerr=[[ylo], [yhi]],
            fmt="o",
            ms=8,
            color=colors[sub],
            ecolor=colors[sub],
            capsize=3,
            label=rf"{sub} fiber $M_*$  PP04 O3N2={y:.2f}",
            zorder=6,
        )
    axC.set_xlim(6.4, 11.4)
    axC.set_ylim(7.0, 9.45)
    axC.set_xlabel(r"$\log_{10}(M_* / M_\odot)$  (Leo A: literature; SDSS: fiber proxy $\pm 0.3$ dex)", fontsize=9)
    axC.set_ylabel(r"$12+\log(\mathrm{O/H})$", fontsize=10)
    axC.set_title("C. Mass–metallicity: T04 MZR + 2 real SDSS galaxies + Leo A", fontsize=10)
    axC.text(
        8.70,
        8.08,
        "PP04 O3N2 scale is\n~0.40 dex below T04 R23",
        fontsize=7.5,
        color="0.3",
        ha="left",
        va="bottom",
    )
    axC.legend(fontsize=6.8, loc="lower right", frameon=True)

    # ---- D: GCE tracks vs Leo A ----
    mu = gce["mu_grid"]
    col_m = {
        "closed_box": "#7f7f7f",
        "accretion": "#ff7f0e",
        "leaky_box": "#2ca02c",
        "gas_regulator": "#9467bd",
    }
    nice = {
        "closed_box": "closed-box  $Z=y\\,\\ln(1/\\mu)$",
        "accretion": "accretion (const $M_g$ infall)",
        "leaky_box": r"leaky-box  $Z=y/(1+\eta)\,\ln(1/\mu)$",
        "gas_regulator": "gas-regulator (in + out + SF)",
    }
    show = 120
    idx = RNG.choice(gce["n"], size=show, replace=False)
    for k in col_m:
        for i in idx:
            axD.plot(mu, gce["tracks"][k][i], color=col_m[k], alpha=0.06, lw=0.7)
        axD.plot(mu, gce["median"][k], color=col_m[k], lw=2.2, label=nice[k])
    axD.scatter(
        [LEO_A["mu_gas"]],
        [LEO_A["oh12"]],
        marker="*",
        s=260,
        color="k",
        zorder=6,
        label=rf"Leo A  $\mu$={LEO_A['mu_gas']},  $12+\log$(O/H)={LEO_A['oh12']}",
    )
    axD.set_xlim(0.50, 0.97)
    axD.set_ylim(6.6, 9.2)
    axD.set_xlabel(r"gas fraction  $\mu = M_{\mathrm{gas}} / (M_{\mathrm{gas}}+M_*)$", fontsize=10)
    axD.set_ylabel(r"$12+\log(\mathrm{O/H})$", fontsize=10)
    axD.set_title(r"D. 1000 MC GCE tracks  (Gaussian $\mu$ prior around Leo A)", fontsize=10)
    axD.legend(fontsize=6.8, loc="lower left", frameon=True)
    axD.invert_xaxis()

    for ax in (axA, axB, axC, axD):
        ax.tick_params(labelsize=9)
        for s in ax.spines.values():
            s.set_linewidth(0.8)

    out = ART / "row41_observational_astrophysics_fits_pyneb.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def main():
    p_sf = DATA / "sdss_spec_0266_51630_0001.fits"
    p_sb = DATA / "sdss_spec_0275_51910_0275.fits"
    assert p_sf.is_file() and p_sb.is_file()

    gal_sf = load_sdss(p_sf)
    gal_sb = load_sdss(p_sb)
    assert gal_sf["cls"] == "GALAXY" and gal_sf["subclass"] == "STARFORMING"
    assert gal_sb["cls"] == "GALAXY" and gal_sb["subclass"] == "STARBURST"
    assert abs(gal_sf["z"] - 0.02122) < 1e-4
    assert abs(gal_sb["z"] - 0.10670) < 1e-4
    assert gal_sf["n_pix"] == 3818 and gal_sb["n_pix"] == 3820
    assert type(gal_sf["spectrum"]).__name__ in ("Spectrum", "Spectrum1D")
    # [O II] 3727 is blueward of the SF galaxy rest-frame start
    assert gal_sf["wave_rest"][0] > 3728, gal_sf["wave_rest"][0]
    assert gal_sb["wave_rest"][0] < 3720

    atomic = pyneb_setup()
    assert 2.80 < atomic["case_b_ha_hb"] < 2.90

    meas_sf, _ = measure_galaxy(gal_sf, atomic)
    meas_sb, _ = measure_galaxy(gal_sb, atomic)

    for meas, rest_tol in ((meas_sf, 2.5), (meas_sb, 2.5)):
        for key, cen, rel in (
            ("H_beta", REST["H_beta"], 0.45),
            ("OIII_5007", REST["OIII_5007"], 0.40),
            ("H_alpha", REST["H_alpha"], 0.45),
            ("NII_6583", REST["NII_6583"], 0.40),
        ):
            spz_ok(meas["spz_crosscheck"], key, rel, cen, rest_tol)
        assert meas["lines"]["H_beta"]["area"] > 5
        assert meas["lines"]["OIII_5007"]["area"] > 10
        assert meas["lines"]["H_alpha"]["area"] > 50

    assert meas_sf["oii_covered"] is False
    assert meas_sb["oii_covered"] is True
    assert meas_sb["lines"]["OII_3726"]["area"] + meas_sb["lines"]["OII_3729"]["area"] > 100

    # specutils H-beta centroid
    assert abs(meas_sb["specutils_hbeta_mean_A"] - REST["H_beta"]) < 3.0

    oh_sf = mc_abundance(meas_sf, atomic, N_MC_OH)
    oh_sb = mc_abundance(meas_sb, atomic, N_MC_OH)
    # starburst should be reddened (Ha/Hb > Case B); SF H-beta is absorption-filled
    assert oh_sb["ha_over_hb_obs_median"] > atomic["case_b_ha_hb"]
    assert oh_sb["c_hbeta_median"] > 0.1
    assert oh_sf["balmer_decrement_unphysical"] is True
    assert oh_sf["c_hbeta_median"] == 0.0
    # O3N2 in the PP04 validity ballpark
    for oh in (oh_sf, oh_sb):
        assert 7.8 < oh["pp04_o3n2_oh12"]["median"] < 9.1
        assert oh["pp04_o3n2_oh12"]["p84"] > oh["pp04_o3n2_oh12"]["p16"]

    gce = gce_mc(N_MC_GCE)

    chart = make_chart([meas_sf, meas_sb], [oh_sf, oh_sb], gce, [gal_sf, gal_sb])

    def slim_lines(lines):
        out = {}
        for k, v in lines.items():
            if v is None:
                out[k] = None
            else:
                out[k] = {
                    kk: v[kk]
                    for kk in ("area", "area_err", "mu_rest", "sig_obs", "amp", "n_pix", "cont_at_mu")
                    if kk in v
                }
        return out

    def slim_oh(oh):
        skip = {"samples_o3n2", "samples_ionic_10kK", "samples_ionic_12kK", "samples_n2"}
        return {k: v for k, v in oh.items() if k not in skip}

    runtime = time.perf_counter() - START
    metrics = {
        "real_data": True,
        "data_files": [gal_sf["file"], gal_sb["file"]],
        "data_dir": str(DATA),
        "n_mc_pyneb": N_MC_OH,
        "n_mc_gce": N_MC_GCE,
        "case_b_ha_hb_Te10kK_ne100": atomic["case_b_ha_hb"],
        "leo_a": LEO_A,
        "tremonti_mzr": {
            "equation": "12+log(O/H) = -1.492 + 1.847 logM - 0.08026 (logM)^2",
            "at_logM_6p8": float(tremonti_mzr(6.8)),
            "at_sf_fiber_M": float(tremonti_mzr(meas_sf["mass"]["log_mstar_fiber"])),
            "at_sb_fiber_M": float(tremonti_mzr(meas_sb["mass"]["log_mstar_fiber"])),
        },
        "gce": {
            "y_oxygen_mass_fraction": Y_OXYGEN,
            "eta_mass_loading": ETA_WIND,
            "R_return": R_RETURN,
            "X_hydrogen": X_HYDROGEN,
            "at_leo_mu": gce["at_leo_mu"],
            "closed_minus_leo_dex": gce["at_leo_mu"]["closed_box"]["median"] - LEO_A["oh12"],
            "accretion_minus_leo_dex": gce["at_leo_mu"]["accretion"]["median"] - LEO_A["oh12"],
            "leaky_minus_leo_dex": gce["at_leo_mu"]["leaky_box"]["median"] - LEO_A["oh12"],
            "regulator_minus_leo_dex": gce["at_leo_mu"]["gas_regulator"]["median"] - LEO_A["oh12"],
        },
        "starforming": {
            "header": gal_sf["header"],
            "class": gal_sf["cls"],
            "subclass": gal_sf["subclass"],
            "z": gal_sf["z"],
            "z_err": gal_sf["z_err"],
            "n_pix": gal_sf["n_pix"],
            "sn_median_all": gal_sf["sn_median_all"],
            "wave_rest_min_A": float(gal_sf["wave_rest"][0]),
            "wave_rest_max_A": float(gal_sf["wave_rest"][-1]),
            "specutils_class": type(gal_sf["spectrum"]).__name__,
            "specutils_hbeta_mean_A": meas_sf["specutils_hbeta_mean_A"],
            "mass": meas_sf["mass"],
            "lines": slim_lines(meas_sf["lines"]),
            "spz_crosscheck": meas_sf["spz_crosscheck"],
            "oii_covered": meas_sf["oii_covered"],
            "abundance": slim_oh(oh_sf),
        },
        "starburst": {
            "header": gal_sb["header"],
            "class": gal_sb["cls"],
            "subclass": gal_sb["subclass"],
            "z": gal_sb["z"],
            "z_err": gal_sb["z_err"],
            "n_pix": gal_sb["n_pix"],
            "sn_median_all": gal_sb["sn_median_all"],
            "wave_rest_min_A": float(gal_sb["wave_rest"][0]),
            "wave_rest_max_A": float(gal_sb["wave_rest"][-1]),
            "specutils_class": type(gal_sb["spectrum"]).__name__,
            "specutils_hbeta_mean_A": meas_sb["specutils_hbeta_mean_A"],
            "mass": meas_sb["mass"],
            "lines": slim_lines(meas_sb["lines"]),
            "spz_crosscheck": meas_sb["spz_crosscheck"],
            "oii_covered": meas_sb["oii_covered"],
            "abundance": slim_oh(oh_sb),
        },
        "chart_png": "artifacts/row41_observational_astrophysics_fits_pyneb.png",
        "not_reproduced": [
            "Real VLT/VIMOS IFS cube of Leo A (not in the local cache; talk product).",
            "Direct Te from auroral [O III] 4363 (SDSS fibers lack high-S/N 4363).",
            "Total (Petrosian) stellar masses from SDSS photometry (headers have no mag; fiber M* proxy used).",
        ],
        "runtime_s": runtime,
    }
    with open(ART / "level2_metrics.json", "w") as f:
        json.dump(_j(metrics), f, indent=2)

    print("LEVEL2 DEEP DIVE SUMMARY")
    print(f"  SF  {meas_sf['id']}  z={gal_sf['z']:.5f}  logM_fiber={meas_sf['mass']['log_mstar_fiber']:.3f}")
    print(f"      PP04 O3N2 12+log(O/H)={oh_sf['pp04_o3n2_oh12']['median']:.3f} "
          f"[{oh_sf['pp04_o3n2_oh12']['p16']:.3f},{oh_sf['pp04_o3n2_oh12']['p84']:.3f}]")
    print(f"      Ha/Hb={oh_sf['ha_over_hb_obs_median']:.2f}  cHbeta={oh_sf['c_hbeta_median']:.3f}  "
          f"absorption_flag={oh_sf['balmer_decrement_unphysical']}")
    print(f"  SB  {meas_sb['id']}  z={gal_sb['z']:.5f}  logM_fiber={meas_sb['mass']['log_mstar_fiber']:.3f}")
    print(f"      PP04 O3N2 12+log(O/H)={oh_sb['pp04_o3n2_oh12']['median']:.3f} "
          f"[{oh_sb['pp04_o3n2_oh12']['p16']:.3f},{oh_sb['pp04_o3n2_oh12']['p84']:.3f}]")
    print(f"      PyNeb Te=10kK {oh_sb['pyneb_Te_10kK_oh12']['median']:.3f}  "
          f"Ha/Hb={oh_sb['ha_over_hb_obs_median']:.2f}  cHbeta={oh_sb['c_hbeta_median']:.3f}")
    print(f"  Leo A offsets (dex): closed={metrics['gce']['closed_minus_leo_dex']:.3f}  "
          f"accretion={metrics['gce']['accretion_minus_leo_dex']:.3f}  "
          f"leaky={metrics['gce']['leaky_minus_leo_dex']:.3f}  "
          f"regulator={metrics['gce']['regulator_minus_leo_dex']:.3f}")
    print(f"  chart {chart}")
    print(f"  runtime={runtime:.2f}s")
    assert runtime < 120
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
