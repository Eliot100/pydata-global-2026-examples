#!/usr/bin/env python3
"""Level 1 toy — fair-coin sequential HDI+ROPE vs PitG vs DPitG vs peeking NHST.

Talk: Eyal Kazin, "Don't Stop 'til You Get Enough — Precision Is the Goal"
(PyData Global 2026). Conjugate Beta(1+heads, 1+tails) posterior; 95% HDI.

The Monte Carlo uses the Bernstein–von Mises / Appendix-C normal HDI surrogate
(mean ± z σ of the Beta posterior). The hand-picked sequence uses the exact
shortest-interval HDI (minimise F^{-1}(ℓ+0.95) − F^{-1}(ℓ) over ℓ in [0, 0.05]).

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
from scipy.special import bdtr, betaincinv
from scipy.stats import norm

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

THETA_TRUE = 0.5
THETA_NULL = 0.5
ROPE_LO = 0.45
ROPE_HI = 0.55
OMEGA = 0.08
CRED = 0.95
Z_STAR = float(norm.ppf(0.5 + CRED / 2.0))  # 1.959963...
N_MIN = 30
N_MAX = 1500
M_MC = 5000
SEED_MC = 26
N_MAX_NHST_EXT = 12_000
M_NHST_EXT = 250
SEED_NHST_EXT = 2608


def n_goal_bernoulli(theta: float, omega: float, z: float = Z_STAR) -> float:
    """Eq. 8 / Table 2: Ngoal = 4 z^2 θ(1-θ) / ω^2 − 1 (Beta variance, −1 correction)."""
    return 4.0 * z * z * theta * (1.0 - theta) / (omega * omega) - 1.0


def beta_hdi_exact(a: np.ndarray, b: np.ndarray, cred: float = CRED, n_grid: int = 25):
    """Shortest interval containing `cred` mass for unimodal Beta (HDIofICDF)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scalar = a.ndim == 0
    a = np.atleast_1d(a)
    b = np.atleast_1d(b)
    alpha = 1.0 - cred
    ells = np.linspace(0.0, alpha, n_grid)
    lo = betaincinv(a[:, None], b[:, None], ells[None, :])
    hi = betaincinv(a[:, None], b[:, None], (ells + cred)[None, :])
    width = hi - lo
    j = np.nanargmin(width, axis=1)
    i = np.arange(a.size)
    out_lo, out_hi = lo[i, j], hi[i, j]
    if scalar:
        return float(out_lo[0]), float(out_hi[0])
    return out_lo, out_hi


def beta_hdi_normal(a: np.ndarray, b: np.ndarray, z: float = Z_STAR):
    """Normal HDI surrogate: posterior mean ± z σ of Beta(a, b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mu = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1.0))
    sig = np.sqrt(var)
    return mu - z * sig, mu + z * sig, mu


def decide(lo: np.ndarray, hi: np.ndarray, rope_lo: float = ROPE_LO, rope_hi: float = ROPE_HI):
    inside = (lo >= rope_lo) & (hi <= rope_hi)
    outside = (hi < rope_lo) | (lo > rope_hi)
    return inside, outside, inside | outside


def first_stop_1d(mask: np.ndarray, default: int) -> int:
    return int(mask.argmax()) if mask.any() else default


def scan_sequence(tosses: np.ndarray, hdi: str = "normal") -> dict:
    """Apply the three precision rules + peeking NHST to one Bernoulli sequence."""
    n_max = int(tosses.size)
    n = np.arange(1, n_max + 1)
    heads = np.cumsum(tosses.astype(np.int32))
    a = 1.0 + heads
    b = 1.0 + (n - heads)
    if hdi == "exact":
        lo, hi = beta_hdi_exact(a, b)
        mu = a / (a + b)
    else:
        lo, hi, mu = beta_hdi_normal(a, b)
    width = hi - lo
    inside, outside, conclusive = decide(lo, hi)
    prec = width <= OMEGA
    n_idx = n - 1  # 0-based

    hdi_mask = conclusive & (n >= N_MIN)
    pitg_mask = prec
    dpitg_mask = prec & conclusive
    i_h = first_stop_1d(hdi_mask, n_max - 1)
    i_p = first_stop_1d(pitg_mask, n_max - 1)
    i_d = first_stop_1d(dpitg_mask, n_max - 1)

    def verdict_at(i: int, stopped: bool) -> str:
        if not stopped:
            return "inconclusive"
        if inside[i]:
            return "accept"
        if outside[i]:
            return "reject"
        return "inconclusive"

    kmin = np.minimum(heads, n - heads)
    pval = np.minimum(1.0, 2.0 * bdtr(kmin, n, 0.5))
    nhst_mask = (n >= N_MIN) & (pval < 0.05)
    i_n = first_stop_1d(nhst_mask, n_max - 1)

    return {
        "n": n,
        "heads": heads,
        "mu": mu,
        "lo": lo,
        "hi": hi,
        "width": width,
        "pval": pval,
        "hdi_rope": {
            "n_stop": int(n[i_h]),
            "verdict": verdict_at(i_h, hdi_mask.any()),
            "mu": float(mu[i_h]),
            "hdi": [float(lo[i_h]), float(hi[i_h])],
            "width": float(width[i_h]),
        },
        "pitg": {
            "n_stop": int(n[i_p]),
            "verdict": verdict_at(i_p, pitg_mask.any()),
            "mu": float(mu[i_p]),
            "hdi": [float(lo[i_p]), float(hi[i_p])],
            "width": float(width[i_p]),
        },
        "dpitg": {
            "n_stop": int(n[i_d]),
            "verdict": verdict_at(i_d, dpitg_mask.any()),
            "mu": float(mu[i_d]),
            "hdi": [float(lo[i_d]), float(hi[i_d])],
            "width": float(width[i_d]),
        },
        "nhst": {
            "n_stop": int(n[i_n]) if nhst_mask.any() else n_max,
            "verdict": "reject" if nhst_mask.any() else "inconclusive",
            "pval": float(pval[i_n]),
        },
    }


def find_illustrative(rng: np.random.Generator, n_try: int = 800) -> tuple[np.ndarray, dict, int]:
    """Search for a talk-like path: early HDI+ROPE reject, PitG straddle, DPitG accept."""
    best = None
    for seed in range(n_try):
        local = np.random.default_rng(seed)
        tosses = local.integers(0, 2, size=N_MAX, dtype=np.int8)
        res = scan_sequence(tosses, hdi="normal")
        ok = (
            res["hdi_rope"]["verdict"] == "reject"
            and 80 <= res["hdi_rope"]["n_stop"] <= 250
            and res["pitg"]["verdict"] == "inconclusive"
            and res["dpitg"]["verdict"] == "accept"
        )
        if not ok:
            continue
        dist = abs(res["hdi_rope"]["n_stop"] - 126)
        if best is None or dist < best[0]:
            best = (dist, tosses, res, seed)
            if dist <= 8:
                break
    if best is None:
        # Fallback: any HDI+ROPE false reject on a fair coin.
        tosses = rng.integers(0, 2, size=N_MAX, dtype=np.int8)
        res = scan_sequence(tosses, hdi="normal")
        return tosses, res, -1
    return best[1], best[2], best[3]


def _rates(verdicts: np.ndarray) -> dict:
    out = {}
    for lab in ("accept", "reject", "inconclusive"):
        out[lab] = float((verdicts == lab).mean())
        out[f"n_{lab}"] = int((verdicts == lab).sum())
    return out


def _stop_stats(n_stop: np.ndarray) -> dict:
    return {
        "mean": float(n_stop.mean()),
        "median": float(np.median(n_stop)),
        "q25": float(np.quantile(n_stop, 0.25)),
        "q75": float(np.quantile(n_stop, 0.75)),
        "min": int(n_stop.min()),
        "max": int(n_stop.max()),
    }


def run_monte_carlo(rng: np.random.Generator) -> dict:
    tosses = rng.integers(0, 2, size=(M_MC, N_MAX), dtype=np.int8)
    heads = np.cumsum(tosses, axis=1, dtype=np.int16)
    n = np.arange(1, N_MAX + 1, dtype=np.int32)
    a = 1.0 + heads.astype(np.float32)
    b = 1.0 + (n[None, :] - heads).astype(np.float32)
    mu = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1.0))
    sig = np.sqrt(var)
    lo = mu - np.float32(Z_STAR) * sig
    hi = mu + np.float32(Z_STAR) * sig
    width = hi - lo
    inside = (lo >= ROPE_LO) & (hi <= ROPE_HI)
    outside = (hi < ROPE_LO) | (lo > ROPE_HI)
    conclusive = inside | outside
    prec = width <= OMEGA

    hdi_mask = conclusive.copy()
    hdi_mask[:, : N_MIN - 1] = False
    pitg_mask = prec
    dpitg_mask = prec & conclusive

    def batch_stop(mask: np.ndarray):
        any_m = mask.any(axis=1)
        idx = np.where(any_m, mask.argmax(axis=1), N_MAX - 1)
        rows = np.arange(M_MC)
        verdict = np.full(M_MC, "inconclusive", dtype=object)
        verdict[any_m & inside[rows, idx]] = "accept"
        verdict[any_m & outside[rows, idx]] = "reject"
        n_stop = idx + 1
        n_stop = np.where(any_m, n_stop, N_MAX)
        return n_stop, verdict

    n_hdi, v_hdi = batch_stop(hdi_mask)
    n_pitg, v_pitg = batch_stop(pitg_mask)
    n_dp, v_dp = batch_stop(dpitg_mask)

    kmin = np.minimum(heads, n[None, :] - heads)
    pval = np.minimum(1.0, 2.0 * bdtr(kmin, n[None, :], 0.5))
    nhst_mask = (n[None, :] >= N_MIN) & (pval < 0.05)
    n_nhst, v_nhst = batch_stop(nhst_mask)
    # NHST cannot accept the null.
    v_nhst = np.where(v_nhst == "accept", "inconclusive", v_nhst)
    v_nhst = np.where(nhst_mask.any(axis=1), "reject", "inconclusive")
    n_nhst = np.where(nhst_mask.any(axis=1), nhst_mask.argmax(axis=1) + 1, N_MAX)

    # Cumulative reject fraction at each n (for the chart).
    def cum_reject(n_stop: np.ndarray, verdict: np.ndarray) -> np.ndarray:
        rej = np.where(verdict == "reject", n_stop, N_MAX + 1)
        grid = n
        return (rej[:, None] <= grid[None, :]).mean(axis=0)

    def cum_accept(n_stop: np.ndarray, verdict: np.ndarray) -> np.ndarray:
        acc = np.where(verdict == "accept", n_stop, N_MAX + 1)
        return (acc[:, None] <= n[None, :]).mean(axis=0)

    # Downsample cumulative curves for JSON (every 5 iterations).
    step = 5
    grid = n[step - 1 :: step]
    cum = {
        "n": grid.astype(int).tolist(),
        "hdi_rope_reject": cum_reject(n_hdi, v_hdi)[step - 1 :: step].tolist(),
        "hdi_rope_accept": cum_accept(n_hdi, v_hdi)[step - 1 :: step].tolist(),
        "pitg_reject": cum_reject(n_pitg, v_pitg)[step - 1 :: step].tolist(),
        "pitg_accept": cum_accept(n_pitg, v_pitg)[step - 1 :: step].tolist(),
        "dpitg_reject": cum_reject(n_dp, v_dp)[step - 1 :: step].tolist(),
        "dpitg_accept": cum_accept(n_dp, v_dp)[step - 1 :: step].tolist(),
        "nhst_reject": cum_reject(n_nhst, v_nhst)[step - 1 :: step].tolist(),
    }

    extra = (np.median(n_dp) / np.median(n_pitg) - 1.0) if np.median(n_pitg) else float("nan")
    extra_mean = float(n_dp.mean() / n_pitg.mean() - 1.0)

    methods = {
        "hdi_rope": {"rates": _rates(v_hdi), "n_stop": _stop_stats(n_hdi)},
        "pitg": {"rates": _rates(v_pitg), "n_stop": _stop_stats(n_pitg)},
        "dpitg": {"rates": _rates(v_dp), "n_stop": _stop_stats(n_dp)},
        "nhst_peek": {"rates": _rates(v_nhst), "n_stop": _stop_stats(n_nhst)},
    }
    return {
        "methods": methods,
        "dpitg_extra_samples_median_frac": float(extra),
        "dpitg_extra_samples_mean_frac": extra_mean,
        "cum": cum,
    }


def run_nhst_extended(rng: np.random.Generator) -> dict:
    """Longer horizon so the unbounded NHST false-alarm climb is visible."""
    tosses = rng.integers(0, 2, size=(M_NHST_EXT, N_MAX_NHST_EXT), dtype=np.int8)
    heads = np.cumsum(tosses, axis=1, dtype=np.int32)
    n = np.arange(1, N_MAX_NHST_EXT + 1, dtype=np.int32)
    kmin = np.minimum(heads, n[None, :] - heads)
    pval = np.minimum(1.0, 2.0 * bdtr(kmin, n[None, :], 0.5))
    rej = (n[None, :] >= N_MIN) & (pval < 0.05)
    ever = rej.any(axis=1)
    n_stop = np.where(ever, rej.argmax(axis=1) + 1, N_MAX_NHST_EXT)
    # Cumulative reject on a 100-point grid.
    grid = np.unique(
        np.concatenate(
            [np.array([N_MIN, 100, 500, 1500, 3000, 6000, 9000, N_MAX_NHST_EXT]),
             np.linspace(N_MIN, N_MAX_NHST_EXT, 80, dtype=int)]
        )
    )
    cum = [(rej[:, : int(nn)].any(axis=1).mean() if nn <= N_MAX_NHST_EXT else float(ever.mean()))
           for nn in grid]
    return {
        "m": M_NHST_EXT,
        "n_max": N_MAX_NHST_EXT,
        "reject_rate": float(ever.mean()),
        "median_n_among_reject": float(np.median(n_stop[ever])) if ever.any() else None,
        "reject_rate_at_n": {
            "1500": float(rej[:, :1500].any(axis=1).mean()),
            "3000": float(rej[:, :3000].any(axis=1).mean()),
            "6000": float(rej[:, :6000].any(axis=1).mean()),
            "12000": float(ever.mean()),
        },
        "cum_n": grid.astype(int).tolist(),
        "cum_reject": [float(x) for x in cum],
    }


def downsample_seq(res: dict, every: int = 2) -> dict:
    sl = slice(None, None, every)
    return {
        "n": res["n"][sl].astype(int).tolist(),
        "mu": res["mu"][sl].astype(float).tolist(),
        "lo": res["lo"][sl].astype(float).tolist(),
        "hi": res["hi"][sl].astype(float).tolist(),
        "width": res["width"][sl].astype(float).tolist(),
    }


def main() -> None:
    t0 = time.perf_counter()
    ngoal = n_goal_bernoulli(THETA_NULL, OMEGA)
    rng = np.random.default_rng(SEED_MC)

    tosses, _, found_seed = find_illustrative(rng)
    # Recompute the chosen path with the exact shortest-interval HDI.
    illus_exact = scan_sequence(tosses, hdi="exact")
    illus_normal = scan_sequence(tosses, hdi="normal")

    mc = run_monte_carlo(np.random.default_rng(SEED_MC))
    nhst_ext = run_nhst_extended(np.random.default_rng(SEED_NHST_EXT))
    runtime = time.perf_counter() - t0

    hdi_r = mc["methods"]["hdi_rope"]["rates"]
    pitg_r = mc["methods"]["pitg"]["rates"]
    dp_r = mc["methods"]["dpitg"]["rates"]
    nh_r = mc["methods"]["nhst_peek"]["rates"]

    # Hard checks vs the talk/paper qualitative claims.
    assert 0.02 < hdi_r["reject"] < 0.12, hdi_r
    assert pitg_r["reject"] == 0.0, pitg_r
    assert dp_r["reject"] == 0.0, dp_r
    assert pitg_r["inconclusive"] > 0.45, pitg_r
    assert dp_r["inconclusive"] < 0.08, dp_r
    assert mc["methods"]["dpitg"]["n_stop"]["median"] >= mc["methods"]["pitg"]["n_stop"]["median"]
    assert nh_r["reject"] > hdi_r["reject"]
    assert abs(sum(hdi_r[k] for k in ("accept", "reject", "inconclusive")) - 1.0) < 1e-12

    paper = {
        "hdi_rope_reject_onset": 0.063,
        "hdi_rope_reject_conclusive_subset": 0.064,
        "hdi_rope_conclusive_rate": 0.982,
        "hdi_rope_n50": 521,
        "pitg_inconclusive": 0.621,
        "pitg_conclusive_rate": 0.379,
        "pitg_n50": 599,
        "dpitg_inconclusive": 0.022,
        "dpitg_conclusive_rate": 0.978,
        "dpitg_n50": 627,
        "dpitg_extra_median_frac": 0.047,
        "ngoal": 599,
        "note": (
            "Paper: M=5000, Nmax=1500, exact Beta HDI, Nmin=30, omega=0.08, "
            "ROPE=[0.45,0.55]. Our MC uses the normal HDI surrogate on the same "
            "design (M=5000). Numbers will not match to 3 decimals."
        ),
    }

    summary = {
        "talk": "Eyal Kazin — Don't Stop 'til You Get Enough — Precision Is the Goal",
        "level": 1,
        "data": "simulated fair coin (Bernoulli p=0.5); not real observational data",
        "parameters": {
            "theta_true": THETA_TRUE,
            "theta_null": THETA_NULL,
            "rope": [ROPE_LO, ROPE_HI],
            "delta_rope": ROPE_HI - ROPE_LO,
            "omega_goal": OMEGA,
            "cred": CRED,
            "z_star": Z_STAR,
            "n_min": N_MIN,
            "n_max": N_MAX,
            "m_mc": M_MC,
            "seed_mc": SEED_MC,
            "prior": "Beta(1,1) uniform → posterior Beta(1+heads, 1+tails)",
            "hdi_mc": "normal surrogate mean ± z σ of Beta posterior",
            "hdi_illustrative": "exact shortest-interval HDI via 25-point lower-tail grid",
        },
        "n_goal": float(ngoal),
        "n_goal_rounded": int(round(ngoal)),
        "illustrative": {
            "search_seed": found_seed,
            "hdi_kind": "exact",
            "hdi_rope": illus_exact["hdi_rope"],
            "pitg": illus_exact["pitg"],
            "dpitg": illus_exact["dpitg"],
            "nhst": illus_exact["nhst"],
            "normal_surrogate_crosscheck": {
                "hdi_rope": illus_normal["hdi_rope"],
                "pitg": illus_normal["pitg"],
                "dpitg": illus_normal["dpitg"],
            },
            "talk_handpicked": {
                "hdi_rope_n": 126,
                "hdi_rope_verdict": "reject",
                "pitg_n": 598,
                "pitg_verdict": "inconclusive",
                "dpitg_n": 804,
                "dpitg_verdict": "accept",
                "note": "Talk/Figure 1 sequence was hand-picked; ours is a searched RNG sequence with the same qualitative pattern.",
            },
        },
        "monte_carlo": mc["methods"],
        "dpitg_extra_samples_median_frac": mc["dpitg_extra_samples_median_frac"],
        "dpitg_extra_samples_mean_frac": mc["dpitg_extra_samples_mean_frac"],
        "nhst_extended": nhst_ext,
        "paper_reference": paper,
        "runtime_s": float(runtime),
        "plot": {
            "sequence": downsample_seq(illus_exact, every=1),
            "stops": {
                "hdi_rope": illus_exact["hdi_rope"],
                "pitg": illus_exact["pitg"],
                "dpitg": illus_exact["dpitg"],
                "nhst": illus_exact["nhst"],
            },
            "cum": mc["cum"],
            "nhst_ext_cum": {
                "n": nhst_ext["cum_n"],
                "reject": nhst_ext["cum_reject"],
            },
        },
    }

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("=== Level 1 fair-coin sequential testing ===")
    print(f"Ngoal = {ngoal:.1f} (paper 599); M={M_MC}, Nmax={N_MAX}, runtime={runtime:.2f}s")
    print(
        f"Illustrative seed={found_seed}: "
        f"HDI+ROPE n={illus_exact['hdi_rope']['n_stop']} {illus_exact['hdi_rope']['verdict']}; "
        f"PitG n={illus_exact['pitg']['n_stop']} {illus_exact['pitg']['verdict']}; "
        f"DPitG n={illus_exact['dpitg']['n_stop']} {illus_exact['dpitg']['verdict']}"
    )
    print(
        f"HDI+ROPE  reject={hdi_r['reject']:.4f} accept={hdi_r['accept']:.4f} "
        f"inconc={hdi_r['inconclusive']:.4f}  n50={mc['methods']['hdi_rope']['n_stop']['median']:.0f}"
    )
    print(
        f"PitG      reject={pitg_r['reject']:.4f} accept={pitg_r['accept']:.4f} "
        f"inconc={pitg_r['inconclusive']:.4f}  n50={mc['methods']['pitg']['n_stop']['median']:.0f}"
    )
    print(
        f"DPitG     reject={dp_r['reject']:.4f} accept={dp_r['accept']:.4f} "
        f"inconc={dp_r['inconclusive']:.4f}  n50={mc['methods']['dpitg']['n_stop']['median']:.0f}  "
        f"extra={mc['dpitg_extra_samples_median_frac']*100:.1f}% vs PitG median"
    )
    print(
        f"NHST peek reject={nh_r['reject']:.4f} at Nmax={N_MAX}; "
        f"extended M={M_NHST_EXT} Nmax={N_MAX_NHST_EXT} reject={nhst_ext['reject_rate']:.4f}"
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
