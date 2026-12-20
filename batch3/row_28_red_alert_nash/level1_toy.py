#!/usr/bin/env python3
"""Level 1 toy — 3-unit linear smash model and damped best-response Nash.

Talk: Vincent D. Warmerdam, "Python, meet Red Alert (and friends)"
(PyData Global 2026).

Illustrative Dune 2000 rock-paper-scissors loop from the talk:

    Devastator  >  Grenadier   (heavy armour shrugs off grenades)
    Grenadier   >  Deviator    (mind-control gas does not work on infantry)
    Deviator    >  Devastator  (gas hijacks vehicles)

Payoffs are *illustrative* surviving-cost fractions, not OpenRA duel outcomes.
Army mixes x, y score as xᵀ M y on an antisymmetric matrix M. Best-response
dynamics with step size ρ: ρ=1 oscillates through one-unit armies; too-small
ρ crawls; ρ≈0.01 drives exploitability down to O(ρ).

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
from scipy.optimize import linprog

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# Illustrative surviving-cost fractions (talk used "~80% of one unit survived").
UNITS = ["Devastator", "Grenadier", "Deviator"]
A_DEV_BEATS_GREN = 0.80
B_GREN_BEATS_DEVI = 0.70
C_DEVI_BEATS_DEV = 0.60
N_ITER = 8000
RHOS = (1.0, 0.1, 0.01, 0.001)
RHO_STAR = 0.01
SEED_X0 = 0


def py(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    return x


def smash_matrix() -> np.ndarray:
    a, b, c = A_DEV_BEATS_GREN, B_GREN_BEATS_DEVI, C_DEVI_BEATS_DEV
    return np.array(
        [
            [0.0, a, -c],
            [-a, 0.0, b],
            [c, -b, 0.0],
        ],
        dtype=np.float64,
    )


def nash_lp(M: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Zero-sum Nash for the row player: max v s.t. M.T x >= v, 1ᵀx=1, x>=0."""
    n = M.shape[0]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-M.T, np.ones((n, 1))])
    b_ub = np.zeros(n)
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    bounds = [(0.0, None)] * n + [(None, None)]
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=np.array([1.0]),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"linprog failed: {res.message}")
    x = np.clip(res.x[:n], 0.0, None)
    x = x / x.sum()
    v = float(res.x[-1])
    expl = float(np.max(M @ x))
    return x, v, expl


def analytic_rps_nash(a: float, b: float, c: float) -> np.ndarray:
    """Nash of cyclic RPS with edge weights a=Dev>Gren, b=Gren>Devi, c=Devi>Dev.

    Mix is proportional to (b, c, a).
    """
    w = np.array([b, c, a], dtype=np.float64)
    return w / w.sum()


def exploitability(M: np.ndarray, x: np.ndarray) -> float:
    """Best pure-strategy payoff against mix x (row player). Value is 0 at Nash."""
    return float(np.max(M @ x))


def damped_best_response(
    M: np.ndarray,
    rho: float,
    n_iter: int,
    x0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """x <- (1-ρ) x + ρ BR(x), with BR = one-hot argmax of M x."""
    n = M.shape[0]
    x = np.asarray(x0, dtype=np.float64).copy()
    xs = np.empty((n_iter + 1, n), dtype=np.float64)
    expl = np.empty(n_iter + 1, dtype=np.float64)
    xs[0] = x
    expl[0] = exploitability(M, x)
    for t in range(n_iter):
        br = np.zeros(n, dtype=np.float64)
        br[int(np.argmax(M @ x))] = 1.0
        x = (1.0 - rho) * x + rho * br
        xs[t + 1] = x
        expl[t + 1] = exploitability(M, x)
    return xs, expl


def support_names(x: np.ndarray, thresh: float = 1e-4) -> list[str]:
    return [UNITS[i] for i, w in enumerate(x) if w > thresh]


def main() -> None:
    t0 = time.perf_counter()
    M = smash_matrix()
    assert M.shape == (3, 3)
    assert np.allclose(M + M.T, 0.0), "M must be antisymmetric"
    assert np.allclose(np.diag(M), 0.0)

    x_lp, v_lp, expl_lp = nash_lp(M)
    x_an = analytic_rps_nash(A_DEV_BEATS_GREN, B_GREN_BEATS_DEVI, C_DEVI_BEATS_DEV)
    assert np.allclose(x_lp, x_an, atol=1e-10)
    assert abs(v_lp) < 1e-12
    assert expl_lp < 1e-12
    # Any mix against itself scores 0 on an antisymmetric M.
    assert abs(float(x_lp @ M @ x_lp)) < 1e-12

    # Pure-army scores (talk: "80% benefit from one unit to the other").
    e = np.eye(3)
    score_dev_vs_gren = float(e[0] @ M @ e[1])
    score_gren_vs_devi = float(e[1] @ M @ e[2])
    score_devi_vs_dev = float(e[2] @ M @ e[0])
    assert abs(score_dev_vs_gren - A_DEV_BEATS_GREN) < 1e-15
    # Hard counter of an all-in Devastator army: dump the whole budget on Deviator.
    score_dev_vs_devi = float(e[0] @ M @ e[2])
    assert score_dev_vs_devi < 0.0

    x0 = e[0].copy()  # all-in Devastator, as in the talk's "go all in" start
    traj = {}
    for rho in RHOS:
        xs, expl = damped_best_response(M, rho, N_ITER, x0)
        last_k = xs[-max(200, N_ITER // 10) :]
        mean_last = last_k.mean(axis=0)
        traj[rho] = {
            "xs": xs,
            "expl": expl,
            "mean_last": mean_last,
            "l1_cesaro_to_nash": float(np.abs(mean_last - x_lp).sum()),
            "expl_final": float(expl[-1]),
            "expl_min": float(expl.min()),
            "expl_mean_last": float(expl[-max(200, N_ITER // 10) :].mean()),
            "expl_at_200": float(expl[min(200, N_ITER)]),
            "expl_at_2000": float(expl[min(2000, N_ITER)]),
        }

    # ρ=1 oscillates through the three one-unit armies: Dev → Deviator → Grenadier.
    cycle_idx = [int(np.argmax(x)) for x in traj[1.0]["xs"][:12]]
    assert cycle_idx == [0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1], cycle_idx
    period = 3
    assert cycle_idx[:period] == [0, 2, 1]
    # ρ=1 never damps exploitability (always a pure RPS edge).
    assert traj[1.0]["expl_final"] >= min(A_DEV_BEATS_GREN, B_GREN_BEATS_DEVI, C_DEVI_BEATS_DEV) - 1e-12
    # ρ=0.01 is much less exploitable than ρ=1; ρ=0.001 crawls (higher expl at t=200).
    assert traj[0.01]["expl_final"] < 0.05
    assert traj[0.01]["expl_final"] < traj[1.0]["expl_final"]
    assert traj[0.001]["expl_at_200"] > traj[0.01]["expl_at_200"]
    assert traj[0.001]["expl_final"] < traj[0.01]["expl_final"]

    # Overweight: start at Nash, dump extra mass on Devastators, opponent BR-punishes.
    x_over = x_lp.copy()
    x_over[0] += 0.20
    x_over = x_over / x_over.sum()
    br_over = int(np.argmax(M @ x_over))
    expl_over = exploitability(M, x_over)
    assert UNITS[br_over] == "Deviator"
    assert expl_over > 0.05

    runtime_s = time.perf_counter() - t0
    summary = {
        "talk": "Vincent D. Warmerdam — Python, meet Red Alert (and friends)",
        "level": 1,
        "data": (
            "illustrative 3-unit RPS payoffs (not OpenRA duel outcomes); "
            "loop Devastator > Grenadier > Deviator > Devastator as in the talk"
        ),
        "units": UNITS,
        "payoff_edges": {
            "Devastator_beats_Grenadier": A_DEV_BEATS_GREN,
            "Grenadier_beats_Deviator": B_GREN_BEATS_DEVI,
            "Deviator_beats_Devastator": C_DEVI_BEATS_DEV,
        },
        "M": py(M),
        "antisymmetric": True,
        "n_iter": N_ITER,
        "x0": "pure Devastator",
        "nash_lp": {
            "mix": {u: py(w) for u, w in zip(UNITS, x_lp)},
            "value": py(v_lp),
            "exploitability": py(expl_lp),
        },
        "nash_analytic": {u: py(w) for u, w in zip(UNITS, x_an)},
        "pure_army_scores": {
            "Devastator_vs_Grenadier": py(score_dev_vs_gren),
            "Grenadier_vs_Deviator": py(score_gren_vs_devi),
            "Deviator_vs_Devastator": py(score_devi_vs_dev),
            "Devastator_vs_Deviator_hard_counter": py(score_dev_vs_devi),
        },
        "rho1_cycle_first_12": [UNITS[i] for i in cycle_idx],
        "rho1_cycle_period": period,
        "dynamics": {
            str(rho): {
                "rho": py(rho),
                "expl_final": py(traj[rho]["expl_final"]),
                "expl_min": py(traj[rho]["expl_min"]),
                "expl_mean_last": py(traj[rho]["expl_mean_last"]),
                "expl_at_200": py(traj[rho]["expl_at_200"]),
                "expl_at_2000": py(traj[rho]["expl_at_2000"]),
                "cesaro_mix_last_10pct": {u: py(w) for u, w in zip(UNITS, traj[rho]["mean_last"])},
                "l1_cesaro_to_nash": py(traj[rho]["l1_cesaro_to_nash"]),
            }
            for rho in RHOS
        },
        "overweight_devastator_plus_0p20": {
            "mix_after_renorm": {u: py(w) for u, w in zip(UNITS, x_over)},
            "best_response_unit": UNITS[br_over],
            "exploitability": py(expl_over),
            "nash_exploitability": py(expl_lp),
        },
        "takeaway": (
            "rho=1 oscillates through one-unit RPS armies and stays fully "
            "exploitable; rho=0.01 damps exploitability to O(rho); rho=0.001 "
            "crawls. LP Nash mix is (b,c,a)/sum on this cycle."
        ),
        "runtime_s": py(runtime_s),
    }

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(py(summary), indent=2))

    print("=== Level 1 toy: linear smash RPS ===")
    print(f"units: {UNITS}")
    print(f"LP Nash mix: " + ", ".join(f"{u}={x_lp[i]*100:.2f}%" for i, u in enumerate(UNITS)))
    print(f"analytic match: yes; value={v_lp:.2e}; exploitability={expl_lp:.2e}")
    print(f"rho=1 cycle (first 12): {summary['rho1_cycle_first_12']}")
    for rho in RHOS:
        d = summary["dynamics"][str(rho)]
        print(
            f"  rho={rho:6.3f}  expl_final={d['expl_final']:.4f}  "
            f"expl@200={d['expl_at_200']:.4f}  L1_cesaro={d['l1_cesaro_to_nash']:.4f}"
        )
    print(
        f"overweight Devastators → BR {UNITS[br_over]} "
        f"(expl {expl_over:.3f} vs Nash {expl_lp:.2e})"
    )
    print(f"wrote {out}")
    print(f"runtime_s={runtime_s:.3f}")
    assert runtime_s < 120.0
    assert out.is_file() and out.stat().st_size > 200


if __name__ == "__main__":
    main()
