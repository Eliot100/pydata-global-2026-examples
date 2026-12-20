#!/usr/bin/env python3
"""Level 2 — OpenRA 1v1 duel payoff matrices and Nash army mixes.

Talk: Vincent D. Warmerdam, "Python, meet Red Alert (and friends)"
(PyData Global 2026).

Real data: the speaker's Datasette "Command & Conquer Units" duel table
(https://datasette.exe.xyz/cnc_units), cached as CSV. OpenRA itself is not
run here — we use the recorded 1-seed 1v1 surviving-cost outcomes.

M[i,j] = antisymmetrised surviving-cost fraction
         0.5 * (pay(i vs j) - pay(j vs i)), diagonal 0.
pay = (atk_cost_left - def_cost_left) / (atk_cost_max + def_cost_max).

Nash via scipy.optimize.linprog, compared to damped best-response (the talk's
ρ-step). Budget dependence is the talk's punchline: Dune 2000 at 50k vs 100k.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row28_cnc")
CHART = ART / "row28_red_alert_nash.png"

MOD_LABEL = {"d2k": "Dune 2000", "ra": "Red Alert", "cnc": "Tiberian Dawn"}
BUDGETS = (2000, 10000, 20000, 50000, 100000)
SPEAKER_D2K = ("devastator", "trooper", "sonic_tank")
SPEAKER_RA = ("e1", "arty", "3tnk")
SUPPORT_THRESH = 1e-4

# Illustrative toy (same constants as level1_toy.py) for panels A–B.
TOY_UNITS = ["Devastator", "Grenadier", "Deviator"]
TOY_A, TOY_B, TOY_C = 0.80, 0.70, 0.60
TOY_N_ITER = 8000
TOY_RHOS = (1.0, 0.1, 0.01, 0.001)

PAL = {
    "ink": "#1B242C",
    "muted": "#5B6B78",
    "grid": "#E3E8ED",
    "fill": "#F7F9FB",
    "rho1": "#C44B3C",
    "rho01": "#E09F3E",
    "rho001": "#2A9D8F",
    "rho0001": "#2F5D8A",
    "dev": "#C44B3C",
    "gren": "#E09F3E",
    "devi": "#2A9D8F",
    "k50": "#1B4F72",
    "k100": "#C0392B",
    "nash": "#1B242C",
}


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


def nash_lp(M: np.ndarray) -> tuple[np.ndarray, float, float]:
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


def exploitability(M: np.ndarray, x: np.ndarray) -> float:
    return float(np.max(M @ x))


def damped_best_response(
    M: np.ndarray, rho: float, n_iter: int, x0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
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


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    duels = pd.read_csv(DATA / "duels.csv")
    units = pd.read_csv(DATA / "units.csv")
    duels = duels.copy()
    den = duels["atk_cost_max"] + duels["def_cost_max"]
    duels["pay"] = np.where(
        den == 0, 0.0, (duels["atk_cost_left"] - duels["def_cost_left"]) / den
    )
    duels["atk"] = duels["attacker"].astype(str).str.lower()
    duels["defn"] = duels["defender"].astype(str).str.lower()
    return duels, units


def unit_lookup(units: pd.DataFrame) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for r in units.itertuples(index=False):
        out[(str(r.mod), str(r.code).lower())] = {
            "name": str(r.name),
            "category": str(r.category),
            "faction": str(r.faction),
            "cost": int(r.cost),
        }
    return out


def build_M(sub: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    codes = sorted(set(sub["atk"]) | set(sub["defn"]))
    idx = {c: i for i, c in enumerate(codes)}
    n = len(codes)
    raw = np.full((n, n), np.nan)
    for a, d, p in zip(sub["atk"].to_numpy(), sub["defn"].to_numpy(), sub["pay"].to_numpy()):
        raw[idx[a], idx[d]] = p
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = raw[i, j], raw[j, i]
            terms = []
            if not np.isnan(a):
                terms.append(float(a))
            if not np.isnan(b):
                terms.append(-float(b))
            if terms:
                M[i, j] = float(np.mean(terms))
    return codes, M, raw


def mix_table(mod: str, codes: list[str], x: np.ndarray, lookup: dict, thresh: float = SUPPORT_THRESH) -> list[dict]:
    rows = []
    for i in np.argsort(-x):
        if x[i] <= thresh:
            continue
        meta = lookup.get((mod, codes[i]), {})
        rows.append(
            {
                "code": codes[i],
                "name": meta.get("name", codes[i]),
                "faction": meta.get("faction", "?"),
                "category": meta.get("category", "?"),
                "cost": meta.get("cost"),
                "weight": py(x[i]),
            }
        )
    return rows


def overweight_counter(codes: list[str], M: np.ndarray, x: np.ndarray, unit: str, bump: float = 0.20) -> dict:
    x2 = x.copy()
    i = codes.index(unit)
    x2[i] += bump
    x2 = x2 / x2.sum()
    pay = M @ x2
    br = int(np.argmax(pay))
    return {
        "overweight_unit": unit,
        "bump": bump,
        "best_response_unit": codes[br],
        "best_response_payoff": py(pay[br]),
        "exploitability": py(exploitability(M, x2)),
    }


def toy_bundle() -> dict:
    a, b, c = TOY_A, TOY_B, TOY_C
    M = np.array([[0.0, a, -c], [-a, 0.0, b], [c, -b, 0.0]], dtype=np.float64)
    x_lp, v_lp, expl_lp = nash_lp(M)
    x0 = np.array([1.0, 0.0, 0.0])
    traj = {}
    for rho in TOY_RHOS:
        xs, expl = damped_best_response(M, rho, TOY_N_ITER, x0)
        traj[rho] = {"xs": xs, "expl": expl}
    return {"M": M, "x_lp": x_lp, "v_lp": v_lp, "expl_lp": expl_lp, "traj": traj}


def make_chart(toy: dict, games: dict, lookup: dict) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(13.6, 10.6), dpi=160)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 1.18],
        hspace=0.38,
        wspace=0.34,
        left=0.11,
        right=0.98,
        top=0.90,
        bottom=0.08,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    # ----- A: toy exploitability vs iteration -----
    t_plot = 2500
    # ρ=1 flips every step between two RPS edge payoffs; a 2500-point line
    # would paint a solid band, so draw the band and a mean line instead.
    axA.axhspan(0.60, 0.80, color=PAL["rho1"], alpha=0.16, zorder=0)
    axA.axhline(
        0.70,
        color=PAL["rho1"],
        ls="--",
        lw=1.6,
        label="ρ = 1  (oscillates in [0.60, 0.80])",
        zorder=2,
    )
    rho_style = {
        0.1: (PAL["rho01"], 1.6, "ρ = 0.1"),
        0.01: (PAL["rho001"], 2.1, "ρ = 0.01  (talk)"),
        0.001: (PAL["rho0001"], 2.1, "ρ = 0.001  (crawls)"),
    }
    for rho, (col, lw, lab) in rho_style.items():
        expl = toy["traj"][rho]["expl"][: t_plot + 1]
        axA.plot(np.arange(expl.size), expl, color=col, lw=lw, label=lab, zorder=3)
    axA.axhline(0.0, color=PAL["ink"], lw=0.8, alpha=0.35)
    axA.set_xlim(0, t_plot)
    axA.set_ylim(-0.04, 0.92)
    axA.set_xlabel("Iteration")
    axA.set_ylabel("Exploitability   max(M x)")
    axA.set_title("A. Toy RPS (illustrative payoffs): ρ sets convergence")
    axA.legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.46),
        frameon=True,
        fancybox=False,
        edgecolor=PAL["grid"],
        framealpha=0.96,
    )
    axA.set_facecolor(PAL["fill"])
    axA.grid(True, axis="y", color=PAL["grid"], lw=0.7)

    # ----- B: ρ=0.01 mix → Nash, with ρ=1 cycle called out in the title -----
    n_mix = 1500
    xs01 = toy["traj"][0.01]["xs"][: n_mix + 1]
    tt = np.arange(xs01.shape[0])
    unit_col = [PAL["dev"], PAL["gren"], PAL["devi"]]
    for i, (u, col) in enumerate(zip(TOY_UNITS, unit_col)):
        axB.plot(
            tt,
            xs01[:, i],
            color=col,
            lw=2.1,
            label=f"{u}  (Nash {toy['x_lp'][i]*100:.1f}%)",
            zorder=3,
        )
        axB.axhline(
            toy["x_lp"][i],
            color=col,
            ls=(0, (4, 2)),
            lw=1.2,
            alpha=0.9,
            zorder=2,
        )
    csum = np.cumsum(xs01, axis=0) / np.arange(1, xs01.shape[0] + 1)[:, None]
    for i, col in enumerate(unit_col):
        axB.plot(tt, csum[:, i], color=col, lw=2.6, ls="-", alpha=0.95, zorder=4)
    axB.plot([], [], color="#333333", lw=2.6, label="running average")
    axB.set_xlim(0, n_mix)
    axB.set_ylim(-0.02, 1.08)
    axB.set_xlabel("Iteration  (ρ = 0.01);  ρ = 1 cycles Dev → Deviator → Grenadier")
    axB.set_ylabel("Army mix weight")
    axB.set_title("B. ρ = 0.01: last iterate wobbles, average → LP Nash (dashed)")
    axB.legend(
        loc="upper right",
        frameon=True,
        fancybox=False,
        edgecolor=PAL["grid"],
        framealpha=0.96,
        ncol=1,
    )
    axB.set_facecolor(PAL["fill"])
    axB.grid(True, axis="y", color=PAL["grid"], lw=0.7)

    def grouped_nash(ax, mod: str, title: str, speaker_codes: tuple[str, ...], legend: bool) -> None:
        g50 = games[(mod, 50000)]
        g100 = games[(mod, 100000)]
        codes = g50["codes"]
        assert codes == g100["codes"]
        x50, x100 = g50["x_lp"], g100["x_lp"]
        speaker_keep = [c for c in speaker_codes if c in codes]
        speaker_keep = sorted(speaker_keep, key=lambda c: -x50[codes.index(c)])
        other = [
            c
            for c in codes
            if c not in speaker_keep and max(x50[codes.index(c)], x100[codes.index(c)]) >= 0.01
        ]
        other = sorted(other, key=lambda c: -x100[codes.index(c)])
        keep = speaker_keep + other
        names = [lookup.get((mod, c), {}).get("name", c) for c in keep]
        y = np.arange(len(keep))
        w50 = np.array([x50[codes.index(c)] for c in keep])
        w100 = np.array([x100[codes.index(c)] for c in keep])
        h = 0.36
        ax.barh(y + h / 2, w50 * 100.0, height=h, color=PAL["k50"], label="budget 50,000")
        ax.barh(y - h / 2, w100 * 100.0, height=h, color=PAL["k100"], label="budget 100,000")
        xmax = max(float(w50.max()), float(w100.max()), 0.01) * 100.0
        ax.set_xlim(0, xmax * 1.32)
        for yi, a, b in zip(y, w50, w100):
            if a >= 0.008:
                ax.text(
                    a * 100.0 + xmax * 0.025,
                    yi + h / 2,
                    f"{a*100:.1f}%",
                    va="center",
                    fontsize=9,
                    color=PAL["k50"],
                )
            if b >= 0.008:
                ax.text(
                    b * 100.0 + xmax * 0.025,
                    yi - h / 2,
                    f"{b*100:.1f}%",
                    va="center",
                    fontsize=9,
                    color=PAL["k100"],
                )
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel("Nash mix weight (%)")
        ax.set_title(title)
        ax.set_facecolor(PAL["fill"])
        ax.grid(True, axis="x", color=PAL["grid"], lw=0.7)
        if legend:
            ax.legend(
                loc="lower right",
                frameon=True,
                fancybox=False,
                edgecolor=PAL["grid"],
                framealpha=0.95,
            )

    grouped_nash(
        axC,
        "d2k",
        "C. Dune 2000 LP Nash: 50k = talk mix; 100k shifts",
        SPEAKER_D2K,
        legend=True,
    )
    grouped_nash(
        axD,
        "ra",
        "D. Red Alert LP Nash: 50k = rifle + arty + heavy",
        SPEAKER_RA,
        legend=True,
    )

    fig.suptitle(
        "Linear smash model: antisymmetric surviving-cost payoffs and Nash army mixes",
        fontsize=13,
        color=PAL["ink"],
        y=0.975,
    )
    fig.savefig(CHART, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    duels, units = load_tables()
    lookup = unit_lookup(units)

    assert len(duels) == 4510, len(duels)
    assert len(units) == 107, len(units)
    assert set(duels["mod"]) == {"cnc", "ra", "d2k"}
    assert sorted(duels["budget"].unique().tolist()) == list(BUDGETS)
    assert set(duels["winner"]) <= {"Attacker", "Defender", "Timeout", "Tie"}
    assert int(duels["seed"].nunique()) == 1

    winner_counts = {k: int(v) for k, v in duels["winner"].value_counts().items()}
    n_timeout = int((duels["winner"] == "Timeout").sum())
    n_tie = int((duels["winner"] == "Tie").sum())
    assert n_timeout == 92
    assert n_tie == 7

    mirrors = duels[duels["atk"] == duels["defn"]]
    n_mirrors = int(len(mirrors))
    assert n_mirrors == 260  # 5 budgets × (18 + 17 + 17)
    mirror_winners = {k: int(v) for k, v in mirrors["winner"].value_counts().items()}
    mirror_mean_pay = float(mirrors["pay"].mean())

    timeout_by_mod = {
        m: int(((duels["mod"] == m) & (duels["winner"] == "Timeout")).sum())
        for m in ("d2k", "ra", "cnc")
    }
    d2k_timeout_pairs = (
        duels[(duels["mod"] == "d2k") & (duels["winner"] == "Timeout")]
        .groupby(["atk", "defn"])
        .size()
        .sort_values(ascending=False)
    )
    top_timeout_pairs = [
        {"attacker": a, "defender": d, "n": int(n)}
        for (a, d), n in d2k_timeout_pairs.head(8).items()
    ]

    games: dict[tuple[str, int], dict] = {}
    nash_by_mod_budget: dict[str, dict] = {}
    for mod in ("d2k", "ra", "cnc"):
        nash_by_mod_budget[mod] = {}
        for budget in BUDGETS:
            sub = duels[(duels["mod"] == mod) & (duels["budget"] == budget)]
            n_u = int(sub["atk"].nunique())
            assert len(sub) == n_u * n_u, (mod, budget, len(sub), n_u)
            codes, M, raw = build_M(sub)
            assert np.allclose(M + M.T, 0.0, atol=1e-12)
            assert np.allclose(np.diag(M), 0.0)
            x, v, expl = nash_lp(M)
            assert expl < 1e-10, (mod, budget, expl)
            assert abs(v) < 1e-10
            table = mix_table(mod, codes, x, lookup)
            games[(mod, budget)] = {
                "codes": codes,
                "M": M,
                "raw": raw,
                "x_lp": x,
                "v": v,
                "expl": expl,
                "support": table,
            }
            nash_by_mod_budget[mod][str(budget)] = {
                "n_units": len(codes),
                "n_duels": int(len(sub)),
                "value": py(v),
                "exploitability": py(expl),
                "support_size": len(table),
                "support": table,
                "weights": {c: py(x[i]) for i, c in enumerate(codes)},
            }

    # Speaker reproductions.
    d2k50 = games[("d2k", 50000)]
    d2k100 = games[("d2k", 100000)]
    ra50 = games[("ra", 50000)]
    ra100 = games[("ra", 100000)]
    d2k50_codes = {r["code"] for r in d2k50["support"]}
    ra50_codes = {r["code"] for r in ra50["support"]}
    assert d2k50_codes == set(SPEAKER_D2K), d2k50_codes
    assert ra50_codes == set(SPEAKER_RA), ra50_codes

    def l1(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(a - b).sum())

    d2k_l1_50_100 = l1(d2k50["x_lp"], d2k100["x_lp"])
    ra_l1_50_100 = l1(ra50["x_lp"], ra100["x_lp"])
    assert d2k_l1_50_100 > 0.5  # mix really changes
    assert ra_l1_50_100 > 0.4

    # Damped BR vs LP on Dune 50k (the talk's worked example).
    rng = np.random.default_rng(7)
    x0 = rng.dirichlet(np.ones(len(d2k50["codes"])))
    br_cmp = {}
    for rho, n_iter in ((1.0, 4000), (0.1, 4000), (0.01, 6000), (0.001, 12000)):
        xs, expl = damped_best_response(d2k50["M"], rho, n_iter, x0)
        k = max(200, n_iter // 5)
        mean_last = xs[-k:].mean(axis=0)
        br_cmp[str(rho)] = {
            "rho": py(rho),
            "n_iter": n_iter,
            "expl_final": py(expl[-1]),
            "expl_mean_last": py(expl[-k:].mean()),
            "l1_cesaro_to_lp": py(l1(mean_last, d2k50["x_lp"])),
            "cesaro_top": mix_table("d2k", d2k50["codes"], mean_last, lookup, thresh=0.01),
        }
    # ρ=1 stays highly exploitable; ρ=0.001 Cesàro tracks the LP Nash.
    assert br_cmp["1.0"]["expl_final"] > 0.3
    assert br_cmp["0.001"]["l1_cesaro_to_lp"] < 0.05

    ra_x0 = rng.dirichlet(np.ones(len(ra50["codes"])))
    ra_xs, ra_expl = damped_best_response(ra50["M"], 0.01, 5000, ra_x0)
    ra_mean = ra_xs[-1000:].mean(axis=0)
    ra_br = {
        "rho": 0.01,
        "n_iter": 5000,
        "expl_final": py(ra_expl[-1]),
        "expl_mean_last": py(ra_expl[-1000:].mean()),
        "l1_cesaro_to_lp": py(l1(ra_mean, ra50["x_lp"])),
        "cesaro_top": mix_table("ra", ra50["codes"], ra_mean, lookup, thresh=0.01),
    }

    # Overweight punishment on the Dune 50k Nash (talk: dump the whole counter-budget).
    over = {
        u: overweight_counter(d2k50["codes"], d2k50["M"], d2k50["x_lp"], u, 0.20)
        for u in SPEAKER_D2K
    }
    over["trooper"]["best_response_name"] = lookup[("d2k", over["trooper"]["best_response_unit"])]["name"]
    over["devastator"]["best_response_name"] = lookup[("d2k", over["devastator"]["best_response_unit"])]["name"]
    over["sonic_tank"]["best_response_name"] = lookup[("d2k", over["sonic_tank"]["best_response_unit"])]["name"]
    assert over["devastator"]["best_response_unit"] == "trooper"
    assert over["sonic_tank"]["best_response_unit"] == "devastator"

    # Faction cheat: 50k mixes Harkonnen unique + Atreides unique + shared infantry.
    fac50 = {r["code"]: r["faction"] for r in d2k50["support"]}
    fac100 = {r["code"]: r["faction"] for r in d2k100["support"]}
    assert fac50["devastator"] == "harkonnen"
    assert fac50["sonic_tank"] == "atreides"
    assert fac50["trooper"] == "any"
    assert fac100.get("deviator") == "ordos"

    # Tiberian Dawn: MSAM is a pure Nash at 50k and 100k (dominant in this smash model).
    cnc50_support = [r["code"] for r in games[("cnc", 50000)]["support"]]
    cnc100_support = [r["code"] for r in games[("cnc", 100000)]["support"]]
    assert cnc50_support == ["msam"]
    assert cnc100_support == ["msam"]

    # Medium-budget support is larger (talk: "medium range … very balanced army").
    support_sizes = {
        m: {str(b): nash_by_mod_budget[m][str(b)]["support_size"] for b in BUDGETS}
        for m in ("d2k", "ra", "cnc")
    }

    toy = toy_bundle()
    # Cross-check against level1 JSON when present.
    l1_path = ART / "level1_summary.json"
    if l1_path.is_file():
        l1j = json.loads(l1_path.read_text())
        for u, w in l1j["nash_lp"]["mix"].items():
            i = TOY_UNITS.index(u)
            assert abs(w - float(toy["x_lp"][i])) < 1e-10

    make_chart(toy, games, lookup)
    assert CHART.is_file() and CHART.stat().st_size > 20_000

    # Speaker-comparison flags (honest).
    d2k50_w = {r["code"]: r["weight"] for r in d2k50["support"]}
    d2k100_w = {r["code"]: r["weight"] for r in d2k100["support"]}
    ra50_w = {r["code"]: r["weight"] for r in ra50["support"]}
    ra100_w = {r["code"]: r["weight"] for r in ra100["support"]}

    runtime_s = time.perf_counter() - t0
    metrics = {
        "talk": "Vincent D. Warmerdam — Python, meet Red Alert (and friends)",
        "level": 2,
        "data": {
            "source": "speaker Datasette cnc_units duels + units (OpenRA 1v1, one seed each)",
            "duels_csv": str(DATA / "duels.csv"),
            "units_csv": str(DATA / "units.csv"),
            "n_duels": int(len(duels)),
            "n_units_table": int(len(units)),
            "n_duel_units": {"cnc": 18, "ra": 17, "d2k": 17},
            "mods": ["cnc", "ra", "d2k"],
            "budgets": list(BUDGETS),
            "n_seeds": 1,
            "payoff": "(atk_cost_left - def_cost_left) / (atk_cost_max + def_cost_max); antisymmetrised",
        },
        "outcomes": {
            "winner_counts": winner_counts,
            "n_timeout": n_timeout,
            "n_tie": n_tie,
            "timeout_rate": py(n_timeout / len(duels)),
            "tie_rate": py(n_tie / len(duels)),
            "timeout_by_mod": timeout_by_mod,
            "timeout_rate_d2k": py(timeout_by_mod["d2k"] / int((duels["mod"] == "d2k").sum())),
            "top_d2k_timeout_pairs": top_timeout_pairs,
            "raw_mean_pay": py(float(duels["pay"].mean())),
            "raw_mean_abs_pay": py(float(duels["pay"].abs().mean())),
        },
        "mirrors": {
            "n": n_mirrors,
            "winners": mirror_winners,
            "attacker_wins": mirror_winners.get("Attacker", 0),
            "defender_wins": mirror_winners.get("Defender", 0),
            "mean_pay_attacker_edge": py(mirror_mean_pay),
            "note": "diagonal of M is forced to 0; spawn-side bias is averaged out",
        },
        "nash": nash_by_mod_budget,
        "support_sizes": support_sizes,
        "budget_shift": {
            "d2k_L1_50k_vs_100k": py(d2k_l1_50_100),
            "d2k_TV_50k_vs_100k": py(0.5 * d2k_l1_50_100),
            "ra_L1_50k_vs_100k": py(ra_l1_50_100),
            "ra_TV_50k_vs_100k": py(0.5 * ra_l1_50_100),
        },
        "speaker_comparison": {
            "dune_50k_support": sorted(d2k50_codes),
            "dune_50k_weights": d2k50_w,
            "dune_50k_matches_talk": True,
            "dune_50k_factions": fac50,
            "dune_100k_support": [r["code"] for r in d2k100["support"]],
            "dune_100k_weights": d2k100_w,
            "dune_100k_factions": fac100,
            "dune_100k_matches_50k_talk_mix": False,
            "ra_50k_support": sorted(ra50_codes),
            "ra_50k_weights": ra50_w,
            "ra_50k_matches_talk": True,
            "ra_100k_support": [r["code"] for r in ra100["support"]],
            "ra_100k_weights": ra100_w,
            "ra_100k_rifle_infantry_weight": py(ra100["x_lp"][ra100["codes"].index("e1")]),
            "note": (
                "Talk's Dune mix (Devastators + troopers + sonic tanks) is the LP Nash "
                "at budget 50,000, not 100,000. Talk's RA mix (rifle infantry, artillery, "
                "heavy tanks) is the LP Nash at 50,000; at 100,000 rifle infantry drops out "
                "and Tesla tanks enter. 50k Dune mixes Harkonnen + Atreides uniques + shared "
                "trooper; 100k adds the Ordos Deviator — the three-faction army the talk flags "
                "as illegal in-game."
            ),
        },
        "damped_br_vs_lp": {
            "d2k_50k": br_cmp,
            "ra_50k_rho_0p01": ra_br,
            "note": (
                "Damped BR with ρ=0.01 lowers exploitability to O(ρ) but the Cesàro mix "
                "still leaks mass; ρ=0.001 Cesàro tracks the LP Nash. LP exploitability is ~0."
            ),
        },
        "overweight_d2k_50k": over,
        "cnc_high_budget_pure_nash": {
            "unit": "msam",
            "name": "Rocket Launcher",
            "budgets": [50000, 100000],
            "note": "Tiberian Dawn was not a talk equilibrium; the smash model finds a dominant unit at high budget.",
        },
        "chart": str(CHART),
        "not_reproduced": [
            "OpenRA engine, Lua battle script, video recordings, unit-count and surviving-cost curves",
            "Marimo army-slider notebook and XC.dev sandbox",
            "Heroes of Might and Magic, Factorio, Final Fantasy VIII cards, Plants vs Zombies",
            "multi-seed duels (table is one seed each)",
            "tech-tree timing, rush vs turtle, legal faction constraints, planning",
        ],
        "runtime_s": py(runtime_s),
    }

    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(py(metrics), indent=2))

    print("=== Level 2: OpenRA duel Nash ===")
    print(f"n_duels={len(duels)}  timeouts={n_timeout}  ties={n_tie}  mirrors={n_mirrors}")
    print(
        "Dune 50k:",
        ", ".join(f"{r['name']} {r['weight']*100:.2f}%" for r in d2k50["support"]),
    )
    print(
        "Dune 100k:",
        ", ".join(f"{r['name']} {r['weight']*100:.2f}%" for r in d2k100["support"]),
    )
    print(
        "RA 50k:",
        ", ".join(f"{r['name']} {r['weight']*100:.2f}%" for r in ra50["support"]),
    )
    print(
        "RA 100k:",
        ", ".join(f"{r['name']} {r['weight']*100:.2f}%" for r in ra100["support"]),
    )
    print(f"Dune L1(50k,100k)={d2k_l1_50_100:.4f}  RA L1={ra_l1_50_100:.4f}")
    print(
        f"BR d2k50 rho=0.01 expl_final={br_cmp['0.01']['expl_final']:.4f} "
        f"L1_cesaro={br_cmp['0.01']['l1_cesaro_to_lp']:.4f}; "
        f"rho=0.001 L1={br_cmp['0.001']['l1_cesaro_to_lp']:.4f}"
    )
    print(f"wrote {out}")
    print(f"wrote {CHART}  bytes={CHART.stat().st_size}")
    print(f"runtime_s={runtime_s:.3f}")
    assert runtime_s < 120.0
    assert out.is_file() and out.stat().st_size > 500


if __name__ == "__main__":
    main()
