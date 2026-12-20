#!/usr/bin/env python3
"""Level 1 — compounding per-step reliability + a toy GUI with short-horizon MPC.

Talk: Nevasini Sasikumar, "World Models for Long-Horizon Computer Use"
(PyData Global 2026).

This script is a labelled TOY / SIMULATION. It does not use OSWorld pixels or
an accessibility tree. It makes the talk's two claims runnable:

1. Per-step accuracy is the wrong dashboard metric: success(n) = p^n.
2. A world model (here: a tabular dynamics table learned from scripted
   exploration, 'human' demos, and failed reactive rollouts) plugged into
   short-horizon model-predictive control avoids irreversible cliffs that a
   reactive policy walks over.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

SEED = 2026
P_VALUES = (0.90, 0.95, 0.99)
N_MAX = 40
N_HIGHLIGHT = 30
N_EARLY = 10
N_EPISODES = 250
REACT_P = 0.90  # talk's 90% per-step agent
CLIFF_PENALTY = 100.0
HUMAN_FALLBACK = "HUMAN_FALLBACK"

ACTIONS = ("OPEN", "FILL", "SAVE", "SUBMIT", "CONFIRM", "CLOSE", "UNDO")
CLIFF_ACTIONS = frozenset({"SUBMIT", "CLOSE"})  # irreversible in some states


# ---------------------------------------------------------------------------
# 1. Compounding math (exact, asserted)
# ---------------------------------------------------------------------------
def compounding_table(p_values=P_VALUES, n_max=N_MAX) -> dict:
    ns = list(range(1, n_max + 1))
    curves = {f"{p:.2f}": [float(p ** n) for n in ns] for p in p_values}
    out = {
        "n": ns,
        "curves": curves,
        "p90_n10": float(0.90 ** N_EARLY),
        "p90_n30": float(0.90 ** N_HIGHLIGHT),
        "p95_n30": float(0.95 ** N_HIGHLIGHT),
        "p99_n30": float(0.99 ** N_HIGHLIGHT),
        "p90_lost_by_n10": float(1.0 - 0.90 ** N_EARLY),
        "talk_rounded": {
            "p90_n30_pct": 4.0,   # speaker: "about 4%"
            "p95_n30_pct": 21.0,  # speaker: "like 21%"
            "p99_n30_pct": 75.0,  # speaker: "three quarters"
        },
    }
    return out


# ---------------------------------------------------------------------------
# 2. Deterministic toy GUI: a report form with save/submit cliffs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class State:
    opened: bool
    n_filled: int
    n_fields: int
    saved: bool
    location: str  # form | submit_dialog | terminal
    terminal: str  # "" | success | cliff_submit | cliff_close | abandoned

    def key(self) -> tuple:
        return (self.opened, self.n_filled, self.n_fields, self.saved,
                self.location, self.terminal)

    @property
    def done(self) -> bool:
        return self.location == "terminal"

    @property
    def success(self) -> bool:
        return self.terminal == "success"

    @property
    def is_cliff(self) -> bool:
        return self.terminal.startswith("cliff")

    @property
    def progress(self) -> float:
        if self.success:
            return 1.0
        if self.is_cliff or self.terminal == "abandoned":
            return 0.0
        # checkpoints on application state (talk: code assertions, not action match)
        bits = 0.0
        bits += 0.10 * float(self.opened)
        bits += 0.55 * (self.n_filled / max(self.n_fields, 1))
        bits += 0.20 * float(self.saved and self.n_filled >= self.n_fields)
        bits += 0.15 * float(self.location == "submit_dialog")
        return bits


def start_state(n_fields: int) -> State:
    return State(False, 0, n_fields, False, "form", "")


def step(s: State, a: str) -> State:
    """Known environment dynamics. Cliffs are irreversible."""
    if s.done:
        return s
    opened, filled, n, saved, loc, term = (
        s.opened, s.n_filled, s.n_fields, s.saved, s.location, s.terminal
    )
    if a == "OPEN":
        opened = True
    elif a == "FILL":
        if opened and loc == "form":
            if filled < n:
                filled += 1
            saved = False  # extra / wrong-field fill dirties the form (a slip)
    elif a == "SAVE":
        if opened and loc == "form":
            saved = True
    elif a == "SUBMIT":
        # Cliff: submit unsaved or incomplete report — no undo.
        if not opened:
            pass
        elif loc == "form" and saved and filled >= n:
            loc = "submit_dialog"
        else:
            loc, term = "terminal", "cliff_submit"
    elif a == "CONFIRM":
        if loc == "submit_dialog":
            loc, term = "terminal", "success"
    elif a == "CLOSE":
        if loc == "submit_dialog":
            loc = "form"  # cancel the dialog (reversible)
        elif filled > 0 and not saved:
            loc, term = "terminal", "cliff_close"
        else:
            loc, term = "terminal", "abandoned"
    elif a == "UNDO":
        if loc == "form" and filled > 0:
            filled -= 1
            saved = False
    return State(opened, filled, n, saved, loc, term)


def expert_action(s: State) -> str:
    """One valid path. Eval scores the end state, not this sequence."""
    if s.done:
        return "CONFIRM"
    if not s.opened:
        return "OPEN"
    if s.location == "submit_dialog":
        return "CONFIRM"
    if s.n_filled < s.n_fields:
        return "FILL"
    if not s.saved:
        return "SAVE"
    return "SUBMIT"


def checkpoint_pass(s: State) -> dict:
    """Talk: each checkpoint is a code assertion on application state."""
    return {
        "app_open": bool(s.opened),
        "all_fields_filled": s.n_filled >= s.n_fields,
        "file_saved": bool(s.saved and s.n_filled >= s.n_fields),
        "submit_dialog": s.location == "submit_dialog",
        "report_submitted": s.terminal == "success",
    }


# ---------------------------------------------------------------------------
# 3. Transition dataset (scripted + demos + failed rollouts) + tabular world model
# ---------------------------------------------------------------------------
def scripted_episode(n_fields: int, rng: np.random.Generator) -> list[tuple]:
    """Cheap coverage: expert path plus a few random legal detours."""
    s = start_state(n_fields)
    trans = []
    for _ in range(n_fields + 12):
        if s.done:
            break
        a = expert_action(s) if rng.random() < 0.75 else str(rng.choice(ACTIONS))
        s2 = step(s, a)
        trans.append((s.key(), a, s2.key(), s2.progress, float(s2.is_cliff)))
        s = s2
    return trans


def collect_transitions(rng: np.random.Generator, n_fields_grid=(2, 4, 6, 8, 10, 12)) -> list[tuple]:
    trans: list[tuple] = []
    # scripted exploration
    for n in n_fields_grid:
        for _ in range(40):
            trans.extend(scripted_episode(n, rng))
    # 'human' demonstrations = pure expert
    for n in n_fields_grid:
        for _ in range(20):
            s = start_state(n)
            for _t in range(n + 6):
                if s.done:
                    break
                a = expert_action(s)
                s2 = step(s, a)
                trans.append((s.key(), a, s2.key(), s2.progress, float(s2.is_cliff)))
                s = s2
    # failed reactive rollouts (the states humans never visit — cliffs)
    for n in n_fields_grid:
        for _ in range(80):
            s = start_state(n)
            for _t in range(n + 10):
                if s.done:
                    break
                a = expert_action(s) if rng.random() < 0.55 else str(rng.choice(ACTIONS))
                s2 = step(s, a)
                trans.append((s.key(), a, s2.key(), s2.progress, float(s2.is_cliff)))
                s = s2
    return trans


class TabularWorldModel:
    """Count-based P(s'|s,a) plus progress / cliff heads. Supervised on transitions."""

    def __init__(self, transitions: list[tuple], rng: np.random.Generator | None = None,
                 bootstrap: bool = False):
        self.next_counts: dict[tuple, Counter] = defaultdict(Counter)
        self.progress: dict[tuple, list] = defaultdict(list)
        self.cliff: dict[tuple, list] = defaultdict(list)
        data = transitions
        if bootstrap and rng is not None and transitions:
            idx = rng.integers(0, len(transitions), size=len(transitions))
            data = [transitions[i] for i in idx]
        for sk, a, s2k, prog, cliff in data:
            key = (sk, a)
            self.next_counts[key][s2k] += 1
            self.progress[s2k].append(prog)
            self.cliff[s2k].append(cliff)
        self._prog_mean = {k: float(np.mean(v)) for k, v in self.progress.items()}
        self._cliff_mean = {k: float(np.mean(v)) for k, v in self.cliff.items()}

    def predict_next(self, s: State, a: str) -> State | None:
        key = (s.key(), a)
        counts = self.next_counts.get(key)
        if not counts:
            return None  # unknown transition — planner must not trust this
        sk = counts.most_common(1)[0][0]
        return State(*sk)

    def score_state(self, s: State) -> float:
        if s.is_cliff:
            return -CLIFF_PENALTY
        if s.success:
            return 50.0
        p = self._prog_mean.get(s.key(), s.progress)
        c = self._cliff_mean.get(s.key(), float(s.is_cliff))
        return 10.0 * p - CLIFF_PENALTY * c


def ensemble_disagrees(models: list[TabularWorldModel], s: State, a: str) -> bool:
    preds = []
    for m in models:
        sp = m.predict_next(s, a)
        preds.append(None if sp is None else sp.key())
    known = [p for p in preds if p is not None]
    if len(known) < 2:
        return True
    return len(set(known)) > 1


# ---------------------------------------------------------------------------
# 4. Reactive policy vs short-horizon MPC (model-predictive control)
# ---------------------------------------------------------------------------
def reactive_act(s: State, rng: np.random.Generator, p: float = REACT_P) -> str:
    if rng.random() < p:
        return expert_action(s)
    return str(rng.choice(ACTIONS))


def mpc_act(s: State, model: TabularWorldModel, rng: np.random.Generator,
            horizon: int = 3, n_candidates: int = 5,
            ensemble: list[TabularWorldModel] | None = None) -> tuple[str, bool]:
    """Policy proposes a handful of next actions; roll each a few imagined steps;
    execute only the first action of the best branch; replan next turn.
    If an ensemble disagrees on a cliff action, fall back (talk's guardrail).
    """
    expert = expert_action(s)
    # candidates: expert + a random handful (short tree, not a big search)
    cands = [expert]
    others = [a for a in ACTIONS if a != expert]
    rng.shuffle(others)
    for a in others:
        if len(cands) >= n_candidates:
            break
        cands.append(a)

    best_a, best_score = expert, -1e9
    used_fallback = False
    for a in cands:
        if ensemble and a in CLIFF_ACTIONS and ensemble_disagrees(ensemble, s, a):
            used_fallback = True
            continue  # do not commit to an irreversible click under disagreement
        imag = model.predict_next(s, a)
        if imag is None:
            continue
        score = model.score_state(imag)
        cur = imag
        for _h in range(horizon - 1):
            if cur.done:
                break
            ha = expert_action(cur)
            nxt = model.predict_next(cur, ha)
            if nxt is None:
                break
            score = 0.9 * score + 0.1 * model.score_state(nxt)  # short horizon: don't drift
            cur = nxt
        score += model.score_state(cur)
        if score > best_score:
            best_score, best_a = score, a
    if used_fallback and best_a in CLIFF_ACTIONS:
        best_a = expert if expert not in CLIFF_ACTIONS else "UNDO"
    return best_a, used_fallback


def run_episode(n_fields: int, mode: str, rng: np.random.Generator,
                model: TabularWorldModel | None = None,
                ensemble: list[TabularWorldModel] | None = None,
                horizon: int = 3, react_p: float = REACT_P) -> dict:
    s = start_state(n_fields)
    n_fallback = 0
    actions = []
    max_steps = n_fields + 8
    for t in range(max_steps):
        if s.done:
            break
        if mode == "reactive":
            a = reactive_act(s, rng, react_p)
            fb = False
        else:
            assert model is not None
            a, fb = mpc_act(s, model, rng, horizon=horizon, ensemble=ensemble)
        n_fallback += int(fb)
        s = step(s, a)
        actions.append(a)
    cps = checkpoint_pass(s)
    return {
        "success": int(s.success),
        "cliff": int(s.is_cliff),
        "abandoned": int(s.terminal == "abandoned"),
        "n_steps": len(actions),
        "n_fallback": n_fallback,
        "final_progress": float(s.progress),
        "checkpoints_passed": int(sum(cps.values())),
        "n_checkpoints": len(cps),
        "terminal": s.terminal or "timeout",
        "expert_len": n_fields + 4,  # OPEN + N FILL + SAVE + SUBMIT + CONFIRM
    }


def simulate(rng: np.random.Generator, model: TabularWorldModel,
             ensemble: list[TabularWorldModel]) -> dict:
    field_grid = (2, 4, 6, 8, 10, 12)  # expert lengths 6, 8, 10, 12, 14, 16
    rows = []
    for n_fields in field_grid:
        expert_len = n_fields + 4
        for mode, kwargs in (
            ("reactive", {"mode": "reactive", "model": None, "ensemble": None, "horizon": 1}),
            ("mpc_h1", {"mode": "mpc", "model": model, "ensemble": None, "horizon": 1}),
            ("mpc_h3", {"mode": "mpc", "model": model, "ensemble": None, "horizon": 3}),
            ("mpc_h3_ens", {"mode": "mpc", "model": model, "ensemble": ensemble, "horizon": 3}),
        ):
            stats = [run_episode(n_fields, rng=rng, **kwargs) for _ in range(N_EPISODES)]
            succ = float(np.mean([r["success"] for r in stats]))
            cliff = float(np.mean([r["cliff"] for r in stats]))
            fb = float(np.mean([r["n_fallback"] for r in stats]))
            rows.append({
                "n_fields": n_fields,
                "expert_len": expert_len,
                "mode": mode,
                "n_episodes": N_EPISODES,
                "success_rate": succ,
                "cliff_rate": cliff,
                "mean_fallbacks": fb,
                "mean_steps": float(np.mean([r["n_steps"] for r in stats])),
                "mean_checkpoints": float(np.mean([r["checkpoints_passed"] for r in stats])),
            })
    return {"grid": rows, "n_episodes_per_cell": N_EPISODES, "react_p": REACT_P}


def _pick(grid, mode, expert_len):
    hits = [r for r in grid if r["mode"] == mode and r["expert_len"] == expert_len]
    return hits[0] if hits else None


def main() -> None:
    t0 = __import__("time").perf_counter()
    rng = np.random.default_rng(SEED)

    comp = compounding_table()
    assert abs(comp["p90_n30"] - 0.90 ** 30) < 1e-15
    assert abs(comp["p90_n30"] - 0.042391158275216236) < 1e-12
    assert abs(comp["p95_n30"] - 0.95 ** 30) < 1e-15
    assert abs(comp["p99_n30"] - 0.99 ** 30) < 1e-15
    assert 0.03 < comp["p90_n30"] < 0.05          # ~4%
    assert 0.20 < comp["p95_n30"] < 0.23          # ~21%
    assert 0.73 < comp["p99_n30"] < 0.75          # ~74% (talk said ~75%)
    assert 0.64 < comp["p90_lost_by_n10"] < 0.66  # ~two-thirds lost by step 10

    transitions = collect_transitions(rng)
    n_cliff_tr = sum(1 for t in transitions if t[4] > 0)
    model = TabularWorldModel(transitions, rng)
    ensemble = [TabularWorldModel(transitions, rng, bootstrap=True) for _ in range(3)]

    # world-model next-state accuracy on a held-out batch of random transitions
    hold = collect_transitions(np.random.default_rng(SEED + 7))
    correct, total, unknown = 0, 0, 0
    for sk, a, s2k, _p, _c in hold:
        s = State(*sk)
        pred = model.predict_next(s, a)
        if pred is None:
            unknown += 1
            continue
        total += 1
        correct += int(pred.key() == s2k)
    wm_acc = float(correct / max(total, 1))
    assert total > 200
    assert wm_acc > 0.95  # discrete known physics, count model should be near-exact

    sim = simulate(rng, model, ensemble)
    grid = sim["grid"]

    # pedagogical asserts: planning beats reactive on the long form; cliffs drop
    long = 16  # expert length for n_fields=12
    r_long = _pick(grid, "reactive", long)
    m_long = _pick(grid, "mpc_h3", long)
    e_long = _pick(grid, "mpc_h3_ens", long)
    short = 6
    r_short = _pick(grid, "reactive", short)
    m_short = _pick(grid, "mpc_h3", short)
    assert r_long is not None and m_long is not None and e_long is not None
    assert r_short is not None and m_short is not None
    assert m_long["success_rate"] > r_long["success_rate"]
    assert m_long["cliff_rate"] < r_long["cliff_rate"]
    # short tasks: reactive is already decent (talk: stay reactive when short)
    assert r_short["success_rate"] > 0.35

    naive_p90_at_long = float(REACT_P ** long)
    summary = {
        "label": "TOY / SIMULATED",
        "seed": SEED,
        "n_episodes_per_cell": N_EPISODES,
        "react_p": REACT_P,
        "compounding": {
            "p90_n10": round(comp["p90_n10"], 8),
            "p90_n30": round(comp["p90_n30"], 8),
            "p95_n30": round(comp["p95_n30"], 8),
            "p99_n30": round(comp["p99_n30"], 8),
            "p90_n30_pct": round(100 * comp["p90_n30"], 4),
            "p95_n30_pct": round(100 * comp["p95_n30"], 4),
            "p99_n30_pct": round(100 * comp["p99_n30"], 4),
            "p90_lost_by_n10_pct": round(100 * comp["p90_lost_by_n10"], 4),
            "talk_rounded_pct": comp["talk_rounded"],
            "curve_p90": [round(x, 6) for x in comp["curves"]["0.90"]],
            "curve_p95": [round(x, 6) for x in comp["curves"]["0.95"]],
            "curve_p99": [round(x, 6) for x in comp["curves"]["0.99"]],
            "n": comp["n"],
        },
        "world_model": {
            "n_transitions": len(transitions),
            "n_cliff_transitions": int(n_cliff_tr),
            "holdout_next_state_acc": round(wm_acc, 6),
            "n_holdout_scored": total,
            "note": "Tabular P(s'|s,a) on a discrete form state machine. Proxy for the talk's pixel+a11y latent dynamics.",
        },
        "success_vs_horizon": grid,
        "highlights": {
            "reactive_success_expert16": round(r_long["success_rate"], 4),
            "mpc_h3_success_expert16": round(m_long["success_rate"], 4),
            "mpc_h3_ens_success_expert16": round(e_long["success_rate"], 4),
            "reactive_cliff_expert16": round(r_long["cliff_rate"], 4),
            "mpc_h3_cliff_expert16": round(m_long["cliff_rate"], 4),
            "mpc_h3_ens_cliff_expert16": round(e_long["cliff_rate"], 4),
            "mpc_h3_ens_mean_fallbacks_expert16": round(e_long["mean_fallbacks"], 4),
            "reactive_success_expert6": round(r_short["success_rate"], 4),
            "mpc_h3_success_expert6": round(m_short["success_rate"], 4),
            "naive_p90_pow_16": round(naive_p90_at_long, 6),
            "lift_pp_expert16": round(100 * (m_long["success_rate"] - r_long["success_rate"]), 2),
        },
        "runtime_s": None,
    }
    summary["runtime_s"] = round(__import__("time").perf_counter() - t0, 3)
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    h = summary["highlights"]
    c = summary["compounding"]
    print("=== Level 1 toy (SIMULATED) ===")
    print(f"0.90^30 = {c['p90_n30']:.6f} ({c['p90_n30_pct']:.2f}%)  "
          f"0.95^30 = {c['p95_n30_pct']:.2f}%  0.99^30 = {c['p99_n30_pct']:.2f}%")
    print(f"By step 10 a 90% agent has lost {c['p90_lost_by_n10_pct']:.2f}% of runs")
    print(f"Transitions collected: {summary['world_model']['n_transitions']} "
          f"(cliffs={summary['world_model']['n_cliff_transitions']}); "
          f"holdout next-state acc={summary['world_model']['holdout_next_state_acc']:.4f}")
    print(f"Expert-len 16: reactive success={h['reactive_success_expert16']:.3f} "
          f"cliff={h['reactive_cliff_expert16']:.3f} | "
          f"MPC H=3 success={h['mpc_h3_success_expert16']:.3f} "
          f"cliff={h['mpc_h3_cliff_expert16']:.3f} | "
          f"lift={h['lift_pp_expert16']:.1f} pp")
    print(f"Expert-len 6: reactive={h['reactive_success_expert6']:.3f} "
          f"MPC H=3={h['mpc_h3_success_expert6']:.3f}")
    print(f"Wrote {out}  runtime={summary['runtime_s']}s")
    assert out.exists() and out.stat().st_size > 200


if __name__ == "__main__":
    main()
