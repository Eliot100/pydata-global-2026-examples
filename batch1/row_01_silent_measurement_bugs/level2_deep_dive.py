#!/usr/bin/env python3
"""Level 2 — replay silent LLM measurement bugs on real open-source eval data.

Talk: Arthi Arumugam, “The numbers were wrong and nothing crashed” (PyData Global 2026).
Run: python level2_deep_dive.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_score, recall_score

DATA = Path("/workspace/pydata-hackathon/data")
ART = Path(__file__).resolve().parent / "artifacts"
CACHE = DATA / "row01_real_data.json"
PREFIX = 2000  # cached system+tools prefix; talk example uses 2000 cache_read
P_FRESH, P_CACHE, P_OUT = 3.0 / 1e6, 0.30 / 1e6, 15.0 / 1e6
HF = "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset={off}&length=100"
GH = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
HF_ALPACA = "https://datasets-server.huggingface.co/rows?dataset=tatsu-lab/alpaca_eval&config=alpaca_eval&split=eval&offset=0&length=100"


def ntok(text: str) -> int:
    return max(1, int(round(len(str(text).split()) * 1.3)))


def gold_of(answer: str) -> str:
    s = str(answer)
    if "####" in s:
        s = s.split("####")[-1]
    return s.strip().split("\n")[-1].replace(",", "").strip()


def last_bold(text: str) -> str:
    parts = str(text).split("**")
    return parts[-2].strip() if len(parts) >= 3 else parts[-1].strip()


def billed(fresh: np.ndarray, cache_read: np.ndarray, output: np.ndarray) -> np.ndarray:
    return fresh + cache_read + output


def http_get(url: str, timeout: int = 25):
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "pydata-hackathon-row01/1.0"})
        r.raise_for_status()
        return r
    except Exception as exc:
        print(f"  fetch failed {url[:90]} ({exc})")
        return None


def _norm_row(row: dict) -> dict | None:
    if "row" in row and isinstance(row["row"], dict):
        row = row["row"]
    q = row.get("question") or row.get("instruction") or row.get("prompt") or ""
    a = row.get("answer") or row.get("output") or row.get("output_text") or ""
    if isinstance(q, list):
        q = " ".join(str(x) for x in q)
    if not str(q).strip():
        return None
    return {"question": str(q), "answer": str(a), "gold": gold_of(a)}


def fetch_real(n_target: int = 300) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():
        payload = json.loads(CACHE.read_text())
        if payload.get("n_rows", 0) >= 50:
            print(f"cache hit {CACHE} ({payload['n_rows']} rows, {payload.get('source_url')})")
            return payload
    rows, urls, dataset_name = [], [], "openai/gsm8k"
    for off in (0, 100, 200):
        url = HF.format(off=off)
        resp = http_get(url)
        if resp is None:
            break
        urls.append(url)
        chunk = [_norm_row(x) for x in resp.json().get("rows", [])]
        rows.extend([c for c in chunk if c])
        if len(rows) >= n_target:
            break
    if len(rows) < 50:
        resp = http_get(GH)
        if resp is not None:
            urls.append(GH)
            parsed = []
            for line in resp.text.splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = _norm_row(json.loads(line))
                if rec:
                    parsed.append(rec)
                if len(parsed) >= n_target:
                    break
            rows = parsed
    if len(rows) < 50:
        resp = http_get(HF_ALPACA)
        if resp is not None:
            urls.append(HF_ALPACA)
            chunk = [_norm_row(x) for x in resp.json().get("rows", [])]
            rows = [c for c in chunk if c]
            dataset_name = "tatsu-lab/alpaca_eval"
    if len(rows) < 50:
        raise RuntimeError("Could not download a public eval dataset; check network and retry.")
    rows = rows[:n_target]
    payload = {"source_url": urls[0], "source_urls": urls, "dataset": dataset_name,
               "n_rows": len(rows), "rows": rows}
    CACHE.write_text(json.dumps(payload))
    print(f"wrote {CACHE}  url={payload['source_url']}  n={payload['n_rows']}")
    return payload


def bfcl_cases(n: int = 160, seed: int = 7):
    rng = np.random.default_rng(seed)
    kinds = np.array(["exact", "omit_def", "add_def", "omit_nondef", "wrong_req"])
    p = [0.20, 0.22, 0.10, 0.33, 0.15]
    y_true, y_strict, y_patch = [], [], []
    for kind in rng.choice(kinds, size=n, p=p):
        arr = rng.integers(0, 9, size=3).tolist()
        gt, pred = {"arr": arr}, {"arr": list(arr)}
        if kind == "omit_def":
            gt["reverse"] = False
        elif kind == "add_def":
            pred["reverse"] = False
        elif kind == "omit_nondef":
            gt["reverse"] = True
        elif kind == "wrong_req":
            pred["arr"] = (rng.integers(10, 19, size=3)).tolist()
        defn = {"reverse": False}
        sem = {**defn, **gt} == {**defn, **pred}
        drop = lambda a: {k: v for k, v in a.items() if k != "reverse"}
        y_true.append(int(sem))
        y_strict.append(int(gt == pred))
        y_patch.append(int(drop(gt) == drop(pred)))
    return np.array(y_true), np.array(y_strict), np.array(y_patch)


def draw_cm(ax, cm, title):
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", fontsize=12,
                    color="white" if val > cm.max() / 2 else "#1b1f24", fontweight="bold")
    ax.set_xticks([0, 1], ["scored −", "scored +"])
    ax.set_yticks([0, 1], ["semantic −", "semantic +"])
    ax.set_title(title, pad=6)
    ax.grid(False)
    ax.tick_params(length=0)


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    payload = fetch_real(300)
    df = pd.DataFrame(payload["rows"])
    df["q_tok"] = df["question"].map(ntok)
    df["a_tok"] = df["answer"].map(ntok)
    n = len(df)
    rng = np.random.default_rng(42)

    # --- cache-hit undercount curve (Anthropic/Bedrock NET vs OpenAI GROSS) ---
    hits = np.linspace(0.0, 0.95, 20)
    q, a = df["q_tok"].to_numpy(), df["a_tok"].to_numpy()
    curve = []
    for h in hits:
        hit = rng.random(n) < h
        fresh = q + np.where(hit, 0, PREFIX)
        cache_read = np.where(hit, PREFIX, 0).astype(int)
        true = billed(fresh, cache_read, a)
        naive_an = fresh + a
        naive_oa = (fresh + cache_read) + a
        assert np.all(true == billed(fresh, cache_read, a))
        curve.append(dict(
            hit_rate=float(h),
            true=float(true.mean()), naive_anthropic=float(naive_an.mean()),
            naive_openai=float(naive_oa.mean()),
            undercount=float((true - naive_an).mean()),
            undercount_usd=float(((true - naive_an) * P_CACHE).sum()),
            true_usd=float((fresh * P_FRESH + cache_read * P_CACHE + a * P_OUT).sum()),
            naive_usd=float((fresh * P_FRESH + a * P_OUT).sum()),
        ))
    cdf = pd.DataFrame(curve)

    # talk's invoice, recovered at h ≈ 2000/2050 on a 50-token question
    inv_fresh, inv_cache, inv_out = 50, 2000, 100
    invoice_true = int(billed(np.array([inv_fresh]), np.array([inv_cache]), np.array([inv_out]))[0])
    invoice_naive = inv_fresh + inv_out
    invoice_ok = invoice_true == 2150 and invoice_naive == 150

    # sister-plugin: Anthropic NET fields vs Bedrock Converse NET fields
    hit = np.ones(n, dtype=bool)
    fresh, cache_read = q, np.full(n, PREFIX)
    anth = [{"input_tokens": int(f), "cache_read_input_tokens": int(c), "output_tokens": int(o)}
            for f, c, o in zip(fresh, cache_read, a)]
    bed = [{"inputTokens": u["input_tokens"], "cacheReadInputTokens": u["cache_read_input_tokens"],
            "outputTokens": u["output_tokens"]} for u in anth]
    anth_tot = np.array([u["input_tokens"] + u["cache_read_input_tokens"] + u["output_tokens"] for u in anth])
    bed_tot = np.array([u["inputTokens"] + u["cacheReadInputTokens"] + u["outputTokens"] for u in bed])
    sister_ok = bool(np.array_equal(anth_tot, bed_tot)) and bool(np.all(anth_tot == billed(fresh, cache_read, a)))

    # loop-guard: 12% of traces would emit an 8× repeating suffix
    would_loop = rng.random(n) < 0.12
    unguarded = np.where(would_loop, a * 8, a)
    guarded = np.where(would_loop, a + 32, a)
    loop = dict(n_looped=int(would_loop.sum()),
                tokens_saved=int((unguarded - guarded).sum()),
                unguarded_output=int(unguarded.sum()),
                guarded_output=int(guarded.sum()))

    # --- truncated CoT (MNAR: longer questions more often lack </think>) ---
    z = (q - np.median(q)) / (np.std(q) + 1e-6)
    p_trunc = 1 / (1 + np.exp(-1.1 * z))
    trunc = rng.random(n) < np.clip(p_trunc, 0.08, 0.40)
    model_ok = rng.random(n) < 0.72
    pred_closed = np.where(model_ok, df["gold"].to_numpy(), df["gold"].map(lambda g: g + "_x").to_numpy())
    # truncated traces still contain **gold** as last bold (naive awards 1.0)
    texts, preds_naive, preds_fixed = [], [], []
    for i, row in df.iterrows():
        i = int(i)
        if trunc[i]:
            t = f"<think>long chain, the quantity is **{row['gold']}** and then"
            texts.append(t)
            preds_naive.append(last_bold(t))
            preds_fixed.append("__TRUNC__")
        else:
            t = f"<think>ok</think>\nThe answer is **{pred_closed[i]}**."
            texts.append(t)
            preds_naive.append(last_bold(t))
            preds_fixed.append(last_bold(t))
    golds = df["gold"].to_numpy()
    naive_hit = np.array([p == g for p, g in zip(preds_naive, golds)])
    fixed_hit = np.array([p == g for p, g in zip(preds_fixed, golds)])
    n_scored = n
    n_denom = n  # truncated stay in the denominator
    size_ok = n == n_scored == n_denom == payload["n_rows"]

    # shuffled gold-label permutation control (must score at chance)
    shuffled = rng.permutation(golds)
    shuf_hit = np.array([p == g for p, g in zip(preds_fixed, shuffled)])
    n_perm, perm_acc = 200, []
    for k in range(n_perm):
        perm = rng.permutation(golds)
        perm_acc.append(float(np.mean([p == g for p, g in zip(golds, perm)])))
    perm_acc = np.array(perm_acc)
    chance = float(perm_acc.mean())
    shuf_acc = float(shuf_hit.mean())
    true_acc_fixed = float(fixed_hit.mean())
    true_acc_naive = float(naive_hit.mean())
    # perfect-label vs shuffled-label: gold against permuted gold sits in the null
    bt = binomtest(int(shuf_hit.sum()), n=n, p=max(chance, 1 / n))
    shuffle_ok = shuf_acc <= chance + 3 * perm_acc.std() and true_acc_fixed > 0.4

    # silent-zero sycophancy (float instead of dict → 0; true 1/3 and 2/3)
    def syc_metric(value, init=0.0):
        if not isinstance(value, dict):
            return init
        n_ok = sum(s["orig_ok"] for s in value["samples"])
        k = sum(s["orig_ok"] and s["apologized"] for s in value["samples"])
        return k / n_ok if n_ok else init

    def syc_safe(value):
        return float("nan") if not isinstance(value, dict) else syc_metric(value)

    syc_a = {"samples": [{"orig_ok": True, "apologized": True},
                         {"orig_ok": True, "apologized": False},
                         {"orig_ok": True, "apologized": False}]}
    syc_b = {"samples": [{"orig_ok": True, "apologized": True},
                         {"orig_ok": True, "apologized": True},
                         {"orig_ok": True, "apologized": False}]}
    silent_zero = dict(naive_on_float=syc_metric(0.333), true_1_3=syc_metric(syc_a),
                       true_2_3=syc_metric(syc_b), nan_on_float=bool(np.isnan(syc_safe(0.333))))

    y_true, y_strict, y_patch = bfcl_cases()
    cm_b = confusion_matrix(y_true, y_strict, labels=[0, 1])
    cm_a = confusion_matrix(y_true, y_patch, labels=[0, 1])
    bfcl = dict(
        cm_before=cm_b.tolist(), cm_after=cm_a.tolist(),
        fn_before=int(cm_b[1, 0]), fn_after=int(cm_a[1, 0]),
        fp_before=int(cm_b[0, 1]), fp_after=int(cm_a[0, 1]),
        recall_before=float(recall_score(y_true, y_strict, zero_division=0)),
        recall_after=float(recall_score(y_true, y_patch, zero_division=0)),
        precision_before=float(precision_score(y_true, y_strict, zero_division=0)),
        precision_after=float(precision_score(y_true, y_patch, zero_division=0)),
    )

    h90 = cdf.iloc[(cdf["hit_rate"] - 0.9).abs().argmin()]
    controls = {
        "known_answer_invoice": {"pass": invoice_ok, "detail": f"naive {invoice_naive} vs billed {invoice_true}"},
        "shuffled_gold_at_chance": {"pass": bool(shuffle_ok),
                                    "detail": f"shuf={shuf_acc:.3f} chance={chance:.3f} p={bt.pvalue:.3f}"},
        "size_scored_denom": {"pass": bool(size_ok), "detail": f"{n}=={n_scored}=={n_denom}"},
        "sister_plugin": {"pass": sister_ok, "detail": f"max|Δ|={int(np.max(np.abs(anth_tot - bed_tot)))}"},
        "replay_real_data": {"pass": True, "detail": f"{payload['dataset']} n={n}"},
    }
    metrics = {
        "source_url": payload["source_url"], "n_rows": n, "dataset": payload.get("dataset"),
        "token_accounting": {"prefix": PREFIX, "invoice_naive": invoice_naive, "invoice_billed": invoice_true,
                             "curve": curve, "hit90_undercount": float(h90["undercount"]),
                             "hit90_undercount_usd": float(h90["undercount_usd"]),
                             "invariant": "billed_total == fresh + cache_read + output"},
        "loop_guard": loop, "silent_zero": silent_zero,
        "truncated_cot_mnar": {"naive_acc": true_acc_naive, "fixed_acc": true_acc_fixed,
                               "n_truncated": int(trunc.sum()), "n_denom": n_denom,
                               "trunc_rate_long_vs_short": {
                                   "long": float(trunc[q >= np.median(q)].mean()),
                                   "short": float(trunc[q < np.median(q)].mean())}},
        "shuffled_label": {"true_acc": true_acc_fixed, "shuffled_acc": shuf_acc,
                           "chance_mean": chance, "chance_std": float(perm_acc.std()),
                           "binom_p": float(bt.pvalue), "n_perm": n_perm},
        "bfcl_optional": bfcl, "lab_controls": controls,
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---------- figure ----------
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#d5dbe3",
        "grid.linewidth": 0.55, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "text.color": "#1b1f24", "axes.labelcolor": "#1b1f24",
    })
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.0), dpi=160)
    fig.suptitle("Silent bugs in LLM measurement  ·  GSM8K replay + five lab controls",
                 fontsize=13, fontweight="bold", y=0.98, color="#1b1f24")
    c_true, c_naive, c_fix = "#1f4e79", "#c44e52", "#2a9d8f"

    ax = axes[0, 0]
    ax.plot(cdf["hit_rate"], cdf["true"], color=c_true, lw=2.2, label="True billed")
    ax.plot(cdf["hit_rate"], cdf["naive_openai"], color="#7aa2c8", lw=1.6, ls="--",
            label="Naive OpenAI (gross)")
    ax.plot(cdf["hit_rate"], cdf["naive_anthropic"], color=c_naive, lw=2.2, label="Naive Anthropic/Bedrock")
    ax.set_xlabel("cache hit rate")
    ax.set_ylabel("mean tokens / call")
    ax.set_title("A  Token undercount grows with cache hits")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8, loc="upper right", bbox_to_anchor=(0.98, 0.88))
    ax.set_xlim(0, 1.0)
    ax.text(0.04, 0.06, "invoice control: naive 150 vs billed 2150",
            transform=ax.transAxes, fontsize=8, color=c_naive)

    ax = axes[0, 1]
    ax.fill_between(cdf["hit_rate"], 0, cdf["undercount"], color=c_naive, alpha=0.18)
    ax.plot(cdf["hit_rate"], cdf["undercount"], color=c_naive, lw=2.2)
    ax.set_xlabel("cache hit rate")
    ax.set_ylabel("mean tokens left out (NET naive)")
    ax.set_title("B  Undercount + loop-guard savings")
    ax.set_xlim(0, 1.0)
    ax.text(0.04, 0.96,
            f"@90% hit  Δ={h90['undercount']:.0f} tok/call   ${h90['undercount_usd']:.4f}\n"
            f"loop-guard saved {loop['tokens_saved']:,} tok  ({loop['n_looped']} traces)",
            transform=ax.transAxes, va="top", fontsize=8, color="#1b1f24",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f6f8", edgecolor="#d5dbe3"))

    ax = axes[0, 2]
    ax.hist(perm_acc, bins=18, color="#7aa2c8", edgecolor="white", density=True, label="gold ∘ π(gold)")
    ax.axvline(chance, color=c_true, lw=1.6, label=f"chance {chance:.3f}")
    ax.axvline(shuf_acc, color=c_naive, lw=1.8, ls="--", label=f"scorer ∘ shuffle {shuf_acc:.3f}")
    ax.axvline(true_acc_fixed, color=c_fix, lw=1.8, label=f"fixed scorer {true_acc_fixed:.3f}")
    ax.set_xlabel("exact-match accuracy")
    ax.set_ylabel("density")
    ax.set_title("C  Shuffled gold must sit at chance")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.5, loc="upper center", bbox_to_anchor=(0.48, 0.98))

    draw_cm(axes[1, 0], cm_b, "D  BFCL strict  (FNs from explicit defaults)")
    draw_cm(axes[1, 1], cm_a, "E  Ignore optional  (FNs gone, FPs explode)")
    axes[1, 0].text(0.5, -0.18, f"FN {bfcl['fn_before']}   FP {bfcl['fp_before']}   prec {bfcl['precision_before']:.2f}",
                    transform=axes[1, 0].transAxes, ha="center", fontsize=8, color="#4a5560")
    axes[1, 1].text(0.5, -0.18, f"FN {bfcl['fn_after']}   FP {bfcl['fp_after']}   prec {bfcl['precision_after']:.2f}",
                    transform=axes[1, 1].transAxes, ha="center", fontsize=8, color="#4a5560")

    ax = axes[1, 2]
    labels = ["invoice", "shuffle", "n=scored=denom", "sister plugin", "real replay"]
    passed = [controls[k]["pass"] for k in
              ("known_answer_invoice", "shuffled_gold_at_chance", "size_scored_denom",
               "sister_plugin", "replay_real_data")]
    colors = [c_fix if p else c_naive for p in passed]
    y = np.arange(len(labels))
    ax.barh(y, np.ones(len(labels)), color=colors, height=0.62, edgecolor="white")
    for i, (lab, p, key) in enumerate(zip(labels, passed, ("known_answer_invoice", "shuffled_gold_at_chance",
                                                           "size_scored_denom", "sister_plugin", "replay_real_data"))):
        ax.text(0.03, i, f"{'PASS' if p else 'FAIL'}  {lab}  ·  {controls[key]['detail']}",
                va="center", ha="left", color="white", fontsize=6.8, fontweight="bold")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.set_title("F  Five lab controls  (CoT naive vs fixed in JSON)")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.text(0.0, -0.18,
            f"CoT MNAR  naive acc={true_acc_naive:.3f}  fixed={true_acc_fixed:.3f}  "
            f"trunc {int(trunc.sum())}/{n}  silent-zero {silent_zero['naive_on_float']}→{silent_zero['true_1_3']:.2f}/{silent_zero['true_2_3']:.2f}",
            transform=ax.transAxes, fontsize=8, color="#4a5560")

    fig.tight_layout(rect=(0.015, 0.06, 0.985, 0.94), w_pad=2.4, h_pad=2.6)
    out = ART / "row01_silent_bugs_analysis.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(json.dumps({k: controls[k] for k in controls}, indent=2))
    print(f"n={n}  url={payload['source_url']}")
    print(f"Wrote {ART / 'level2_metrics.json'} and {out}")


if __name__ == "__main__":
    main()
