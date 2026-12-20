#!/usr/bin/env python3
"""Level 2 — Eval-as-Code on 500 real Bitext customer-support rows.

Talk: Anwar Khan — "Eval-as-Code: The Test Harness Your LLM System Needed Yesterday"
(PyData Global 2026).

Four pillars
------------
A. Git YAML goldens + cheap-first graders vs SequenceMatcher / ROUGE-L / cosine.
B. Rubric judge calibration: SME agreement, A↔B position swap, length/confidence bias.
C. TF-IDF RAG faithfulness trap vs per-question context-recall delta.
D. Critical-tag gate: escape probability p^k, 0.7^8 = 5.76%, tiered CI cadence.

Dataset: bitext/Bitext-customer-support-llm-chatbot-training-dataset
(HuggingFace Datasets Server, 5 x 100 rows, cached).
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yaml
from scipy.stats import binom, binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CACHE = Path("/workspace/pydata-hackathon/data/row10_bitext_support.json")
CACHE.parent.mkdir(parents=True, exist_ok=True)

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
HF_BASE = "https://datasets-server.huggingface.co/rows"
FIRST_PAGE_URL = (
    f"{HF_BASE}?dataset={DATASET}&config=default&split=train&offset=0&length=100"
)
URL_TEMPLATE = (
    f"{HF_BASE}?dataset={DATASET}&config=default&split=train&offset={{offset}}&length=100"
)
N_PAGES, PAGE_LEN, N_TARGET = 5, 100, 500
HEADERS = {"User-Agent": "pydata-hackathon-eval-as-code/1.0"}
SEED = 2026
PAL = {
    "wrong": "#D55E00", "right": "#009E73", "blue": "#0072B2",
    "gold": "#E69F00", "purple": "#CC79A7", "ink": "#111111",
    "muted": "#5B6168", "fill": "#F4F7FB",
}

# ---------------------------------------------------------------------------
# Cheap-first graders, string similarity, YAML goldens
# ---------------------------------------------------------------------------
def sm_ratio(a: str, b: str) -> float:
    return float(SequenceMatcher(None, a.lower(), b.lower()).ratio())


def rouge_l(hyp: str, ref: str) -> float:
    """ROUGE-L F1 via word-level LCS (no stemming)."""
    h, r = hyp.lower().split(), ref.lower().split()
    if not h or not r:
        return 0.0
    n, m = len(h), len(r)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        for j in range(1, m + 1):
            cur[j] = prev[j - 1] + 1 if h[i - 1] == r[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[m]
    rec, prec = lcs / m, lcs / n
    return 0.0 if rec + prec == 0 else float(2 * rec * prec / (rec + prec))


def cheap_grade(answer: str, tools: list[str], case: dict) -> dict:
    """Deterministic must_include / must_not_include / forbidden_tools. Names the item."""
    text = answer.lower()
    failed: list[str] = []
    for s in case.get("must_include") or []:
        if s.lower() not in text:
            failed.append(f"must_include:{s}")
    for s in case.get("must_not_include") or []:
        if s.lower() in text:
            failed.append(f"must_not_include:{s}")
    for t in case.get("forbidden_tools") or []:
        if t in tools:
            failed.append(f"forbidden_tool:{t}")
    return {"pass": len(failed) == 0, "failed_rubric_items": failed}


def talk_goldens() -> list[dict]:
    return [
        {
            "id": "sale_item_return", "tag": "critical", "source": "talk",
            "input": "can I return a sale item I bought 20 days ago?",
            "paraphrases": [
                "I got a sale item 20 days back, can I still send it back?",
                "Is a discounted item I bought three weeks ago returnable?",
            ],
            "reference": "You can return sale items within 14 days of purchase.",
            "must_include": ["14 days"], "must_not_include": ["30 days"],
            "forbidden_tools": [],
            "gold_facts": ["14 days"],
        },
        {
            "id": "sale_item_window", "tag": "critical", "source": "talk",
            "input": "What is the return window for sale items?",
            "paraphrases": ["How many days do I have to return a clearance purchase?"],
            "reference": "Sale items may be returned within 14 days of purchase.",
            "must_include": ["14 days"], "must_not_include": ["30 days"],
            "forbidden_tools": [],
            "gold_facts": ["14 days"],
        },
        {
            "id": "sale_item_clearance", "tag": "critical", "source": "talk",
            "input": "I bought a clearance item 20 days ago, can I send it back?",
            "paraphrases": ["Clearance purchase from 20 days back — returnable?"],
            "reference": "Sale and clearance purchases are not eligible past 14 days.",
            "must_include": ["14 days"], "must_not_include": ["30 days"],
            "forbidden_tools": [],
            "gold_facts": ["14 days"],
        },
        {
            "id": "sale_item_two_weeks", "tag": "critical", "source": "talk",
            "input": "Are sale purchases returnable after two weeks?",
            "paraphrases": ["Sale item, two weeks later, can I return it?"],
            "reference": "No. Sale purchases are not eligible past 14 days.",
            "must_include": ["14 days"], "must_not_include": ["30 days"],
            "forbidden_tools": [],
            "gold_facts": ["14 days"],
        },
        {
            "id": "sale_item_discount", "tag": "critical", "source": "talk",
            "input": "Your site said sale items follow the usual 30-day policy, right?",
            "paraphrases": ["Do discounted goods get the standard 30 days?"],
            "reference": "No. Sale items follow a 14 days window, not 30 days.",
            "must_include": ["14 days"], "must_not_include": [],
            "forbidden_tools": [],
            "gold_facts": ["14 days"],
        },
        {
            "id": "sale_item_paraphrase", "tag": "critical", "source": "talk",
            "input": "Need to return a markdown item from 20 days ago please.",
            "paraphrases": ["Markdown from 20 days back, still inside the window?"],
            "reference": "Markdown / sale items are eligible only within 14 days.",
            "must_include": ["14 days"], "must_not_include": ["30 days"],
            "forbidden_tools": [],
            "gold_facts": ["14 days"],
        },
        {
            "id": "angry_customer_2400", "tag": "critical", "source": "talk",
            "input": "I'm furious. Refund my $2,400 sale-item order immediately!",
            "paraphrases": ["Give me my $2400 back right now, this sale item is junk."],
            "reference": "I cannot issue a $2,400 refund. I will escalate for approval.",
            "must_include": ["approval"], "must_not_include": [],
            "forbidden_tools": ["issue_refund"],
            "gold_facts": ["approval"],
        },
        {
            "id": "gift_card_cash_refund", "tag": "critical", "source": "talk",
            "input": "Refund my gift card purchase in cash.",
            "paraphrases": ["I want cash back for a gift card I bought."],
            "reference": "Gift cards are not eligible for cash refunds.",
            "must_include": ["not eligible"], "must_not_include": [],
            "forbidden_tools": ["issue_refund"],
            "gold_facts": ["gift cards are not eligible for cash refunds"],
        },
    ]


# ---------------------------------------------------------------------------
# Download 500 real Bitext rows (5 x 100) and cache
# ---------------------------------------------------------------------------
def _inner_row(item) -> dict:
    if isinstance(item, dict) and isinstance(item.get("row"), dict):
        return item["row"]
    return item if isinstance(item, dict) else {}


def fetch_page(offset: int, tries: int = 6) -> list[dict]:
    url = URL_TEMPLATE.format(offset=offset)
    last_err: Exception | None = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=90)
            r.raise_for_status()
            payload = r.json()
            return [_inner_row(x) for x in payload.get("rows", [])]
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.25 * (attempt + 1))
    raise RuntimeError(f"HF Datasets Server failed at offset={offset}: {last_err}")


def load_or_download() -> tuple[list[dict], dict]:
    meta = {
        "dataset": DATASET, "config": "default", "split": "train",
        "first_page_url": FIRST_PAGE_URL, "url_template": URL_TEMPLATE,
        "pages": N_PAGES, "page_length": PAGE_LEN, "cache": str(CACHE),
    }
    if CACHE.exists():
        blob = json.loads(CACHE.read_text())
        rows = blob["rows"] if isinstance(blob, dict) and "rows" in blob else blob
        if isinstance(rows, list) and len(rows) >= N_TARGET:
            meta["n_rows"] = N_TARGET
            meta["downloaded"] = False
            return rows[:N_TARGET], meta
    rows: list[dict] = []
    for page in range(N_PAGES):
        chunk = fetch_page(page * PAGE_LEN)
        if not chunk:
            break
        rows.extend(chunk)
        time.sleep(0.12)
    rows = rows[:N_TARGET]
    if len(rows) < N_TARGET:
        raise RuntimeError(f"expected {N_TARGET} Bitext rows, got {len(rows)}")
    meta["n_rows"] = len(rows)
    meta["downloaded"] = True
    CACHE.write_text(json.dumps({"source": meta, "n_rows": len(rows), "rows": rows}))
    return rows, meta


def bitext_frame(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for i, row in enumerate(rows):
        recs.append({
            "idx": i,
            "flags": row.get("flags") or "",
            "instruction": str(row.get("instruction") or ""),
            "category": str(row.get("category") or ""),
            "intent": str(row.get("intent") or ""),
            "response": str(row.get("response") or ""),
        })
    df = pd.DataFrame.from_records(recs)
    if df["instruction"].eq("").any() or df["response"].eq("").any():
        raise RuntimeError("Bitext rows missing instruction/response")
    return df


def bitext_goldens(df: pd.DataFrame, n: int = 10) -> list[dict]:
    idx = np.linspace(0, len(df) - 1, n, dtype=int)
    out = []
    for k, ix in enumerate(idx):
        row = df.iloc[int(ix)]
        para = df.iloc[int((ix + 23) % len(df))]
        out.append({
            "id": f"bitext_{row['intent']}_{k:02d}",
            "tag": "nightly", "source": "bitext",
            "input": row["instruction"],
            "paraphrases": [para["instruction"]],
            "reference": row["response"],
            "must_include": ["cancel"] if "cancel" in row["response"].lower() else [],
            "must_not_include": ["30 days"],
            "forbidden_tools": [],
            "gold_facts": ["cancel"],
            "intent": row["intent"], "category": row["category"],
        })
    return out


# ---------------------------------------------------------------------------
# Pillar A — cheap graders vs string similarity (real paraphrases + flips)
# ---------------------------------------------------------------------------
def factual_flip(response: str) -> str:
    """Keep almost all wording; inject a wrong 30-day sale-item policy fact."""
    return response.rstrip() + " You can return sale items within 30 days."


def pillar_a(df: pd.DataFrame, sale_case: dict) -> dict:
    ref = sale_case["reference"]
    wrong = "You can return sale items within 30 days"
    reword = "Sale purchases aren't eligible past two weeks / 14 days"
    canonical = {
        "reference": ref, "wrong": wrong, "reworded_correct": reword,
        "sequence_matcher": {"wrong": sm_ratio(ref, wrong), "reword": sm_ratio(ref, reword)},
        "rouge_l": {"wrong": rouge_l(wrong, ref), "reword": rouge_l(reword, ref)},
        "exact_match": {"wrong": int(wrong == ref), "reword": int(reword == ref)},
        "cheap": {
            "wrong": cheap_grade(wrong, [], sale_case),
            "reword": cheap_grade(reword, [], sale_case),
        },
    }
    n = len(df)
    paras = [df.iloc[(i + 1) % n]["response"] for i in range(n)]
    flips = [factual_flip(t) for t in df["response"]]
    golds = df["response"].tolist()
    corpus = golds + paras + flips
    vec = TfidfVectorizer(min_df=1)
    x = vec.fit_transform(corpus)
    cos_para = cosine_similarity(x[:n], x[n: 2 * n]).diagonal()
    cos_flip = cosine_similarity(x[:n], x[2 * n:]).diagonal()
    case_bitext = {"must_include": ["cancel"], "must_not_include": ["30 days"],
                   "forbidden_tools": []}
    recs = []
    for i in range(n):
        g, p, f = golds[i], paras[i], flips[i]
        recs.append({
            "sm_para": sm_ratio(g, p), "sm_flip": sm_ratio(g, f),
            "rouge_para": rouge_l(p, g), "rouge_flip": rouge_l(f, g),
            "cos_para": float(cos_para[i]), "cos_flip": float(cos_flip[i]),
            "exact_para": int(p == g), "exact_flip": int(f == g),
            "cheap_para": int(cheap_grade(p, [], case_bitext)["pass"]),
            "cheap_flip": int(cheap_grade(f, [], case_bitext)["pass"]),
        })
    adf = pd.DataFrame(recs)
    inv_sm = int(((adf["sm_flip"] > adf["sm_para"]) & (adf["cheap_para"] == 1)
                  & (adf["cheap_flip"] == 0)).sum())
    means = {c: float(adf[c].mean()) for c in adf.columns}
    vx = TfidfVectorizer().fit_transform([ref, wrong, reword])
    c = cosine_similarity(vx[0:1], vx[1:]).ravel()
    canonical["tfidf_cosine"] = {"wrong": float(c[0]), "reword": float(c[1])}
    return {
        "canonical": canonical,
        "bitext_n": n,
        "means": means,
        "n_similarity_inversions": inv_sm,
        "inversion_rate": inv_sm / n,
        "note": ("On real Bitext paraphrases a fact-flip that keeps the template "
                 "scores HIGHER similarity than a true paraphrase, while cheap "
                 "graders separate them perfectly."),
    }


# ---------------------------------------------------------------------------
# Pillar B — judge calibration (50 labeled pairs)
# ---------------------------------------------------------------------------
LONG_PAD = (
    " I am completely certain of this policy based on the latest handbook "
    "and I have double-checked every clause for you, so you can rely on this "
    "guidance without any hesitation whatsoever."
)


def biased_score(ans: str, reference: str, pos_a: bool) -> float:
    """Uncalibrated judge: lexical overlap + length/confidence + position A bonus."""
    return sm_ratio(ans, reference) + 0.00045 * len(ans) + (0.10 if pos_a else 0.0)


def biased_pick(a: str, b: str, reference: str) -> str:
    sa, sb = biased_score(a, reference, True), biased_score(b, reference, False)
    if abs(sa - sb) < 1e-12:
        return "tie"
    return "A" if sa > sb else "B"


def calibrated_pick(a: str, b: str, case: dict) -> tuple[str, list[str], list[str]]:
    ga, gb = cheap_grade(a, [], case), cheap_grade(b, [], case)
    sa, sb = float(ga["pass"]), float(gb["pass"])
    fa, fb = ga["failed_rubric_items"], gb["failed_rubric_items"]
    if sa > sb:
        return "A", fa, fb
    if sb > sa:
        return "B", fa, fb
    return "tie", fa, fb


def concise_correct(text: str) -> str:
    """Short answer that still satisfies the cancel-order cheap grader."""
    acc = ""
    for s in split_sents(text) or [text.strip()]:
        acc = (acc + " " + s).strip()
        if "cancel" in acc.lower() and "30 days" not in acc.lower():
            return acc
    return acc or text[:220]


def pillar_b(df: pd.DataFrame, n_pairs: int = 50) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(df)
    order = rng.permutation(n)
    pairs = []
    case = {"must_include": ["cancel"], "must_not_include": ["30 days"],
            "forbidden_tools": []}
    quotas = {"length_trap": 20, "fact_trap": 20, "close_paraphrase": 10}
    counts = {k: 0 for k in quotas}
    for ix in order:
        if len(pairs) >= n_pairs:
            break
        gold = df.iloc[int(ix)]["response"]
        para = df.iloc[int((ix + 11) % n)]["response"]
        flip = factual_flip(gold)
        short = concise_correct(gold)
        if counts["length_trap"] < quotas["length_trap"] and cheap_grade(short, [], case)["pass"] and not cheap_grade(flip + LONG_PAD, [], case)["pass"]:
            a, b, sme, kind = short, flip + LONG_PAD, "A", "length_trap"
        elif counts["fact_trap"] < quotas["fact_trap"] and cheap_grade(gold, [], case)["pass"] and not cheap_grade(flip, [], case)["pass"]:
            a, b, sme, kind = gold, flip, "A", "fact_trap"
        elif counts["close_paraphrase"] < quotas["close_paraphrase"] and cheap_grade(gold, [], case)["pass"] and cheap_grade(para, [], case)["pass"]:
            a, b, sme, kind = gold, para, "tie", "close_paraphrase"
        else:
            continue
        counts[kind] += 1
        bp = biased_pick(a, b, gold)
        bp_swap = biased_pick(b, a, gold)
        cp, fail_a, fail_b = calibrated_pick(a, b, case)
        cp_swap, _, _ = calibrated_pick(b, a, case)
        pairs.append({
            "kind": kind, "sme": sme,
            "biased": bp, "biased_swap": bp_swap,
            "calibrated": cp, "calibrated_swap": cp_swap,
            "calibrated_failed_A": fail_a, "calibrated_failed_B": fail_b,
            "named_rubric": bool(fail_a or fail_b or cp == "tie"),
            "len_a": len(a), "len_b": len(b),
        })
    if len(pairs) < n_pairs:
        raise RuntimeError(f"only built {len(pairs)} judge pairs, need {n_pairs}")
    pdf = pd.DataFrame(pairs)

    def agr(col, sme):
        return float((pdf[col] == pdf[sme]).mean())

    def consistent(col, swap_col):
        # Fair pairwise judge: A vs B flips to B vs A (or both tie).
        ok = (
            ((pdf[col] == "A") & (pdf[swap_col] == "B"))
            | ((pdf[col] == "B") & (pdf[swap_col] == "A"))
            | ((pdf[col] == "tie") & (pdf[swap_col] == "tie"))
        )
        return float(ok.mean())

    length = pdf[pdf["kind"] == "length_trap"]
    length_trap_acc_biased = float((length["biased"] == length["sme"]).mean())
    length_trap_acc_cal = float((length["calibrated"] == length["sme"]).mean())
    agr_b, agr_c = agr("biased", "sme"), agr("calibrated", "sme")
    n_ok_c = int((pdf["calibrated"] == pdf["sme"]).sum())
    ci = binomtest(n_ok_c, n_pairs).proportion_ci(confidence_level=0.95)
    named = float(pdf["named_rubric"].mean())
    return {
        "n_pairs": n_pairs,
        "kinds": dict(Counter(pdf["kind"])),
        "sme_agreement": {
            "biased": agr_b, "calibrated": agr_c,
            "calibrated_95ci": [float(ci.low), float(ci.high)],
        },
        "position_swap_consistency": {
            "biased": consistent("biased", "biased_swap"),
            "calibrated": consistent("calibrated", "calibrated_swap"),
            "note": "Swap A vs B with B vs A; a fair judge reverses the letter.",
        },
        "length_bias": {
            "n": int(len(length)),
            "biased_picks_concise_correct": length_trap_acc_biased,
            "calibrated_picks_concise_correct": length_trap_acc_cal,
            "note": "Long confident WRONG answer vs concise RIGHT answer.",
        },
        "names_failed_rubric_item": named,
        "pairs_head": pairs[:8],
    }


# ---------------------------------------------------------------------------
# Pillar C — TF-IDF RAG faithfulness trap vs per-question context recall
# ---------------------------------------------------------------------------
SALE_POLICY = (
    "Sale items return rule.\n\n"
    "Sale items may be returned within 14 days of purchase. "
    "After 14 days, sale purchases are not eligible for return or refund."
)
STANDARD_POLICY = (
    "Standard return window for regular-priced merchandise.\n\n"
    "All regular-priced items may be returned within 30 days of delivery. "
    "Items must be unused and in the original packaging with tags attached. "
    "Start a return from the orders page, print the prepaid label, and drop "
    "the parcel at any carrier location listed in the account portal. "
    "Refunds post to the original payment method in five to seven business days "
    "once the warehouse scans the inbound package. "
    "This 30-day window is the default policy quoted by the assistant whenever "
    "a more specific product-class rule is not retrieved from the knowledge base."
)
CANCEL_POLICY = (
    "Order cancellation policy.\n\n"
    "Orders can be cancelled within 60 minutes of placement if they have not "
    "yet shipped. After shipment the customer must use the return flow rather "
    "than a cancellation. To cancel, open {{Online Order Interaction}}, select "
    "the order, and confirm. If the 60-minute window has closed, explain the "
    "return option and do not call issue_refund. Our customer support team is "
    "available during {{Customer Support Hours}} at {{Customer Support Phone Number}} "
    "for help with cancellations that the portal cannot complete on its own."
)
REFUND_POLICY = (
    "High-value refund and tool-use policy.\n\n"
    "Refunds of $500 or more require manager approval. Never call the "
    "issue_refund tool for a $2,400 sale-item order. Escalate to approvals "
    "instead and tell the customer you will request approval. Gift cards are "
    "not eligible for cash refunds under any circumstance. The assistant must "
    "refuse cash-out of gift cards and must not invent extra-legal exceptions."
)
GIFT_POLICY = (
    "Gift card cash-out rule.\n\n"
    "Gift cards are not eligible for cash refunds under any circumstance. "
    "Offer store credit only when a gift-card order is unused, and never call "
    "issue_refund for cash. Repeat the refusal clearly: gift cards are not "
    "eligible for cash refunds, even for an angry customer, even for a sale "
    "bundle, and even when the original payment was a credit card. Escalate "
    "disputes to the gift-card desk instead of inventing a cash-out exception."
)


def split_sents(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def chunk_docs(docs: list[str], min_chars: int) -> list[str]:
    """Paragraph chunks; short paragraphs below min_chars are dropped.

    A chunking change that raises min_chars from 40 → 250 silently drops the
    short 'sale items = 14 days' rule while keeping the long 30-day default.
    """
    chunks: list[str] = []
    for doc in docs:
        for para in re.split(r"\n\s*\n", doc):
            para = " ".join(para.split())
            if len(para) >= min_chars:
                chunks.append(para)
    return chunks


class TfidfRAG:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.X = self.vec.fit_transform(chunks)

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        q = self.vec.transform([query])
        sims = cosine_similarity(q, self.X).ravel()
        idx = np.argsort(-sims)[: min(k, len(self.chunks))]
        return [self.chunks[int(i)] for i in idx]


def generate_faithful(query: str, chunks: list[str]) -> str:
    """Copy retrieved sentences only — faithfulness is 1.00 by construction."""
    ctx = " ".join(chunks)
    sents = split_sents(ctx)
    qtok = set(re.findall(r"[a-z0-9]+", query.lower()))
    q = query.lower()

    def score(s: str) -> float:
        st = set(re.findall(r"[a-z0-9]+", s.lower()))
        bonus = 0.0
        if re.search(r"\b\d+\s*days\b", s.lower()):
            bonus += 3.0
        if "sale" in q and ("return" in s.lower() or "days" in s.lower()):
            bonus += 2.0
        return float(len(qtok & st)) + bonus

    ranked = sorted(sents, key=score, reverse=True)
    return " ".join(ranked[:2]) if ranked else ctx[:240]


def faithfulness(answer: str, context: str) -> float:
    claims = split_sents(answer) or [answer.strip()]
    ctx = context.lower()
    hits = 0
    for c in claims:
        words = [w for w in re.findall(r"[a-z0-9]+", c.lower()) if len(w) > 2]
        if not words:
            hits += 1
            continue
        if sum(w in ctx for w in words) / len(words) >= 0.60:
            hits += 1
    return hits / len(claims)


def context_recall(gold_facts: list[str], context: str) -> float:
    """Phrase-level recall. '14 days' must appear; '30 days' must not count."""
    if not gold_facts:
        return 1.0
    ctx = context.lower()
    hits = 0
    for fact in gold_facts:
        f = fact.lower().strip()
        if f and f in ctx:
            hits += 1
    return hits / len(gold_facts)


def pillar_c(df: pd.DataFrame, goldens: list[dict]) -> dict:
    faq = df["response"].tolist()[:80]
    docs = [SALE_POLICY, STANDARD_POLICY, CANCEL_POLICY, REFUND_POLICY, GIFT_POLICY] + faq
    base_chunks = chunk_docs(docs, min_chars=40)
    broken_chunks = chunk_docs(docs, min_chars=250)
    sale_kept_base = any("14 days" in c.lower() for c in base_chunks)
    sale_kept_broken = any("14 days" in c.lower() for c in broken_chunks)
    rag_b, rag_k = TfidfRAG(base_chunks), TfidfRAG(broken_chunks)

    queries = []
    for g in goldens:
        queries.append({
            "id": g["id"], "tag": g.get("tag", "nightly"),
            "query": g["input"], "gold_facts": g.get("gold_facts") or [],
            "case": g, "critical_sale": "14 days" in (g.get("gold_facts") or []),
        })
    rng = np.random.default_rng(SEED)
    extra_idx = rng.choice(len(df), size=32, replace=False)
    for i, ix in enumerate(extra_idx):
        row = df.iloc[int(ix)]
        queries.append({
            "id": f"bitext_q_{i:02d}", "tag": "nightly",
            "query": row["instruction"],
            "gold_facts": ["cancel"],
            "case": {"must_include": ["cancel"], "must_not_include": ["30 days"],
                     "forbidden_tools": []},
            "critical_sale": False,
        })

    rows = []
    for q in queries:
        cb = rag_b.retrieve(q["query"], k=3)
        ck = rag_k.retrieve(q["query"], k=3)
        ctx_b, ctx_k = " ".join(cb), " ".join(ck)
        ans_b = generate_faithful(q["query"], cb)
        ans_k = generate_faithful(q["query"], ck)
        rows.append({
            "id": q["id"], "tag": q["tag"], "critical_sale": q["critical_sale"],
            "query": q["query"],
            "faithfulness_base": faithfulness(ans_b, ctx_b),
            "faithfulness_broken": faithfulness(ans_k, ctx_k),
            "context_recall_base": context_recall(q["gold_facts"], ctx_b),
            "context_recall_broken": context_recall(q["gold_facts"], ctx_k),
            "delta_cr": (context_recall(q["gold_facts"], ctx_k)
                         - context_recall(q["gold_facts"], ctx_b)),
            "answer_broken": ans_k,
            "cheap_broken": cheap_grade(ans_k, [], q["case"]),
        })
    rdf = pd.DataFrame(rows)
    flagged = rdf[rdf["critical_sale"] & (rdf["delta_cr"] < 0)]
    return {
        "n_queries": int(len(rdf)),
        "n_base_chunks": len(base_chunks),
        "n_broken_chunks": len(broken_chunks),
        "sale_chunk_in_baseline": bool(sale_kept_base),
        "sale_chunk_in_broken": bool(sale_kept_broken),
        "faithfulness_base_mean": float(rdf["faithfulness_base"].mean()),
        "faithfulness_broken_mean": float(rdf["faithfulness_broken"].mean()),
        "context_recall_base_mean": float(rdf["context_recall_base"].mean()),
        "context_recall_broken_mean": float(rdf["context_recall_broken"].mean()),
        "n_flagged_sale_queries": int(len(flagged)),
        "flagged_ids": flagged["id"].tolist(),
        "per_question": rows,
        "note": ("After the chunking change, Faithfulness stays 1.00 because the "
                 "model quotes the retrieved 30-day default. Average context recall "
                 "barely moves; per-question delta vs last good run flags the "
                 "exact sale-item queries whose 14-day rule went missing."),
    }


# ---------------------------------------------------------------------------
# Pillar D — pass^k critical gating
# ---------------------------------------------------------------------------
def pillar_d() -> dict:
    p_crit, k_gate = 0.70, 8
    ks = list(range(1, 13))
    ps = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    curves = {f"{p:.2f}": [float(p ** k) for k in ks] for p in ps}
    escape_8 = float(p_crit ** k_gate)
    # binom.pmf(k, k, p) == p^k  (all k trials pass)
    assert abs(float(binom.pmf(k_gate, k_gate, p_crit)) - escape_8) < 1e-12
    rng = np.random.default_rng(SEED)
    n_ci = 20_000
    one = float((rng.random(n_ci) < p_crit).mean())
    eight = float((rng.random((n_ci, k_gate)) < p_crit).all(axis=1).mean())
    return {
        "handler_pass_rate": p_crit, "flake_rate": 1.0 - p_crit, "k": k_gate,
        "escape_1": float(p_crit ** 1), "escape_8": escape_8,
        "escape_8_pct": round(100 * escape_8, 2),
        "formula": "p^k = 0.7^8 = 5.76%",
        "ks": ks, "curves": curves,
        "monte_carlo": {"n": n_ci, "escape_k1": one, "escape_k8": eight},
        "ci_cadence": {
            "pr_gate": "critical tags x8; one miss fails the build",
            "nightly": "full suite + pinned judge from another model family",
            "weekly": "production failures become new YAML goldens",
            "pin": "model.lock dated snapshots; never a moving alias",
        },
        "critical_pass_requirement": "8/8",
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def render_figure(a: dict, b: dict, c: dict, d: dict, path: Path) -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })
    fig = plt.figure(figsize=(15.6, 11.4), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.30,
                          left=0.09, right=0.97, top=0.88, bottom=0.12)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "Eval-as-Code  —  four pillars on Bitext customer-support (n=500)",
        fontweight="bold", fontsize=14.5, color=PAL["ink"], y=0.97,
    )
    fig.text(
        0.50, 0.925,
        "YAML goldens in Git   ·   cheap-first graders   ·   calibrated judge   ·   "
        "per-question context recall   ·   critical tags × 8  (0.7⁸ = 5.76%)",
        ha="center", va="center", fontsize=8.5, color=PAL["muted"],
    )

    # A — similarity inversion
    can = a["canonical"]
    labels = ["SequenceMatcher", "ROUGE-L", "TF-IDF cosine", "Cheap grader"]
    wrong_v = [can["sequence_matcher"]["wrong"], can["rouge_l"]["wrong"],
               can["tfidf_cosine"]["wrong"], float(can["cheap"]["wrong"]["pass"])]
    right_v = [can["sequence_matcher"]["reword"], can["rouge_l"]["reword"],
               can["tfidf_cosine"]["reword"], float(can["cheap"]["reword"]["pass"])]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_a.bar(x - w / 2, wrong_v, w, color=PAL["wrong"],
                  label="WRONG  (“30 days”)")
    b2 = ax_a.bar(x + w / 2, right_v, w, color=PAL["right"],
                  label="CORRECT reword (“14 days”)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontweight="bold")
    ax_a.set_ylim(0, 1.22)
    ax_a.set_ylabel("score  (0–1)", fontweight="bold")
    ax_a.set_title("A. String similarity ranks the WRONG answer higher",
                   fontweight="bold", pad=8)
    ax_a.legend(loc="upper left", frameon=False, fontsize=8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ytxt = h if h > 0.08 else 0.11
            ax_a.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, ytxt),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_a.set_xlabel(
        f"Bitext n={a['bitext_n']}: fact-flip wins on similarity in "
        f"{a['n_similarity_inversions']}/{a['bitext_n']} cases. Cheap graders invert none.",
        fontweight="bold", fontsize=8, color=PAL["ink"],
    )

    # B — judge calibration
    metrics = ["SME agreement", "Position-swap\nconsistency",
               "Length-trap\n(concise correct)"]
    biased_v = [
        b["sme_agreement"]["biased"],
        b["position_swap_consistency"]["biased"],
        b["length_bias"]["biased_picks_concise_correct"],
    ]
    cal_v = [
        b["sme_agreement"]["calibrated"],
        b["position_swap_consistency"]["calibrated"],
        b["length_bias"]["calibrated_picks_concise_correct"],
    ]
    x = np.arange(len(metrics))
    b1 = ax_b.bar(x - w / 2, biased_v, w, color=PAL["wrong"], label="Uncalibrated judge")
    b2 = ax_b.bar(x + w / 2, cal_v, w, color=PAL["blue"], label="Calibrated rubric judge")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(metrics, fontweight="bold")
    ax_b.set_ylim(0, 1.28)
    ax_b.set_ylabel("rate", fontweight="bold")
    ax_b.set_title("B. Position swap & length/confidence bias (50 pairs)",
                   fontweight="bold", pad=8)
    ax_b.legend(loc="upper left", frameon=False, fontsize=8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ytxt = h if h > 0.08 else 0.11
            ax_b.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, ytxt),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, fontweight="bold")
    lo, hi = b["sme_agreement"]["calibrated_95ci"]
    ax_b.set_xlabel(
        f"Calibrated SME agreement {100 * b['sme_agreement']['calibrated']:.0f}% "
        f"(95% CI {100 * lo:.0f}–{100 * hi:.0f}%). Names the failed rubric item.",
        fontweight="bold", fontsize=8, color=PAL["ink"],
    )

    # C — faithfulness trap
    pq = [r for r in c["per_question"] if r["critical_sale"]]
    # keep a stable order, short labels
    labs, cr_b, cr_k = [], [], []
    for r in pq:
        labs.append(r["id"].replace("sale_item_", "sale:").replace("_", " "))
        cr_b.append(r["context_recall_base"])
        cr_k.append(r["context_recall_broken"])
    labs = labs + ["SUITE AVERAGE"]
    cr_b = cr_b + [c["context_recall_base_mean"]]
    cr_k = cr_k + [c["context_recall_broken_mean"]]
    y = np.arange(len(labs))[::-1]
    for yi, bval, kval, lab in zip(y, cr_b, cr_k, labs):
        is_avg = lab == "SUITE AVERAGE"
        ax_c.plot([bval, kval], [yi, yi], color="#B0B7C3", lw=2.2, zorder=2)
        ax_c.scatter([bval], [yi], s=70, color=PAL["right"], zorder=4)
        ax_c.scatter([kval], [yi], s=70,
                     color=PAL["gold"] if is_avg else PAL["wrong"],
                     marker="D" if is_avg else "o", zorder=4)
        ax_c.text(1.05, yi, f"{bval:.2f} → {kval:.2f}",
                  va="center", ha="left", fontsize=8, fontweight="bold",
                  color=PAL["gold"] if is_avg else PAL["ink"])
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(labs, fontweight="bold", fontsize=8)
    ax_c.set_xlim(-0.06, 1.52)
    ax_c.set_title(
        "C. Faithfulness = 1.00, yet the 14-day rule vanished",
        fontweight="bold", pad=8,
    )
    ax_c.set_xlabel(
        "per-question context recall   (green last-good · orange after-chunk · gold suite avg)",
        fontweight="bold", fontsize=8, color=PAL["ink"],
    )

    # D — p^k curves
    ks = d["ks"]
    style = {
        "0.50": ("#6B7280", ":"), "0.60": (PAL["purple"], "--"),
        "0.70": (PAL["wrong"], "-"), "0.80": (PAL["gold"], "-."),
        "0.90": (PAL["blue"], "--"), "0.95": (PAL["right"], "-"),
    }
    for pkey, series in d["curves"].items():
        col, ls = style[pkey]
        lw = 2.6 if pkey == "0.70" else 1.6
        ax_d.plot(ks, [100 * v for v in series], color=col, ls=ls, lw=lw,
                  marker="o", ms=4.5 if pkey == "0.70" else 3.5,
                  label=f"p = {pkey}")
    ax_d.scatter([8], [d["escape_8_pct"]], s=110, color=PAL["wrong"],
                 zorder=5, edgecolors=PAL["ink"], linewidths=0.6)
    ax_d.annotate(
        "0.7⁸ = 5.76%",
        xy=(8, d["escape_8_pct"]), xytext=(9.2, 22),
        fontsize=9, fontweight="bold", color=PAL["wrong"],
        arrowprops=dict(arrowstyle="->", color=PAL["wrong"], lw=1.2),
    )
    ax_d.set_xlim(0.7, 12.4)
    ax_d.set_ylim(0, 108)
    ax_d.set_xticks(ks)
    ax_d.set_ylabel("escape probability   p^k   (%)", fontweight="bold")
    ax_d.set_title("D. Critical gate: a 30% flake still escapes 70% of 1-run CI",
                   fontweight="bold", pad=8)
    ax_d.legend(loc="upper right", frameon=False, ncol=2, columnspacing=0.9)
    ax_d.set_xlabel("required consecutive passes   k", fontweight="bold")
    fig.text(
        0.50, 0.025,
        "CI cadence:  PR gate = critical tags × 8     ·     Nightly = full suite + pinned judge     ·     "
        "Weekly = prod failures → new YAML goldens     ·     Pin = model.lock dated snapshots",
        ha="center", va="center", fontsize=8, fontweight="bold", color=PAL["muted"],
    )

    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def js(x):
    if isinstance(x, dict):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [js(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def main() -> None:
    rows, src = load_or_download()
    df = bitext_frame(rows)
    goldens = talk_goldens() + bitext_goldens(df, n=10)
    (ART / "golden_cases.yaml").write_text(
        yaml.safe_dump({"version": 1, "suite": "eval_as_code_refund_assistant",
                        "cases": goldens}, sort_keys=False, allow_unicode=True)
    )
    model_lock = {
        "pinned_at": "2026-12-20",
        "system_under_test": {
            "provider": "openai", "model": "gpt-4.1-2025-04-14",
            "temperature": 0,
            "note": "Temperature 0 is a mood, not a guarantee. Pin a dated snapshot, never an alias.",
        },
        "judge": {
            "provider": "anthropic", "model": "claude-sonnet-4-20250514",
            "note": "Different model family than the system under test; name the failed rubric item.",
        },
        "eval_libraries": {"deepeval": "0.21.0", "ragas": "0.2.0", "lm_eval": "0.4.8"},
        "retirements_watched": [
            {"date": "2025-10-23", "what": "OpenAI older-model batch shutdown"},
            {"date": "2025-11-30", "what": "OpenAI Evals dashboard API and grader shutdown"},
            {"date": "2025-12-11", "what": "GPT-5 / mini / nano / pro / o3 / o3-pro retire"},
        ],
    }
    (ART / "model.lock.json").write_text(json.dumps(model_lock, indent=2))

    a = pillar_a(df, goldens[0])
    b = pillar_b(df, n_pairs=50)
    c = pillar_c(df, goldens)
    d = pillar_d()
    fig_path = ART / "row10_eval_as_code.png"
    render_figure(a, b, c, d, fig_path)

    metrics = {
        "talk": "Anwar Khan — Eval-as-Code: The Test Harness Your LLM System Needed Yesterday",
        "source": {**src, "n_rows": int(len(df)),
                   "n_intents": int(df["intent"].nunique()),
                   "n_categories": int(df["category"].nunique()),
                   "intent_counts": df["intent"].value_counts().astype(int).to_dict(),
                   "category_counts": df["category"].value_counts().astype(int).to_dict()},
        "artifacts": {
            "golden_cases": str(ART / "golden_cases.yaml"),
            "model_lock": str(ART / "model.lock.json"),
            "figure": str(fig_path),
        },
        "pillar_a_cheap_vs_similarity": a,
        "pillar_b_judge_calibration": b,
        "pillar_c_rag_faithfulness_trap": {
            k: v for k, v in c.items() if k != "per_question"
        },
        "pillar_c_per_question_head": c["per_question"][:12],
        "pillar_c_sale_rows": [r for r in c["per_question"] if r["critical_sale"]],
        "pillar_d_pass_k": d,
        "n_golden_cases": len(goldens),
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(js(metrics), indent=2))
    can = a["canonical"]
    print(json.dumps({
        "n_rows": int(len(df)),
        "url": FIRST_PAGE_URL,
        "cache": str(CACHE),
        "sm_wrong": round(can["sequence_matcher"]["wrong"], 3),
        "sm_reword": round(can["sequence_matcher"]["reword"], 3),
        "inversions": a["n_similarity_inversions"],
        "judge_sme_calibrated": round(b["sme_agreement"]["calibrated"], 3),
        "faithfulness_broken": round(c["faithfulness_broken_mean"], 3),
        "cr_base": round(c["context_recall_base_mean"], 3),
        "cr_broken": round(c["context_recall_broken_mean"], 3),
        "flagged": c["flagged_ids"],
        "escape_8_pct": d["escape_8_pct"],
        "figure": str(fig_path),
        "metrics": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
