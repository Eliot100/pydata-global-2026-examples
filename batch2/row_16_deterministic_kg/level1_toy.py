#!/usr/bin/env python3
"""Level 1 — Alessandro Pireno's directors-and-films kgspin demo, offline CPU.

Talk: Alessandro Pireno, "Deterministic Knowledge Graphs from Text"
(PyData Global 2026). https://www.youtube.com/watch?v=iXruVeOYGOU

A YAML *bundle* (kgspin-blueprint schema 6.3.48) is the contract: entity
types, a handful of predicates, spaCy/GLiNER evidence weights, cue
tokens, and a confidence floor. The same document + bundle must yield
the same graph twice (audits, regression tests, air-gapped text).
Agentic / temperature>0 extraction horse-trades TPs for FPs. Free-form
OpenIE explodes predicates (directed / helmed / wrote_and_directed /
created_by / filmmaker_of) so COUNT/JOIN queries fail.

kgspin 0.3.3's GLiNER / LLM backends need a ~3.4 GB Hugging Face
download and an API key for agentic flows. This script uses the
*installed* kgspin bundle schema, lineage types, provenance stamp, and
triple-hash, and runs the cue/anchor/threshold path fully offline.

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import duckdb
import kgspin
import kgspin_blueprint as bp
import kgspin_core
import numpy as np
import pandas as pd
import yaml
from kgspin_core.execution.extract_document import fact_id
from kgspin_core.models.lineage import (
    Entity,
    Evidence,
    ExtractionMethod,
    Relationship,
)
from kgspin_core.nlp.segmentation import canonicalize_text
from kgspin_core.provenance.source_span import stamp_source_spans
from kgspin_core.provenance.triple_hash import freeze_for_extraction
from sklearn.metrics import jaccard_score, precision_recall_fscore_support

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# kgspin-blueprint v6.3.48 YAML bundle (directors / films contract)
# Talk: entity types Director, Film, Studio, Award; relations DIRECTED,
# PRODUCED_BY, WON_AWARD, STARRED_IN. Cue weights + confidence floor are
# the deterministic levers. Transcript said "Glimmer"; the library is GLiNER.
# ---------------------------------------------------------------------------
FILMS_BUNDLE_YAML = """\
# kgspin-blueprint bundle instance, schema 6.3.48
# Domain contract for Wikipedia directors-and-films extraction.
# Deterministic levers live here (weights, floors, spaCy/GLiNER cues),
# not in extractor code — Pireno's "bundle / contract".
identity:
  bundle_schema_version: "6.3.48"
  name: films
  domain: films
  domain_version: "6.3.48.demo.1"
  description: >
    Directors, films, studios and awards. A handful of predicates so
    COUNT/JOIN and graph-of-graphs queries stay well-typed.
  analyst_persona: a film historian querying directors, works, studios and awards
  provenance:
    authored_by: PyData Global 2026 hackathon (Pireno / kgspin demo)
    bootstrap_edit: "Offline CPU reproduction of the directors-and-films bundle."
ontology:
  PERSON:
    stoplist: []
    DIRECTOR:
      definition: A named filmmaker who directs motion pictures.
      model_label: director
      confidence_floor: 0.50
      evidence_weights:
        anchor:  {value: 0.95, lineage: bootstrap}
        cue_claim: {value: 1.00, lineage: bootstrap}
        gliner: {value: 0.90, lineage: bootstrap}
        spacy:  {value: 0.70, lineage: bootstrap, normalization: 0.5}
        keyword: {value: 0.90, lineage: bootstrap}
        type_signature: {value: 0.50, lineage: bootstrap}
      anchors:
        - {tokens: [director, directors, filmmaker, filmmakers], birth: true, position: trailing}
      keywords: [directed, helmed, filmmaker]
      positive_examples: [Christopher Nolan, Quentin Tarantino, Greta Gerwig, Denis Villeneuve, Bong Joon-ho, Hayao Miyazaki]
    ACTOR:
      definition: A named performer appearing in a film.
      model_label: actor
      confidence_floor: 0.45
      evidence_weights:
        anchor: {value: 0.85, lineage: bootstrap}
        gliner: {value: 0.80, lineage: bootstrap}
        spacy:  {value: 0.70, lineage: bootstrap, normalization: 0.5}
      keywords: [stars, starring, cast]
      positive_examples: [Leonardo DiCaprio, Uma Thurman, Margot Robbie, Cillian Murphy]
  WORK_OF_ART:
    stoplist: []
    FILM:
      definition: A named motion picture, including live-action and animated features.
      model_label: film
      confidence_floor: 0.50
      evidence_weights:
        anchor: {value: 0.90, lineage: bootstrap}
        gliner: {value: 0.85, lineage: bootstrap}
        spacy:  {value: 0.70, lineage: bootstrap, normalization: 0.5}
        keyword: {value: 0.90, lineage: bootstrap}
      anchors:
        - {tokens: [film, movie, picture], birth: true, position: trailing}
      keywords: [film, movie, animated]
      positive_examples: [Inception, Interstellar, Oppenheimer, The Dark Knight, Pulp Fiction, Kill Bill, Spirited Away]
  ORG:
    stoplist: []
    STUDIO:
      definition: A named production studio or distributor.
      model_label: studio
      confidence_floor: 0.50
      evidence_weights:
        gliner: {value: 0.80, lineage: bootstrap}
        spacy:  {value: 0.70, lineage: bootstrap, normalization: 0.5}
        keyword: {value: 0.85, lineage: bootstrap}
      keywords: [studio, animated by, distributed by]
      positive_examples: [Studio Ghibli, Toho]
  AWARD:
    AWARD:
      definition: A named film honour (Academy Award, BAFTA, Golden Globe, Chaplin Award).
      model_label: award
      confidence_floor: 0.45
      evidence_weights:
        gliner: {value: 0.80, lineage: bootstrap}
        keyword: {value: 0.90, lineage: bootstrap}
        spacy:  {value: 0.65, lineage: bootstrap, normalization: 0.5}
      keywords: [award, accolade, oscar]
      positive_examples: [Academy Award, Golden Globe Award, BAFTA, Chaplin Award]
relationships:
  directed_by:
    query_predicate: DIRECTED
    definition: A director directed a film (inverse stored director-centric as DIRECTED).
    subject_types: [DIRECTOR]
    object_types: [FILM]
    direction: directed
    relation_kind: standard
    signal_strength: 0.35
    model_label: directed
    evidence_weights:
      anchor: {value: 1.0, lineage: bootstrap}
      cue_claim: {value: 1.0, lineage: bootstrap}
      model_proposal: {value: 0.6, lineage: bootstrap}
    confidence_floor:
      mass: 0.35
      cue_claim: 0.30
    cues:
      threshold: 0.55
      tokens:
        - {token: "written and directed by", weight: 1.00}
        - {token: "co-produced and directed by", weight: 0.95}
        - {token: "written, co-produced, and directed by", weight: 1.00}
        - {token: "directed by", weight: 1.00}
        - {token: "directorial debut", weight: 0.70}
        - {token: "filmmaker", weight: 0.40}
    anchors:
      - {tokens: ["directed by", "written and directed by"]}
    positive_examples:
      - {subject: Christopher Nolan, object: Inception}
      - {subject: Quentin Tarantino, object: Pulp Fiction}
  produced_by:
    query_predicate: PRODUCED_BY
    definition: A film was produced by a named person or studio.
    subject_types: [FILM]
    object_types: [DIRECTOR, STUDIO, ACTOR]
    direction: directed
    relation_kind: standard
    model_label: produced by
    evidence_weights:
      cue_claim: {value: 1.0, lineage: bootstrap}
      anchor: {value: 1.0, lineage: bootstrap}
    confidence_floor: {mass: 0.30, cue_claim: 0.30}
    cues:
      threshold: 0.50
      tokens:
        - {token: "produced it with", weight: 0.90}
        - {token: "produced by", weight: 1.00}
        - {token: "animated by", weight: 0.85}
        - {token: "co-produced", weight: 0.80}
    anchors:
      - {tokens: ["produced by", "produced it with", "animated by"]}
  received_award:
    query_predicate: WON_AWARD
    definition: A person received a named award.
    subject_types: [DIRECTOR, ACTOR]
    object_types: [AWARD]
    direction: directed
    relation_kind: standard
    model_label: received award
    evidence_weights:
      cue_claim: {value: 1.0, lineage: bootstrap}
      keyword: {value: 0.9, lineage: bootstrap}
    confidence_floor: {mass: 0.30, cue_claim: 0.30}
    cues:
      threshold: 0.50
      tokens:
        - {token: "accolades include", weight: 0.90}
        - {token: "academy awards", weight: 1.00}
        - {token: "received", weight: 0.70}
        - {token: "won", weight: 0.85}
        - {token: "chaplin award", weight: 1.00}
    anchors:
      - {tokens: ["accolades include", "received", "won"]}
  starred_in:
    query_predicate: STARRED_IN
    definition: A named actor starred in a film.
    subject_types: [ACTOR]
    object_types: [FILM]
    direction: directed
    relation_kind: standard
    model_label: starred in
    evidence_weights:
      cue_claim: {value: 1.0, lineage: bootstrap}
    confidence_floor: {mass: 0.30, cue_claim: 0.30}
    cues:
      threshold: 0.50
      tokens:
        - {token: "the film stars", weight: 1.00}
        - {token: "stars", weight: 0.75}
        - {token: "starring", weight: 0.90}
        - {token: "the cast includes", weight: 0.80}
    anchors:
      - {tokens: ["stars", "starring", "the film stars"]}
ner_models:
  models:
    - {name: en_core_web_sm, version: "3.8.0", role: spacy,
       note: "Pinned by kgspin-quickstart; not downloaded in this offline path."}
    - {name: gliner, role: gliner,
       note: "Talk said Glimmer; library is GLiNER. Cue/anchor path used offline."}
  merge: union
gliner_label_mode: plain_set
relationship_defaults:
  seat_choice:
    sentence_window:
      cue_claim: 0
      anchor: 0
      model_proposal: 0
"""

# Compact Wikipedia-style directors-and-films toy (CC BY-SA 4.0 phrasing).
TOY_DOCS: list[dict[str, str]] = [
    {
        "title": "Inception",
        "extract": (
            "Inception is a 2010 science fiction heist film written and directed by "
            "Christopher Nolan, who also produced it with his wife Emma Thomas. "
            "The film stars Leonardo DiCaprio as a professional thief who steals "
            "information by infiltrating his targets' subconscious."
        ),
    },
    {
        "title": "Interstellar (film)",
        "extract": (
            "Interstellar is a 2014 epic science fiction drama film directed by "
            "Christopher Nolan, who co-wrote the screenplay with his brother, "
            "Jonathan Nolan."
        ),
    },
    {
        "title": "Pulp Fiction",
        "extract": (
            "Pulp Fiction is a 1994 American crime film written and directed by "
            "Quentin Tarantino from a story he conceived with Roger Avary. "
            "The film stars John Travolta, Samuel L. Jackson, Bruce Willis, "
            "Tim Roth, Ving Rhames, and Uma Thurman."
        ),
    },
    {
        "title": "Spirited Away",
        "extract": (
            "Spirited Away is a 2001 Japanese animated fantasy film written and "
            "directed by Hayao Miyazaki. It was produced by Toshio Suzuki, "
            "animated by Studio Ghibli, and distributed by Toho."
        ),
    },
    {
        "title": "Christopher Nolan",
        "extract": (
            "Sir Christopher Edward Nolan is a British and American filmmaker. "
            "Nolan's accolades include two Academy Awards, a Golden Globe Award, "
            "and two British Academy Film Awards."
        ),
    },
    {
        "title": "Quentin Tarantino",
        "extract": (
            "Quentin Jerome Tarantino is an American filmmaker, actor, and author. "
            "Tarantino has received numerous accolades including two Academy Awards, "
            "two BAFTA Awards, and four Golden Globe Awards."
        ),
    },
]

# Surface forms that a free-form LLM/OpenIE extractor emits for the SAME fact.
OPENIE_PARAPHRASES: dict[str, list[str]] = {
    "DIRECTED": [
        "directed",
        "helmed",
        "wrote_and_directed",
        "created_by",
        "filmmaker_of",
    ],
    "PRODUCED_BY": ["produced_by", "produced", "animated_by", "produced_with"],
    "WON_AWARD": ["won", "received", "earned", "took_home"],
    "STARRED_IN": ["stars", "starred_in", "features", "headlined"],
}

ALIASES: dict[str, str] = {
    "Interstellar (film)": "Interstellar",
    "Sir Christopher Edward Nolan": "Christopher Nolan",
    "Quentin Jerome Tarantino": "Quentin Tarantino",
    "British Academy Film Awards": "BAFTA",
    "BAFTA Awards": "BAFTA",
    "Academy Awards": "Academy Award",
    "Golden Globe Awards": "Golden Globe Award",
    "Golden Globe Award": "Golden Globe Award",
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Triple:
    subject: str
    predicate: str
    object: str
    subject_type: str = ""
    object_type: str = ""
    confidence: float = 1.0
    source_doc_id: str = ""
    source_sentence: str = ""
    char_start: int = -1
    char_end: int = -1
    cue: str = ""
    method: str = "deterministic"

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    @property
    def pair(self) -> tuple[str, str]:
        return (self.subject, self.object)


@dataclass
class Mention:
    surface: str
    canonical: str
    etype: str
    start: int
    end: int


# ---------------------------------------------------------------------------
# Bundle + gazetteer
# ---------------------------------------------------------------------------
def load_bundle() -> dict[str, Any]:
    bundle = yaml.safe_load(FILMS_BUNDLE_YAML)
    assert bundle["identity"]["bundle_schema_version"] == bp.SCHEMA_VERSION
    return bundle


def gazetteer(bundle: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(canonical, type, surface) rows, longest-surface first."""
    rows: list[tuple[str, str, str]] = []
    for parent, body in bundle["ontology"].items():
        if not isinstance(body, dict):
            continue
        for tname, spec in body.items():
            if not isinstance(spec, dict):
                continue
            for ex in spec.get("positive_examples") or []:
                canon = ALIASES.get(ex, ex)
                rows.append((canon, tname, ex))
    extra = [
        ("Christopher Nolan", "DIRECTOR", "Christopher Nolan"),
        ("Quentin Tarantino", "DIRECTOR", "Quentin Tarantino"),
        ("Hayao Miyazaki", "DIRECTOR", "Hayao Miyazaki"),
        ("Emma Thomas", "ACTOR", "Emma Thomas"),
        ("Leonardo DiCaprio", "ACTOR", "Leonardo DiCaprio"),
        ("John Travolta", "ACTOR", "John Travolta"),
        ("Samuel L. Jackson", "ACTOR", "Samuel L. Jackson"),
        ("Bruce Willis", "ACTOR", "Bruce Willis"),
        ("Tim Roth", "ACTOR", "Tim Roth"),
        ("Ving Rhames", "ACTOR", "Ving Rhames"),
        ("Uma Thurman", "ACTOR", "Uma Thurman"),
        ("Toshio Suzuki", "ACTOR", "Toshio Suzuki"),
        ("Studio Ghibli", "STUDIO", "Studio Ghibli"),
        ("Toho", "STUDIO", "Toho"),
        ("Academy Award", "AWARD", "Academy Awards"),
        ("Academy Award", "AWARD", "Academy Award"),
        ("Golden Globe Award", "AWARD", "Golden Globe Award"),
        ("Golden Globe Award", "AWARD", "Golden Globe Awards"),
        ("BAFTA", "AWARD", "British Academy Film Awards"),
        ("BAFTA", "AWARD", "BAFTA Awards"),
        ("BAFTA", "AWARD", "BAFTA"),
        ("Inception", "FILM", "Inception"),
        ("Interstellar", "FILM", "Interstellar"),
        ("Pulp Fiction", "FILM", "Pulp Fiction"),
        ("Spirited Away", "FILM", "Spirited Away"),
    ]
    rows.extend(extra)
    # longest surface first so "Golden Globe Awards" wins over "Golden Globe"
    rows.sort(key=lambda r: -len(r[2]))
    return rows


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """kgspin-shaped splitter: break on `.!?` + space + capital, keep offsets.

    ``kgspin_core.nlp.segmentation.segment_sentences`` refuses to run
    without a bound linguistic pack; the break regex is the same one.
    Invariant: ``text[start:end] == sentence``.
    """
    break_re = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    out: list[tuple[str, int, int]] = []
    cursor = 0
    for m in break_re.finditer(text):
        seg = text[cursor:m.start()]
        if seg.strip():
            out.append((seg, cursor, cursor + len(seg)))
        cursor = m.end()
    tail = text[cursor:]
    if tail.strip():
        out.append((tail, cursor, cursor + len(tail)))
    return out


def find_mentions(sentence: str, sent_start: int, gaz: list[tuple[str, str, str]]) -> list[Mention]:
    hits: list[Mention] = []
    occupied: list[tuple[int, int]] = []
    lower = sentence
    for canon, etype, surface in gaz:
        start = 0
        while True:
            i = lower.find(surface, start)
            if i < 0:
                break
            j = i + len(surface)
            # word-ish boundary
            left_ok = i == 0 or not lower[i - 1].isalnum()
            right_ok = j == len(lower) or not lower[j].isalnum()
            if left_ok and right_ok:
                overlap = any(not (j <= a or i >= b) for a, b in occupied)
                if not overlap:
                    hits.append(Mention(surface, canon, etype, sent_start + i, sent_start + j))
                    occupied.append((i, j))
            start = i + 1
    hits.sort(key=lambda m: m.start)
    return hits


def rel_specs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    specs = []
    for name, spec in bundle["relationships"].items():
        cues = []
        block = spec.get("cues") or {}
        for tok in block.get("tokens") or []:
            cues.append((tok["token"], float(tok.get("weight", 1.0))) )
        for anc in spec.get("anchors") or []:
            for t in anc.get("tokens") or []:
                if not any(t.lower() == c[0].lower() for c in cues):
                    cues.append((t, 1.0))
        cues.sort(key=lambda c: -len(c[0]))
        floor = spec.get("confidence_floor") or {}
        if isinstance(floor, dict):
            thresh = float(floor.get("cue_claim", floor.get("mass", 0.3)))
        else:
            thresh = float(floor)
        cue_thresh = float((spec.get("cues") or {}).get("threshold", thresh))
        ew = spec.get("evidence_weights") or {}
        cue_w = float((ew.get("cue_claim") or {}).get("value", 1.0))
        specs.append({
            "name": name,
            "query": spec.get("query_predicate", name.upper()),
            "subject_types": list(spec.get("subject_types") or []),
            "object_types": list(spec.get("object_types") or []),
            "cues": cues,
            "threshold": max(thresh, cue_thresh) * 0.5,  # mass * cue_claim operating point
            "cue_weight": cue_w,
        })
    return specs


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------
def _score(weight: float, cue_w: float) -> float:
    return float(np.clip(weight * cue_w, 0.0, 1.0))


def extract_deterministic(
    docs: list[dict[str, str]],
    bundle: dict[str, Any],
    *,
    weight_overrides: dict[str, float] | None = None,
    threshold_override: float | None = None,
) -> list[Triple]:
    gaz = gazetteer(bundle)
    specs = rel_specs(bundle)
    ov = weight_overrides or {}
    triples: list[Triple] = []
    seen: set[tuple[str, str, str, str]] = set()
    title_type = {ALIASES.get(d["title"], re.sub(r"\s*\(.*?\)\s*$", "", d["title"])): None for d in docs}

    # Seed title types from gazetteer
    gaz_map = {(s.lower()): (c, t) for c, t, s in gaz}
    for d in docs:
        raw = d["title"]
        canon = ALIASES.get(raw, re.sub(r"\s*\(.*?\)$", "", raw).strip())
        hit = gaz_map.get(raw.lower()) or gaz_map.get(canon.lower())
        title_type[canon] = hit[1] if hit else None

    for doc in docs:
        raw_title = doc["title"]
        title = ALIASES.get(raw_title, re.sub(r"\s*\(.*?\)$", "", raw_title).strip())
        text = canonicalize_text(doc["extract"])
        for sent, s0, s1 in split_sentences(text):
            mentions = find_mentions(sent, s0, gaz)
            # Protagonist: the page title is in-scope for this document
            ttype = title_type.get(title)
            if ttype and not any(m.canonical == title for m in mentions):
                mentions.append(Mention(title, title, ttype, s0, s0))
            by_type: dict[str, list[Mention]] = {}
            for m in mentions:
                by_type.setdefault(m.etype, []).append(m)
            sent_lc = sent.lower()
            for spec in specs:
                for cue, w0 in spec["cues"]:
                    w = ov.get(f"{spec['query']}:{cue}", ov.get(cue, w0))
                    if cue.lower() not in sent_lc:
                        continue
                    mass = _score(w, spec["cue_weight"])
                    thresh = spec["threshold"] if threshold_override is None else threshold_override
                    if mass < thresh:
                        continue
                    subj_cands = [m for t in spec["subject_types"] for m in by_type.get(t, [])]
                    obj_cands = [m for t in spec["object_types"] for m in by_type.get(t, [])]
                    # PRODUCED_BY / STARRED_IN / DIRECTED use type signature in one sentence
                    for subj in subj_cands:
                        for obj in obj_cands:
                            if subj.canonical == obj.canonical:
                                continue
                            # DIRECTED is director-centric: skip filmmaker-only cue without "directed"
                            if spec["query"] == "DIRECTED" and cue == "filmmaker" and "directed" not in sent_lc:
                                continue
                            key = (subj.canonical, spec["query"], obj.canonical, sent)
                            if key in seen:
                                continue
                            seen.add(key)
                            triples.append(Triple(
                                subject=subj.canonical,
                                predicate=spec["query"],
                                object=obj.canonical,
                                subject_type=subj.etype,
                                object_type=obj.etype,
                                confidence=round(mass, 4),
                                source_doc_id=raw_title,
                                source_sentence=sent,
                                char_start=s0,
                                char_end=s1,
                                cue=cue,
                                method="deterministic",
                            ))
    triples.sort(key=lambda t: t.key)
    return triples


def extract_stochastic(
    docs: list[dict[str, str]],
    bundle: dict[str, Any],
    rng: np.random.Generator,
    temperature: float = 0.70,
) -> list[Triple]:
    """Schema-constrained, temperature>0: same predicates, TP/FP horse-trade."""
    base = extract_deterministic(docs, bundle)
    # Weak candidates: lower the floor so extras exist to sample
    weak = extract_deterministic(docs, bundle, threshold_override=0.12)
    pool = {t.key: t for t in weak}
    for t in base:
        pool[t.key] = t
    kept: list[Triple] = []
    for t in pool.values():
        logit = (t.confidence - 0.40) / max(temperature, 1e-6)
        p = 1.0 / (1.0 + np.exp(-logit))
        p = float(np.clip(p, 0.15, 0.97))
        if rng.random() < p:
            kept.append(Triple(**{**t.__dict__, "method": "stochastic", "confidence": round(p, 4)}))
    # Horse-trade FPs: same-sentence entity pairs with a wrong schema predicate
    gaz = gazetteer(bundle)
    extra_pred = ["DIRECTED", "PRODUCED_BY", "STARRED_IN", "WON_AWARD"]
    for doc in docs:
        text = canonicalize_text(doc["extract"])
        title = ALIASES.get(doc["title"], re.sub(r"\s*\(.*?\)$", "", doc["title"]).strip())
        for sent, s0, s1 in split_sentences(text):
            ments = find_mentions(sent, s0, gaz)
            if len(ments) < 2:
                continue
            if rng.random() > 0.35:
                continue
            a, b = rng.choice(np.array(ments, dtype=object), size=2, replace=False)
            pred = extra_pred[int(rng.integers(0, len(extra_pred)))]
            if a.canonical == b.canonical:
                continue
            kept.append(Triple(
                subject=str(a.canonical), predicate=pred, object=str(b.canonical),
                subject_type=a.etype, object_type=b.etype,
                confidence=round(float(rng.uniform(0.35, 0.65)), 4),
                source_doc_id=doc["title"], source_sentence=sent,
                char_start=s0, char_end=s1, cue="agentic_sample",
                method="stochastic",
            ))
    # Dedup keeping first
    out, seen = [], set()
    for t in kept:
        if t.key in seen:
            continue
        seen.add(t.key)
        out.append(t)
    out.sort(key=lambda t: t.key)
    return out


def extract_openie(
    docs: list[dict[str, str]],
    bundle: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> list[Triple]:
    """No-schema OpenIE: emit surface / paraphrased predicates (predicate explosion)."""
    schema = extract_deterministic(docs, bundle)
    out: list[Triple] = []
    for i, t in enumerate(schema):
        forms = OPENIE_PARAPHRASES.get(t.predicate, [t.predicate.lower()])
        if rng is None:
            pred = forms[0]
            if t.cue and "written and directed" in t.cue:
                pred = "wrote_and_directed"
            elif t.cue and "animated" in t.cue:
                pred = "animated_by"
            elif t.cue and "produced it with" in t.cue:
                pred = "produced_with"
        else:
            pred = forms[int(rng.integers(0, len(forms)))]
        out.append(Triple(**{**t.__dict__, "predicate": pred, "method": "openie"}))
    out.sort(key=lambda t: t.key)
    return out


# ---------------------------------------------------------------------------
# kgspin lineage / provenance (real types, offline)
# ---------------------------------------------------------------------------
def as_kgspin_relationships(triples: list[Triple], bundle: dict[str, Any]) -> list[Relationship]:
    rels: list[Relationship] = []
    bname = bundle["identity"]["name"]
    for t in triples:
        ev = Evidence(
            source_document=t.source_doc_id,
            chunk_id=f"{t.source_doc_id}#0",
            sentence_index=0,
            sentence_text=t.source_sentence,
            character_span=None,
        )
        subj = Entity(
            id=f"PERSON|norm|{t.subject}",
            text=t.subject,
            normalized_text=t.subject,
            entity_type=t.subject_type or "ENTITY",
            confidence=t.confidence,
            evidence=ev,
            extraction_method=ExtractionMethod.DETERMINISTIC_MAPPING,
        )
        obj = Entity(
            id=f"ENTITY|norm|{t.object}",
            text=t.object,
            normalized_text=t.object,
            entity_type=t.object_type or "ENTITY",
            confidence=t.confidence,
            evidence=ev,
            extraction_method=ExtractionMethod.DETERMINISTIC_MAPPING,
        )
        rid = fact_id(subj.id, t.predicate, obj.id)
        rels.append(Relationship(
            id=rid,
            subject=subj,
            predicate=t.predicate,
            object=obj,
            confidence=t.confidence,
            evidence=ev,
            extraction_method=(
                ExtractionMethod.DETERMINISTIC_MAPPING
                if t.method == "deterministic"
                else ExtractionMethod.AGENTIC_FLASH
            ),
            extraction_bundle=bname,
            threshold_used=0.35,
            rationale_code=f"CUE_{t.cue}".replace(" ", "_").upper()[:40],
            metadata={"source_span": {"char_start": t.char_start, "char_end": t.char_end}},
        ))
    return rels


def jaccard_sets(a: Iterable[tuple], b: Iterable[tuple]) -> float:
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


def prf_keys(pred: list[Triple], gold: set[tuple[str, str, str]]) -> dict[str, float]:
    universe = sorted(set(t.key for t in pred) | gold)
    if not universe:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "jaccard": 1.0, "tp": 0, "fp": 0, "fn": 0}
    y_true = [1 if k in gold else 0 for k in universe]
    y_pred = [1 if k in {t.key for t in pred} else 0 for k in universe]
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0,
    )
    jac = float(jaccard_score(y_true, y_pred, zero_division=0))
    tp = int(sum(yt and yp for yt, yp in zip(y_true, y_pred)))
    fp = int(sum((not yt) and yp for yt, yp in zip(y_true, y_pred)))
    fn = int(sum(yt and (not yp) for yt, yp in zip(y_true, y_pred)))
    return {
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "jaccard": jac, "tp": tp, "fp": fp, "fn": fn,
    }


def to_rows(triples: list[Triple]) -> list[dict[str, Any]]:
    return [
        {
            "subject": t.subject, "predicate": t.predicate, "object": t.object,
            "subject_type": t.subject_type, "object_type": t.object_type,
            "confidence": t.confidence, "source_doc_id": t.source_doc_id,
            "source_sentence": t.source_sentence,
            "char_start": t.char_start, "char_end": t.char_end,
            "cue": t.cue, "method": t.method,
        }
        for t in triples
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.perf_counter()
    bundle = load_bundle()
    (ART / "films_bundle.yaml").write_text(FILMS_BUNDLE_YAML, encoding="utf-8")

    triple_hash = freeze_for_extraction(
        {"identity": bundle["identity"], "relationships": sorted(bundle["relationships"])},
        {"mode": "offline-cpu", "kgspin": kgspin.__version__},
    )

    t_det = time.perf_counter()
    det1 = extract_deterministic(TOY_DOCS, bundle)
    det2 = extract_deterministic(TOY_DOCS, bundle)
    det_ms = (time.perf_counter() - t_det) * 1000.0 / 2.0

    keys1 = [t.key for t in det1]
    keys2 = [t.key for t in det2]
    jac_det = jaccard_sets(keys1, keys2)
    n_diff = len(set(keys1) ^ set(keys2))

    # Provenance: every triple attributed to a verbatim source sentence
    rels = as_kgspin_relationships(det1, bundle)
    n_stamped = 0
    for doc in TOY_DOCS:
        text = canonicalize_text(doc["extract"])
        subset = [r for r in rels if r.evidence.source_document == doc["title"]]
        n_stamped += stamp_source_spans(subset, text)
    n_with_sentence = sum(1 for t in det1 if t.source_sentence.strip())
    n_span_ok = 0
    for t in det1:
        doc = next(d for d in TOY_DOCS if d["title"] == t.source_doc_id)
        text = canonicalize_text(doc["extract"])
        if t.source_sentence and t.source_sentence in text:
            n_span_ok += 1

    rng_a = np.random.default_rng(2026)
    rng_b = np.random.default_rng(2027)
    t_st = time.perf_counter()
    stoch1 = extract_stochastic(TOY_DOCS, bundle, rng_a, temperature=0.70)
    stoch_ms = (time.perf_counter() - t_st) * 1000.0
    stoch2 = extract_stochastic(TOY_DOCS, bundle, rng_b, temperature=0.70)
    jac_stoch = jaccard_sets((t.key for t in stoch1), (t.key for t in stoch2))

    t_oi = time.perf_counter()
    openie_det = extract_openie(TOY_DOCS, bundle, rng=None)
    openie_a = extract_openie(TOY_DOCS, bundle, rng=np.random.default_rng(11))
    openie_b = extract_openie(TOY_DOCS, bundle, rng=np.random.default_rng(12))
    openie_ms = (time.perf_counter() - t_oi) * 1000.0 / 3.0
    jac_openie = jaccard_sets((t.key for t in openie_a), (t.key for t in openie_b))

    schema_preds = sorted({t.predicate for t in det1})
    openie_preds = sorted({t.predicate for t in openie_a} | {t.predicate for t in openie_det})

    gold = {
        ("Christopher Nolan", "DIRECTED", "Inception"),
        ("Christopher Nolan", "DIRECTED", "Interstellar"),
        ("Quentin Tarantino", "DIRECTED", "Pulp Fiction"),
        ("Hayao Miyazaki", "DIRECTED", "Spirited Away"),
        ("Inception", "PRODUCED_BY", "Emma Thomas"),
        ("Spirited Away", "PRODUCED_BY", "Toshio Suzuki"),
        ("Spirited Away", "PRODUCED_BY", "Studio Ghibli"),
        ("Christopher Nolan", "WON_AWARD", "Academy Award"),
        ("Christopher Nolan", "WON_AWARD", "Golden Globe Award"),
        ("Christopher Nolan", "WON_AWARD", "BAFTA"),
        ("Quentin Tarantino", "WON_AWARD", "Academy Award"),
        ("Quentin Tarantino", "WON_AWARD", "BAFTA"),
        ("Quentin Tarantino", "WON_AWARD", "Golden Globe Award"),
        ("Leonardo DiCaprio", "STARRED_IN", "Inception"),
        ("Uma Thurman", "STARRED_IN", "Pulp Fiction"),
        ("John Travolta", "STARRED_IN", "Pulp Fiction"),
    }
    scores_det = prf_keys(det1, gold)
    scores_stoch = prf_keys(stoch1, gold)
    # OpenIE keys use exploded predicates — map back for pair recovery only
    gold_pairs = {(s, o) for s, _, o in gold}
    openie_pairs = {(t.subject, t.object) for t in openie_det}
    pair_recovery_openie = (
        len(openie_pairs & gold_pairs) / len(gold_pairs) if gold_pairs else 0.0
    )
    pair_recovery_det = (
        len({t.pair for t in det1} & gold_pairs) / len(gold_pairs)
    )

    # DuckDB COUNT / JOIN — schema vs exploded predicates
    con = duckdb.connect(":memory:")
    schema_df = pd.DataFrame(to_rows(det1))[["subject", "predicate", "object"]]
    openie_df = pd.DataFrame(to_rows(openie_det))[["subject", "predicate", "object"]]
    con.register("schema_flat", schema_df)
    con.register("openie_flat", openie_df)
    schema_counts = con.execute(
        """
        SELECT subject AS director, COUNT(*) AS n_films
        FROM schema_flat
        WHERE predicate = 'DIRECTED'
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    openie_counts = con.execute(
        """
        SELECT subject AS director, COUNT(*) AS n_films
        FROM openie_flat
        WHERE predicate = 'DIRECTED'
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    # JOIN: directors who DIRECTED a film AND WON_AWARD
    schema_join = con.execute(
        """
        SELECT DISTINCT d.subject AS director
        FROM schema_flat d
        JOIN schema_flat a
          ON d.subject = a.subject
        WHERE d.predicate = 'DIRECTED' AND a.predicate = 'WON_AWARD'
        ORDER BY 1
        """
    ).fetchall()
    openie_join = con.execute(
        """
        SELECT DISTINCT d.subject AS director
        FROM openie_flat d
        JOIN openie_flat a
          ON d.subject = a.subject
        WHERE d.predicate = 'DIRECTED' AND a.predicate = 'WON_AWARD'
        ORDER BY 1
        """
    ).fetchall()
    gold_directed_counts = {
        "Christopher Nolan": 2,
        "Quentin Tarantino": 1,
        "Hayao Miyazaki": 1,
    }
    schema_count_map = {r[0]: int(r[1]) for r in schema_counts}
    openie_count_map = {r[0]: int(r[1]) for r in openie_counts}
    schema_count_ok = schema_count_map.get("Christopher Nolan") == 2
    openie_count_ok = openie_count_map.get("Christopher Nolan") == 2
    # OpenIE stores wrote_and_directed / directed / helmed — COUNT on DIRECTED is empty
    schema_join_names = [r[0] for r in schema_join]
    openie_join_names = [r[0] for r in openie_join]

    # Talk-scale agentic latency: demo was sped 40×; CPU path is milliseconds
    agentic_ms_est = det_ms * 40.0 * 25.0  # seconds-of-CPU → minutes-of-LLM scale

    # ---- assertions (the demo contract) ----
    assert jac_det == 1.0, jac_det
    assert n_diff == 0, n_diff
    assert n_with_sentence == len(det1) and len(det1) > 0
    assert n_span_ok == len(det1)
    assert jac_stoch < 1.0, jac_stoch
    assert len(openie_preds) > len(schema_preds), (openie_preds, schema_preds)
    assert schema_count_ok, schema_count_map
    assert not openie_count_ok, openie_count_map
    assert set(schema_preds) <= {"DIRECTED", "PRODUCED_BY", "WON_AWARD", "STARRED_IN"}

    elapsed_s = time.perf_counter() - t0
    summary = {
        "talk": {
            "speaker": "Alessandro Pireno",
            "title": "Deterministic Knowledge Graphs from Text",
            "event": "PyData Global 2026",
            "video": "https://www.youtube.com/watch?v=iXruVeOYGOU",
        },
        "kgspin": {
            "package": kgspin.__version__,
            "core": kgspin_core.__version__,
            "blueprint": bp.__version__,
            "bundle_schema_version": bp.SCHEMA_VERSION,
            "triple_hash": triple_hash.to_dict(),
            "backends": {
                "deterministic_path": "cue/anchor/threshold (offline CPU)",
                "gliner": "requires Hugging Face download (~3.4 GB); not fetched",
                "agentic_flash": "requires LLM API key; simulated temperature>0 here",
            },
            "note": "Transcript said Glimmer; the library is GLiNER.",
        },
        "bundle": {
            "path": str(ART / "films_bundle.yaml"),
            "entity_types": ["DIRECTOR", "FILM", "STUDIO", "AWARD", "ACTOR"],
            "relation_types": ["DIRECTED", "PRODUCED_BY", "WON_AWARD", "STARRED_IN"],
            "n_docs": len(TOY_DOCS),
        },
        "deterministic": {
            "run_a_n": len(det1),
            "run_b_n": len(det2),
            "jaccard": jac_det,
            "n_diff": n_diff,
            "n_with_source_sentence": n_with_sentence,
            "n_verbatim_span_ok": n_span_ok,
            "n_kgspin_spans_stamped": n_stamped,
            "predicates": schema_preds,
            "latency_cpu_ms": round(det_ms, 3),
            "prf_vs_gold": scores_det,
            "triples": to_rows(det1),
        },
        "stochastic": {
            "temperature": 0.70,
            "run_a_n": len(stoch1),
            "run_b_n": len(stoch2),
            "jaccard": jac_stoch,
            "n_diff": len(set(t.key for t in stoch1) ^ set(t.key for t in stoch2)),
            "predicates": sorted({t.predicate for t in stoch1}),
            "latency_cpu_ms": round(stoch_ms, 3),
            "prf_vs_gold": scores_stoch,
            "note": "Same schema, different graphs, TP/FP horse-trading.",
        },
        "openie": {
            "n": len(openie_det),
            "predicates": openie_preds,
            "n_unique_predicates": len(openie_preds),
            "jaccard_paraphrase_runs": jac_openie,
            "pair_recovery": pair_recovery_openie,
            "latency_cpu_ms": round(openie_ms, 3),
            "triples_sample": to_rows(openie_det)[:12],
        },
        "queries": {
            "count_directed_schema": schema_count_map,
            "count_directed_openie": openie_count_map,
            "count_query_sql": (
                "SELECT subject, COUNT(*) FROM kg WHERE predicate='DIRECTED' GROUP BY 1"
            ),
            "schema_count_matches_gold": schema_count_ok,
            "openie_count_matches_gold": openie_count_ok,
            "gold_directed_counts": gold_directed_counts,
            "join_directed_and_won_schema": schema_join_names,
            "join_directed_and_won_openie": openie_join_names,
            "schema_join_nonempty": bool(schema_join_names),
            "openie_join_empty_or_wrong": openie_join_names != schema_join_names,
        },
        "gold_pair_recovery_deterministic": pair_recovery_det,
        "latency": {
            "deterministic_cpu_ms": round(det_ms, 3),
            "stochastic_cpu_ms": round(stoch_ms, 3),
            "openie_cpu_ms": round(openie_ms, 3),
            "agentic_llm_scale_ms_estimate": round(agentic_ms_est, 1),
            "estimate_note": (
                "Talk demo was sped 40×; agentic extract ran on the order of "
                "minutes vs CPU seconds. Estimate = CPU_ms * 40 * 25."
            ),
        },
        "assertions": {
            "deterministic_jaccard_is_1": jac_det == 1.0,
            "deterministic_zero_diff": n_diff == 0,
            "every_triple_has_source_sentence": n_with_sentence == len(det1),
            "stochastic_jaccard_lt_1": jac_stoch < 1.0,
            "openie_predicate_explosion": len(openie_preds) > len(schema_preds),
            "schema_COUNT_ok_openie_COUNT_fails": schema_count_ok and (not openie_count_ok),
        },
        "runtime_s": round(elapsed_s, 4),
    }
    (ART / "level1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    print("kgspin", kgspin.__version__, "core", kgspin_core.__version__,
          "blueprint", bp.__version__, "schema", bp.SCHEMA_VERSION)
    print(f"deterministic Jaccard={jac_det:.2f}  n={len(det1)}  diff={n_diff}  "
          f"provenance {n_span_ok}/{len(det1)}")
    print(f"stochastic   Jaccard={jac_stoch:.3f}  n={len(stoch1)} vs {len(stoch2)}")
    print(f"openie predicates {len(openie_preds)} {openie_preds} vs schema {schema_preds}")
    print("COUNT DIRECTED schema", schema_count_map, "openie", openie_count_map)
    print("JOIN directed∩won schema", schema_join_names, "openie", openie_join_names)
    print(f"wrote {ART / 'level1_summary.json'} and {ART / 'films_bundle.yaml'}  {elapsed_s:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
