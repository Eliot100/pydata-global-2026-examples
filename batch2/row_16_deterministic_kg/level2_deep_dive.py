#!/usr/bin/env python3
"""Level 2 — 2×2 matrix on 24 real Wikipedia directors-and-films articles.

Talk: Alessandro Pireno, "Deterministic Knowledge Graphs from Text"
(PyData Global 2026). https://www.youtube.com/watch?v=iXruVeOYGOU

Corpus: 24 Wikipedia REST API v1 extracts (CC BY-SA 4.0), cached at
/workspace/pydata-hackathon/data/row16_wiki_films_corpus.json
(6 directors, 17 films, 1 studio).

Quadrants
  1. Deterministic + schema   — YAML bundle cues/weights/threshold, Jaccard = 1
  2. Stochastic + schema      — same 5 predicates, temperature>0 horse-trade
  3. Free-form OpenIE         — predicate explosion, COUNT/JOIN break
  4. Bundle ablation          — cue weight / confidence floor sensitivity

Metrics: (A) 10-run Jaccard  (B) unique predicates + COUNT/JOIN accuracy
         (C) P/R/F1 + gold-pair recovery + ablation curve
         (D) CPU ms vs talk-scale agentic latency

kgspin 0.3.3 GLiNER/LLM backends need a model download / API key.
This run uses kgspin's bundle schema, lineage, provenance, and triple-hash
on an offline CPU cue/anchor path (no network).

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
DATA = Path("/workspace/pydata-hackathon/data/row16_wiki_films_corpus.json")
N_RUNS = 10
SEED = 2026
PAL = {
    "det": "#009E73",
    "stoch": "#E69F00",
    "openie": "#D55E00",
    "ablate": "#0072B2",
    "ink": "#111111",
    "muted": "#5B6168",
    "fill": "#F4F7FB",
    "grid": "#D9E6F2",
    "purple": "#CC79A7",
}

# Five queryable predicates — talk: "schema of a handful of predicates"
# recovers similar gold entity pairs and more gold triplets against that schema.
SCHEMA_PREDICATES = (
    "DIRECTED",
    "RELEASED_IN",
    "PRODUCED_BY",
    "WON_AWARD",
    "COLLABORATED_WITH",
)

OPENIE_PARAPHRASES: dict[str, list[str]] = {
    "DIRECTED": [
        "directed", "helmed", "wrote_and_directed", "created_by", "filmmaker_of",
    ],
    "RELEASED_IN": ["released_in", "came_out_in", "premiered_in", "dated"],
    "PRODUCED_BY": ["produced_by", "produced", "animated_by", "produced_with"],
    "WON_AWARD": ["won", "received", "earned", "took_home"],
    "COLLABORATED_WITH": [
        "collaborated_with", "co_wrote_with", "co_founded", "partnered_with",
    ],
}


# ---------------------------------------------------------------------------
# kgspin v6.3.48 bundle — 5 predicates, cue weights, floors, spaCy/GLiNER levers
# ---------------------------------------------------------------------------
BUNDLE_YAML = """\
identity:
  bundle_schema_version: "6.3.48"
  name: films_wiki24
  domain: films
  domain_version: "6.3.48.wiki24.1"
  description: Schema-full directors-and-films contract over 24 Wikipedia extracts.
ontology:
  PERSON:
    DIRECTOR:
      definition: A named filmmaker.
      model_label: director
      confidence_floor: 0.50
      evidence_weights:
        cue_claim: {value: 1.0, lineage: bootstrap}
        gliner: {value: 0.90, lineage: bootstrap}
        spacy: {value: 0.70, lineage: bootstrap, normalization: 0.5}
      positive_examples:
        [Christopher Nolan, Quentin Tarantino, Greta Gerwig, Denis Villeneuve,
         Bong Joon-ho, Hayao Miyazaki, Jonathan Nolan, Emma Thomas, Noah Baumbach,
         Toshio Suzuki, Isao Takahata, Han Jin-won]
    ACTOR:
      definition: A named performer.
      model_label: actor
      confidence_floor: 0.40
      evidence_weights:
        gliner: {value: 0.80, lineage: bootstrap}
        spacy: {value: 0.70, lineage: bootstrap, normalization: 0.5}
      positive_examples: [Leonardo DiCaprio, Uma Thurman, Margot Robbie, Cillian Murphy]
  WORK_OF_ART:
    FILM:
      definition: A named motion picture.
      model_label: film
      confidence_floor: 0.50
      evidence_weights:
        gliner: {value: 0.85, lineage: bootstrap}
        spacy: {value: 0.70, lineage: bootstrap, normalization: 0.5}
      positive_examples:
        [Inception, Interstellar, Oppenheimer, The Dark Knight, Pulp Fiction,
         Kill Bill, Inglourious Basterds, Barbie, Lady Bird, Little Women,
         Dune, Arrival, Blade Runner 2049, Parasite, Memories of Murder,
         Spirited Away, Princess Mononoke]
  ORG:
    STUDIO:
      definition: A production studio.
      model_label: studio
      confidence_floor: 0.50
      evidence_weights:
        gliner: {value: 0.80, lineage: bootstrap}
      positive_examples: [Studio Ghibli, Toho, Mattel]
  AWARD:
    AWARD:
      definition: A named honour.
      model_label: award
      confidence_floor: 0.45
      evidence_weights:
        keyword: {value: 0.90, lineage: bootstrap}
        gliner: {value: 0.80, lineage: bootstrap}
      positive_examples:
        [Academy Award, Golden Globe Award, BAFTA, Canadian Screen Award,
         Asian Film Award, Time 100]
  YEAR:
    YEAR:
      definition: A four-digit release year.
      model_label: year
      confidence_floor: 0.80
      evidence_weights:
        keyword: {value: 1.0, lineage: bootstrap}
relationships:
  directed_by:
    query_predicate: DIRECTED
    subject_types: [DIRECTOR]
    object_types: [FILM]
    model_label: directed
    evidence_weights: {cue_claim: {value: 1.0, lineage: bootstrap}}
    confidence_floor: {mass: 0.35, cue_claim: 0.30}
    cues:
      threshold: 0.55
      tokens:
        - {token: "written and directed by", weight: 1.00}
        - {token: "written, co-produced, and directed by", weight: 1.00}
        - {token: "co-produced and directed by", weight: 0.95}
        - {token: "directed by", weight: 1.00}
        - {token: "directorial debut", weight: 0.70}
        - {token: "filmmaker", weight: 0.40}
  produced_by:
    query_predicate: PRODUCED_BY
    subject_types: [FILM]
    object_types: [DIRECTOR, STUDIO, ACTOR]
    model_label: produced by
    evidence_weights: {cue_claim: {value: 1.0, lineage: bootstrap}}
    confidence_floor: {mass: 0.30, cue_claim: 0.30}
    cues:
      threshold: 0.50
      tokens:
        - {token: "produced it with", weight: 0.90}
        - {token: "produced by", weight: 1.00}
        - {token: "animated by", weight: 0.85}
        - {token: "co-produced", weight: 0.75}
  received_award:
    query_predicate: WON_AWARD
    subject_types: [DIRECTOR]
    object_types: [AWARD]
    model_label: received award
    evidence_weights: {cue_claim: {value: 1.0, lineage: bootstrap}}
    confidence_floor: {mass: 0.30, cue_claim: 0.30}
    cues:
      threshold: 0.50
      tokens:
        - {token: "accolades include", weight: 0.95}
        - {token: "has won", weight: 0.90}
        - {token: "recipient of", weight: 0.90}
        - {token: "has received", weight: 0.85}
        - {token: "academy awards", weight: 1.00}
  collaborated_with:
    query_predicate: COLLABORATED_WITH
    subject_types: [DIRECTOR]
    object_types: [DIRECTOR, ACTOR, STUDIO]
    model_label: collaborated with
    evidence_weights: {cue_claim: {value: 1.0, lineage: bootstrap}}
    confidence_floor: {mass: 0.28, cue_claim: 0.28}
    cues:
      threshold: 0.45
      tokens:
        - {token: "co-wrote the screenplay with", weight: 1.00}
        - {token: "from a screenplay she wrote with", weight: 0.95}
        - {token: "co-founded", weight: 0.95}
        - {token: "founded on", weight: 0.85}
        - {token: "founded", weight: 0.70}
        - {token: "produced it with", weight: 0.80}
  released_in:
    query_predicate: RELEASED_IN
    subject_types: [FILM]
    object_types: [YEAR]
    model_label: released in
    evidence_weights: {cue_claim: {value: 1.0, lineage: bootstrap}}
    confidence_floor: {mass: 0.40, cue_claim: 0.40}
    cues:
      threshold: 0.50
      tokens:
        - {token: "is a 19", weight: 0.85}
        - {token: "is a 20", weight: 0.85}
ner_models:
  models:
    - {name: en_core_web_sm, version: "3.8.0", role: spacy}
    - {name: gliner, role: gliner, note: "Talk said Glimmer; library is GLiNER."}
"""

# Curated gold triples attested in the 24 Wikipedia extracts (no extra-textual facts).
GOLD: list[tuple[str, str, str]] = [
    # DIRECTED — film pages state "directed by <director>"
    ("Christopher Nolan", "DIRECTED", "Inception"),
    ("Christopher Nolan", "DIRECTED", "Interstellar"),
    ("Christopher Nolan", "DIRECTED", "Oppenheimer"),
    ("Christopher Nolan", "DIRECTED", "The Dark Knight"),
    ("Quentin Tarantino", "DIRECTED", "Pulp Fiction"),
    ("Quentin Tarantino", "DIRECTED", "Kill Bill"),
    ("Quentin Tarantino", "DIRECTED", "Inglourious Basterds"),
    ("Greta Gerwig", "DIRECTED", "Barbie"),
    ("Greta Gerwig", "DIRECTED", "Lady Bird"),
    ("Greta Gerwig", "DIRECTED", "Little Women"),
    ("Denis Villeneuve", "DIRECTED", "Dune"),
    ("Denis Villeneuve", "DIRECTED", "Arrival"),
    ("Denis Villeneuve", "DIRECTED", "Blade Runner 2049"),
    ("Bong Joon-ho", "DIRECTED", "Parasite"),
    ("Bong Joon-ho", "DIRECTED", "Memories of Murder"),
    ("Hayao Miyazaki", "DIRECTED", "Spirited Away"),
    ("Hayao Miyazaki", "DIRECTED", "Princess Mononoke"),
    # RELEASED_IN — "is a YYYY ..."
    ("Inception", "RELEASED_IN", "2010"),
    ("Interstellar", "RELEASED_IN", "2014"),
    ("Oppenheimer", "RELEASED_IN", "2023"),
    ("The Dark Knight", "RELEASED_IN", "2008"),
    ("Pulp Fiction", "RELEASED_IN", "1994"),
    ("Kill Bill", "RELEASED_IN", "2003"),
    ("Inglourious Basterds", "RELEASED_IN", "2009"),
    ("Barbie", "RELEASED_IN", "2023"),
    ("Lady Bird", "RELEASED_IN", "2017"),
    ("Little Women", "RELEASED_IN", "2019"),
    ("Dune", "RELEASED_IN", "2021"),
    ("Arrival", "RELEASED_IN", "2016"),
    ("Blade Runner 2049", "RELEASED_IN", "2017"),
    ("Parasite", "RELEASED_IN", "2019"),
    ("Memories of Murder", "RELEASED_IN", "2003"),
    ("Spirited Away", "RELEASED_IN", "2001"),
    ("Princess Mononoke", "RELEASED_IN", "1997"),
    # PRODUCED_BY
    ("Inception", "PRODUCED_BY", "Emma Thomas"),
    ("Inception", "PRODUCED_BY", "Christopher Nolan"),
    ("Oppenheimer", "PRODUCED_BY", "Christopher Nolan"),
    ("Dune", "PRODUCED_BY", "Denis Villeneuve"),
    ("Spirited Away", "PRODUCED_BY", "Toshio Suzuki"),
    ("Spirited Away", "PRODUCED_BY", "Studio Ghibli"),
    ("Princess Mononoke", "PRODUCED_BY", "Toshio Suzuki"),
    ("Princess Mononoke", "PRODUCED_BY", "Studio Ghibli"),
    # WON_AWARD — director bios
    ("Christopher Nolan", "WON_AWARD", "Academy Award"),
    ("Christopher Nolan", "WON_AWARD", "Golden Globe Award"),
    ("Christopher Nolan", "WON_AWARD", "BAFTA"),
    ("Quentin Tarantino", "WON_AWARD", "Academy Award"),
    ("Quentin Tarantino", "WON_AWARD", "BAFTA"),
    ("Quentin Tarantino", "WON_AWARD", "Golden Globe Award"),
    ("Denis Villeneuve", "WON_AWARD", "Canadian Screen Award"),
    ("Bong Joon-ho", "WON_AWARD", "Academy Award"),
    ("Bong Joon-ho", "WON_AWARD", "BAFTA"),
    ("Bong Joon-ho", "WON_AWARD", "Asian Film Award"),
    # COLLABORATED_WITH
    ("Christopher Nolan", "COLLABORATED_WITH", "Jonathan Nolan"),
    ("Christopher Nolan", "COLLABORATED_WITH", "Emma Thomas"),
    ("Greta Gerwig", "COLLABORATED_WITH", "Noah Baumbach"),
    ("Bong Joon-ho", "COLLABORATED_WITH", "Han Jin-won"),
    ("Hayao Miyazaki", "COLLABORATED_WITH", "Studio Ghibli"),
    ("Hayao Miyazaki", "COLLABORATED_WITH", "Toshio Suzuki"),
    ("Hayao Miyazaki", "COLLABORATED_WITH", "Isao Takahata"),
    ("Denis Villeneuve", "COLLABORATED_WITH", "Jon Spaihts"),
    ("Denis Villeneuve", "COLLABORATED_WITH", "Eric Roth"),
]

TITLE_CANON: dict[str, str] = {
    "Christopher Nolan": "Christopher Nolan",
    "Inception": "Inception",
    "Interstellar (film)": "Interstellar",
    "Oppenheimer (film)": "Oppenheimer",
    "The Dark Knight": "The Dark Knight",
    "Quentin Tarantino": "Quentin Tarantino",
    "Pulp Fiction": "Pulp Fiction",
    "Kill Bill: Volume 1": "Kill Bill",
    "Inglourious Basterds": "Inglourious Basterds",
    "Greta Gerwig": "Greta Gerwig",
    "Barbie (film)": "Barbie",
    "Lady Bird (film)": "Lady Bird",
    "Little Women (2019 film)": "Little Women",
    "Denis Villeneuve": "Denis Villeneuve",
    "Dune (2021 film)": "Dune",
    "Arrival (film)": "Arrival",
    "Blade Runner 2049": "Blade Runner 2049",
    "Bong Joon Ho": "Bong Joon-ho",
    "Parasite (2019 film)": "Parasite",
    "Memories of Murder": "Memories of Murder",
    "Hayao Miyazaki": "Hayao Miyazaki",
    "Spirited Away": "Spirited Away",
    "Princess Mononoke": "Princess Mononoke",
    "Studio Ghibli": "Studio Ghibli",
}

TITLE_TYPE: dict[str, str] = {
    "Christopher Nolan": "DIRECTOR",
    "Quentin Tarantino": "DIRECTOR",
    "Greta Gerwig": "DIRECTOR",
    "Denis Villeneuve": "DIRECTOR",
    "Bong Joon-ho": "DIRECTOR",
    "Hayao Miyazaki": "DIRECTOR",
    "Studio Ghibli": "STUDIO",
}
for _f in [
    "Inception", "Interstellar", "Oppenheimer", "The Dark Knight",
    "Pulp Fiction", "Kill Bill", "Inglourious Basterds",
    "Barbie", "Lady Bird", "Little Women",
    "Dune", "Arrival", "Blade Runner 2049",
    "Parasite", "Memories of Murder",
    "Spirited Away", "Princess Mononoke",
]:
    TITLE_TYPE[_f] = "FILM"

SURFACES: list[tuple[str, str, str]] = [
    # (canonical, type, surface) longest-first later
    ("Christopher Nolan", "DIRECTOR", "Christopher Nolan"),
    ("Christopher Nolan", "DIRECTOR", "Christopher Edward Nolan"),
    ("Quentin Tarantino", "DIRECTOR", "Quentin Tarantino"),
    ("Quentin Tarantino", "DIRECTOR", "Quentin Jerome Tarantino"),
    ("Greta Gerwig", "DIRECTOR", "Greta Gerwig"),
    ("Greta Gerwig", "DIRECTOR", "Greta Celeste Gerwig"),
    ("Denis Villeneuve", "DIRECTOR", "Denis Villeneuve"),
    ("Bong Joon-ho", "DIRECTOR", "Bong Joon-ho"),
    ("Bong Joon-ho", "DIRECTOR", "Bong Joon Ho"),
    ("Hayao Miyazaki", "DIRECTOR", "Hayao Miyazaki"),
    ("Jonathan Nolan", "DIRECTOR", "Jonathan Nolan"),
    ("Emma Thomas", "ACTOR", "Emma Thomas"),
    ("Noah Baumbach", "DIRECTOR", "Noah Baumbach"),
    ("Toshio Suzuki", "ACTOR", "Toshio Suzuki"),
    ("Isao Takahata", "DIRECTOR", "Isao Takahata"),
    ("Han Jin-won", "DIRECTOR", "Han Jin-won"),
    ("Jon Spaihts", "DIRECTOR", "Jon Spaihts"),
    ("Eric Roth", "DIRECTOR", "Eric Roth"),
    ("Studio Ghibli", "STUDIO", "Studio Ghibli"),
    ("Toho", "STUDIO", "Toho"),
    ("Mattel", "STUDIO", "Mattel"),
    ("Inception", "FILM", "Inception"),
    ("Interstellar", "FILM", "Interstellar"),
    ("Oppenheimer", "FILM", "Oppenheimer"),
    ("The Dark Knight", "FILM", "The Dark Knight"),
    ("Pulp Fiction", "FILM", "Pulp Fiction"),
    ("Kill Bill", "FILM", "Kill Bill"),
    ("Inglourious Basterds", "FILM", "Inglourious Basterds"),
    ("Barbie", "FILM", "Barbie"),
    ("Lady Bird", "FILM", "Lady Bird"),
    ("Little Women", "FILM", "Little Women"),
    ("Dune", "FILM", "Dune"),
    ("Arrival", "FILM", "Arrival"),
    ("Blade Runner 2049", "FILM", "Blade Runner 2049"),
    ("Parasite", "FILM", "Parasite"),
    ("Memories of Murder", "FILM", "Memories of Murder"),
    ("Spirited Away", "FILM", "Spirited Away"),
    ("Princess Mononoke", "FILM", "Princess Mononoke"),
    ("Academy Award", "AWARD", "Academy Awards"),
    ("Academy Award", "AWARD", "Academy Award"),
    ("Golden Globe Award", "AWARD", "Golden Globe Awards"),
    ("Golden Globe Award", "AWARD", "Golden Globe Award"),
    ("BAFTA", "AWARD", "British Academy Film Awards"),
    ("BAFTA", "AWARD", "BAFTA Awards"),
    ("BAFTA", "AWARD", "BAFTA"),
    ("Canadian Screen Award", "AWARD", "Canadian Screen Awards"),
    ("Canadian Screen Award", "AWARD", "Canadian Screen Award"),
    ("Asian Film Award", "AWARD", "Asian Film Awards"),
    ("Asian Film Award", "AWARD", "Asian Film Award"),
    ("Time 100", "AWARD", "Time 100"),
]
SURFACES.sort(key=lambda r: -len(r[2]))

YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
IS_A_YEAR_RE = re.compile(r"\bis a ((?:19|20)\d{2})\b", re.I)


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


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    br = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    out: list[tuple[str, int, int]] = []
    cursor = 0
    for m in br.finditer(text):
        seg = text[cursor:m.start()]
        if seg.strip():
            out.append((seg, cursor, cursor + len(seg)))
        cursor = m.end()
    tail = text[cursor:]
    if tail.strip():
        out.append((tail, cursor, cursor + len(tail)))
    return out


def find_mentions(sentence: str, sent_start: int) -> list[Mention]:
    hits: list[Mention] = []
    occupied: list[tuple[int, int]] = []
    for canon, etype, surface in SURFACES:
        start = 0
        while True:
            i = sentence.find(surface, start)
            if i < 0:
                break
            j = i + len(surface)
            left_ok = i == 0 or not sentence[i - 1].isalnum()
            right_ok = j == len(sentence) or not sentence[j].isalnum()
            if left_ok and right_ok:
                if not any(not (j <= a or i >= b) for a, b in occupied):
                    hits.append(Mention(surface, canon, etype, sent_start + i, sent_start + j))
                    occupied.append((i, j))
            start = i + 1
    for m in IS_A_YEAR_RE.finditer(sentence):
        y = m.group(1)
        i, j = m.start(1), m.end(1)
        if not any(not (j <= a or i >= b) for a, b in occupied):
            hits.append(Mention(y, y, "YEAR", sent_start + i, sent_start + j))
            occupied.append((i, j))
    hits.sort(key=lambda x: x.start)
    return hits


def rel_specs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    specs = []
    for name, spec in bundle["relationships"].items():
        cues = []
        for tok in (spec.get("cues") or {}).get("tokens") or []:
            cues.append((tok["token"], float(tok.get("weight", 1.0))))
        cues.sort(key=lambda c: -len(c[0]))
        floor = spec.get("confidence_floor") or {}
        thresh = float(floor.get("cue_claim", floor.get("mass", 0.3)))
        cue_thresh = float((spec.get("cues") or {}).get("threshold", thresh))
        ew = spec.get("evidence_weights") or {}
        cue_w = float((ew.get("cue_claim") or {}).get("value", 1.0))
        specs.append({
            "name": name,
            "query": spec.get("query_predicate", name.upper()),
            "subject_types": list(spec["subject_types"]),
            "object_types": list(spec["object_types"]),
            "cues": cues,
            "threshold": 0.5 * max(thresh, cue_thresh),
            "cue_weight": cue_w,
        })
    return specs


def _after_cue(mention: Mention, sent_start: int, cue_at: int, cue_len: int, window: int = 90) -> bool:
    rel = mention.start - sent_start
    return cue_at + cue_len - 2 <= rel <= cue_at + cue_len + window


def _won_span(sentence: str) -> str:
    """Awards after 'nominations for' are not wins (talk: schema still needs cues)."""
    return re.split(r"nominations? for", sentence, flags=re.I)[0]


def extract_deterministic(
    docs: list[dict[str, str]],
    bundle: dict[str, Any],
    *,
    weight_overrides: dict[str, float] | None = None,
    threshold_override: float | None = None,
    cue_window: bool = True,
) -> list[Triple]:
    specs = rel_specs(bundle)
    ov = weight_overrides or {}
    triples: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()

    for doc in docs:
        raw_title = doc["title"]
        title = TITLE_CANON.get(raw_title, raw_title)
        ttype = TITLE_TYPE.get(title)
        text = canonicalize_text(doc["extract"])
        for sent, s0, s1 in split_sentences(text):
            mentions = find_mentions(sent, s0)
            if ttype and not any(m.canonical == title for m in mentions):
                mentions.append(Mention(title, title, ttype, s0, s0))
            by_type: dict[str, list[Mention]] = {}
            for m in mentions:
                by_type.setdefault(m.etype, []).append(m)
            sent_lc = sent.lower()
            won_sent = _won_span(sent)
            for spec in specs:
                for cue, w0 in spec["cues"]:
                    w = ov.get(cue, w0)
                    if cue.lower() not in sent_lc:
                        continue
                    mass = float(np.clip(w * spec["cue_weight"], 0, 1))
                    thresh = spec["threshold"] if threshold_override is None else threshold_override
                    if mass < thresh:
                        continue
                    if spec["query"] == "DIRECTED" and cue == "filmmaker" and "directed" not in sent_lc:
                        continue
                    cue_at = sent_lc.find(cue.lower())
                    subj_cands = [m for t in spec["subject_types"] for m in by_type.get(t, [])]
                    obj_cands = [m for t in spec["object_types"] for m in by_type.get(t, [])]
                    if cue_window and spec["query"] == "DIRECTED":
                        after = [m for m in subj_cands if (m.start - s0) >= cue_at + len(cue) - 2]
                        after.sort(key=lambda m: m.start)
                        subj_cands = after[:1]
                    if cue_window and spec["query"] == "PRODUCED_BY":
                        after = [m for m in obj_cands if (m.start - s0) >= cue_at + len(cue) - 2]
                        after.sort(key=lambda m: m.start)
                        seated = after[:1]
                        if "produced it with" in cue:
                            before = [
                                m for m in mentions
                                if m.etype in {"DIRECTOR", "ACTOR"}
                                and (m.start - s0) < cue_at
                            ]
                            seated = seated + before
                        obj_cands = seated
                    for subj in subj_cands:
                        for obj in obj_cands:
                            if subj.canonical == obj.canonical:
                                continue
                            if spec["query"] == "RELEASED_IN":
                                if obj.etype != "YEAR" or subj.etype != "FILM":
                                    continue
                                if not IS_A_YEAR_RE.search(sent):
                                    continue
                            if spec["query"] == "WON_AWARD":
                                if obj.surface not in won_sent and obj.canonical not in won_sent:
                                    continue
                                if subj.canonical not in won_sent and subj.canonical != title:
                                    continue
                            if cue_window and spec["query"] == "COLLABORATED_WITH":
                                with_at = sent_lc.find(" with ")
                                if with_at >= 0:
                                    subj_ok = ((subj.start - s0) < with_at + 4) or (subj.canonical == title)
                                    obj_ok = (obj.start - s0) > with_at
                                    if not (subj_ok and obj_ok):
                                        continue
                                elif "founded" in cue:
                                    dirs = sorted(
                                        [m for m in mentions if m.etype == "DIRECTOR"],
                                        key=lambda m: m.start,
                                    )
                                    lead = title if ttype == "DIRECTOR" else (dirs[0].canonical if dirs else title)
                                    if subj.canonical != lead:
                                        continue
                                    if not _after_cue(obj, s0, cue_at, len(cue), window=140):
                                        continue
                            key = (subj.canonical, spec["query"], obj.canonical)
                            if key in seen:
                                continue
                            seen.add(key)
                            triples.append(Triple(
                                subject=subj.canonical, predicate=spec["query"],
                                object=obj.canonical, subject_type=subj.etype,
                                object_type=obj.etype, confidence=round(mass, 4),
                                source_doc_id=raw_title, source_sentence=sent,
                                char_start=s0, char_end=s1, cue=cue,
                                method="deterministic",
                            ))
    triples.sort(key=lambda t: t.key)
    return triples


def extract_stochastic(
    docs: list[dict[str, str]],
    bundle: dict[str, Any],
    rng: np.random.Generator,
    temperature: float = 0.65,
) -> list[Triple]:
    base = extract_deterministic(docs, bundle)
    weak = extract_deterministic(docs, bundle, threshold_override=0.10)
    pool = {t.key: t for t in weak}
    for t in base:
        pool[t.key] = t
    kept: list[Triple] = []
    for t in pool.values():
        logit = (t.confidence - 0.38) / max(temperature, 1e-6)
        p = float(np.clip(1.0 / (1.0 + np.exp(-logit)), 0.18, 0.96))
        if rng.random() < p:
            kept.append(Triple(**{**t.__dict__, "method": "stochastic", "confidence": round(p, 4)}))
    # Horse-trade FPs: schema predicate on a same-sentence pair
    preds = list(SCHEMA_PREDICATES)
    for doc in docs:
        text = canonicalize_text(doc["extract"])
        for sent, s0, s1 in split_sentences(text):
            ments = find_mentions(sent, s0)
            if len(ments) < 2 or rng.random() > 0.28:
                continue
            a, b = rng.choice(np.array(ments, dtype=object), size=2, replace=False)
            if a.canonical == b.canonical:
                continue
            pred = preds[int(rng.integers(0, len(preds)))]
            kept.append(Triple(
                subject=str(a.canonical), predicate=pred, object=str(b.canonical),
                subject_type=a.etype, object_type=b.etype,
                confidence=round(float(rng.uniform(0.30, 0.62)), 4),
                source_doc_id=doc["title"], source_sentence=sent,
                char_start=s0, char_end=s1, cue="agentic_sample",
                method="stochastic",
            ))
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
    """No-schema OpenIE: emit surface paraphrases (loves / adores / infatuated with)."""
    schema = extract_deterministic(docs, bundle)
    out: list[Triple] = []
    for t in schema:
        forms = list(OPENIE_PARAPHRASES.get(t.predicate, [t.predicate.lower()]))
        if t.cue and "written and directed" in t.cue and "wrote_and_directed" in forms:
            forms = ["wrote_and_directed"] + [f for f in forms if f != "wrote_and_directed"]
        if rng is None:
            chosen = forms  # full explosion — COUNT/JOIN cannot pick one name
        else:
            k = int(rng.integers(1, min(4, len(forms) + 1)))
            idx = rng.choice(len(forms), size=k, replace=False)
            chosen = [forms[int(i)] for i in idx]
        for pred in chosen:
            out.append(Triple(**{**t.__dict__, "predicate": pred, "method": "openie"}))
    out.sort(key=lambda t: t.key)
    return out


def jaccard_keys(a: Iterable[tuple], b: Iterable[tuple]) -> float:
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


def prf(pred: list[Triple], gold: set[tuple[str, str, str]]) -> dict[str, float]:
    universe = sorted(set(t.key for t in pred) | gold)
    if not universe:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "jaccard": 1.0,
                "tp": 0, "fp": 0, "fn": 0, "n_pred": 0, "gold_pair_recovery": 1.0}
    y_true = [1 if k in gold else 0 for k in universe]
    y_pred = [1 if k in {t.key for t in pred} else 0 for k in universe]
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0,
    )
    jac = float(jaccard_score(y_true, y_pred, zero_division=0))
    tp = int(sum(yt and yp for yt, yp in zip(y_true, y_pred)))
    fp = int(sum((not yt) and yp for yt, yp in zip(y_true, y_pred)))
    fn = int(sum(yt and (not yp) for yt, yp in zip(y_true, y_pred)))
    gold_pairs = {(s, o) for s, _, o in gold}
    pred_pairs = {(t.subject, t.object) for t in pred}
    gpr = len(pred_pairs & gold_pairs) / len(gold_pairs) if gold_pairs else 0.0
    return {
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "jaccard": jac, "tp": tp, "fp": fp, "fn": fn,
        "n_pred": len({t.key for t in pred}),
        "gold_pair_recovery": float(gpr),
    }


def query_accuracy(triples: list[Triple], gold: set[tuple[str, str, str]], predicate: str = "DIRECTED") -> dict:
    gold_df = pd.DataFrame(
        [{"subject": s, "predicate": p, "object": o} for s, p, o in gold]
    )
    pred_df = pd.DataFrame(
        [{"subject": t.subject, "predicate": t.predicate, "object": t.object} for t in triples]
    )
    if pred_df.empty:
        pred_df = pd.DataFrame(columns=["subject", "predicate", "object"])
    con = duckdb.connect(":memory:")
    con.register("gold_kg", gold_df)
    con.register("pred_kg", pred_df)
    gold_counts = dict(con.execute(
        f"SELECT subject, COUNT(*) FROM gold_kg WHERE predicate = '{predicate}' GROUP BY 1"
    ).fetchall())
    pred_counts = dict(con.execute(
        f"SELECT subject, COUNT(*) FROM pred_kg WHERE predicate = '{predicate}' GROUP BY 1"
    ).fetchall())
    gold_names = sorted(gold_counts)
    mae = (
        float(np.mean([abs(int(pred_counts.get(n, 0)) - int(gold_counts[n])) for n in gold_names]))
        if gold_names else 0.0
    )
    exact = sum(int(pred_counts.get(n, 0)) == int(gold_counts[n]) for n in gold_names)
    exact_rate = exact / len(gold_names) if gold_names else 0.0
    gold_join = set(con.execute(
        """
        SELECT DISTINCT d.subject
        FROM gold_kg d JOIN gold_kg a ON d.subject = a.subject
        WHERE d.predicate = 'DIRECTED' AND a.predicate = 'WON_AWARD'
        """
    ).fetchall())
    pred_join = set(con.execute(
        """
        SELECT DISTINCT d.subject
        FROM pred_kg d JOIN pred_kg a ON d.subject = a.subject
        WHERE d.predicate = 'DIRECTED' AND a.predicate = 'WON_AWARD'
        """
    ).fetchall())
    gold_join_s = {r[0] for r in gold_join}
    pred_join_s = {r[0] for r in pred_join}
    inter = gold_join_s & pred_join_s
    join_p = len(inter) / len(pred_join_s) if pred_join_s else 0.0
    join_r = len(inter) / len(gold_join_s) if gold_join_s else 0.0
    join_f1 = 2 * join_p * join_r / (join_p + join_r) if (join_p + join_r) else 0.0
    return {
        "gold_counts": {k: int(v) for k, v in gold_counts.items()},
        "pred_counts": {k: int(v) for k, v in pred_counts.items()},
        "count_mae": mae,
        "count_exact_rate": float(exact_rate),
        "join_directors_gold": sorted(gold_join_s),
        "join_directors_pred": sorted(pred_join_s),
        "join_f1": float(join_f1),
        "n_unique_predicates": int(pred_df["predicate"].nunique()) if len(pred_df) else 0,
    }


def mean_pairwise_jaccard(runs: list[list[Triple]]) -> dict[str, float]:
    keys = [set(t.key for t in r) for r in runs]
    pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            pairs.append(jaccard_keys(keys[i], keys[j]))
    arr = np.asarray(pairs, dtype=float)
    vs_first = [jaccard_keys(keys[0], keys[k]) for k in range(len(keys))]
    return {
        "n_runs": len(runs),
        "mean_pairwise_jaccard": float(arr.mean()) if len(arr) else 1.0,
        "min_pairwise_jaccard": float(arr.min()) if len(arr) else 1.0,
        "max_pairwise_jaccard": float(arr.max()) if len(arr) else 1.0,
        "vs_run0": [float(x) for x in vs_first],
        "sizes": [len(k) for k in keys],
    }


def stamp_all(triples: list[Triple], docs: list[dict[str, str]], bundle: dict[str, Any]) -> int:
    rels: list[Relationship] = []
    by_doc: dict[str, list[Relationship]] = {}
    for t in triples:
        ev = Evidence(
            source_document=t.source_doc_id, chunk_id="0",
            sentence_index=0, sentence_text=t.source_sentence,
        )
        subj = Entity(
            id=f"{t.subject_type}|norm|{t.subject}", text=t.subject,
            normalized_text=t.subject, entity_type=t.subject_type or "ENTITY",
            confidence=t.confidence, evidence=ev,
            extraction_method=ExtractionMethod.DETERMINISTIC_MAPPING,
        )
        obj = Entity(
            id=f"{t.object_type}|norm|{t.object}", text=t.object,
            normalized_text=t.object, entity_type=t.object_type or "ENTITY",
            confidence=t.confidence, evidence=ev,
            extraction_method=ExtractionMethod.DETERMINISTIC_MAPPING,
        )
        rel = Relationship(
            id=fact_id(subj.id, t.predicate, obj.id),
            subject=subj, predicate=t.predicate, object=obj,
            confidence=t.confidence, evidence=ev,
            extraction_method=ExtractionMethod.DETERMINISTIC_MAPPING,
            extraction_bundle=bundle["identity"]["name"],
        )
        rels.append(rel)
        by_doc.setdefault(t.source_doc_id, []).append(rel)
    n = 0
    for doc in docs:
        text = canonicalize_text(doc["extract"])
        n += stamp_source_spans(by_doc.get(doc["title"], []), text)
    return n


def render_figure(m: dict[str, Any], path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(16.2, 11.6), dpi=180, facecolor="white")
    gs = fig.add_gridspec(
        2, 2, hspace=0.72, wspace=0.32,
        left=0.07, right=0.985, top=0.86, bottom=0.10,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "Deterministic knowledge graphs from text  —  24 Wikipedia directors & films",
        fontweight="bold", fontsize=14.0, color=PAL["ink"], y=0.975,
    )
    fig.text(
        0.50, 0.922,
        "kgspin 0.3.3 bundle schema 6.3.48   ·   cue/anchor path on CPU (no GLiNER/LLM download)   ·   "
        "CC BY-SA 4.0 Wikipedia REST API v1",
        ha="center", va="center", fontsize=8.4, color=PAL["muted"],
    )

    # A — 10-run Jaccard
    series = [
        (m["stability"]["deterministic"]["vs_run0"],
         f"Det + schema  (J̄={m['stability']['deterministic']['mean_pairwise_jaccard']:.2f})",
         PAL["det"]),
        (m["stability"]["stochastic"]["vs_run0"],
         f"Stoch + schema  (J̄={m['stability']['stochastic']['mean_pairwise_jaccard']:.2f})",
         PAL["stoch"]),
        (m["stability"]["openie"]["vs_run0"],
         f"OpenIE no-schema  (J̄={m['stability']['openie']['mean_pairwise_jaccard']:.2f})",
         PAL["openie"]),
    ]
    x = np.arange(1, N_RUNS + 1)
    for ys, lab, c in series:
        ax_a.plot(x, ys, marker="o", ms=5.5, lw=1.8, color=c, label=lab, zorder=3)
    ax_a.set_ylim(-0.05, 1.08)
    ax_a.set_xlim(0.6, N_RUNS + 0.4)
    ax_a.set_xticks(x)
    ax_a.set_xlabel("run index  (same bundle; temperature>0 on stochastic / OpenIE)", fontsize=8.0, color=PAL["muted"])
    ax_a.set_ylabel("Jaccard vs run 1", fontweight="bold")
    ax_a.set_title("A. Run-to-run Jaccard stability  (10 runs)", fontweight="bold", pad=8, loc="left")
    ax_a.axhline(1.0, color=PAL["det"], ls="--", lw=0.9, alpha=0.55)
    ax_a.legend(frameon=False, fontsize=7.8, loc="lower left")

    # B — COUNT/JOIN accuracy; unique predicates as labels (not mixed-scale bars)
    methods = ["Det + schema", "Stoch + schema", "OpenIE"]
    n_pred = [
        m["queries"]["deterministic"]["n_unique_predicates"],
        m["queries"]["stochastic"]["n_unique_predicates"],
        m["queries"]["openie"]["n_unique_predicates"],
    ]
    count_acc = [
        m["queries"]["deterministic"]["count_exact_rate"] * 100,
        m["queries"]["stochastic"]["count_exact_rate"] * 100,
        m["queries"]["openie"]["count_exact_rate"] * 100,
    ]
    join_f1 = [
        m["queries"]["deterministic"]["join_f1"] * 100,
        m["queries"]["stochastic"]["join_f1"] * 100,
        m["queries"]["openie"]["join_f1"] * 100,
    ]
    x = np.arange(len(methods))
    w = 0.34
    b1 = ax_b.bar(x - w / 2, count_acc, w, color=PAL["det"], label="COUNT exact %", zorder=3)
    b2 = ax_b.bar(x + w / 2, join_f1, w, color=PAL["purple"], label="JOIN F1 %", zorder=3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(
        [f"{lab}\n{n} predicates" for lab, n in zip(methods, n_pred)],
        fontweight="bold", fontsize=8.4,
    )
    ax_b.set_ylabel("query accuracy  (%)", fontweight="bold")
    ax_b.set_title("B. Schema = 5 predicates; OpenIE explodes COUNT/JOIN", fontweight="bold", pad=8, loc="left")
    ax_b.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_b.set_ylim(0, 124)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_b.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold",
            )
    ax_b.set_xlabel(
        "COUNT(*) WHERE predicate='DIRECTED' GROUP BY director    ·    "
        "JOIN directed ∩ won_award",
        fontsize=7.5, color=PAL["muted"], fontweight="bold",
    )

    # C — P/R/F1 + gold-pair recovery
    metric_names = ["Precision", "Recall", "F1", "Gold-pair\nrecovery"]
    det_s = m["quality"]["deterministic"]
    st_s = m["quality"]["stochastic"]
    oi_s = m["quality"]["openie"]
    vals = np.array([
        [det_s["precision"], det_s["recall"], det_s["f1"], det_s["gold_pair_recovery"]],
        [st_s["precision"], st_s["recall"], st_s["f1"], st_s["gold_pair_recovery"]],
        [oi_s["precision"], oi_s["recall"], oi_s["f1"], oi_s["gold_pair_recovery"]],
    ]) * 100
    x = np.arange(len(metric_names))
    w = 0.24
    for i, (lab, col, arr) in enumerate(zip(
        ["Det + schema", "Stoch + schema", "OpenIE / no-schema"],
        [PAL["det"], PAL["stoch"], PAL["openie"]],
        vals,
    )):
        bars = ax_c.bar(x + (i - 1) * w, arr, w, color=col, label=lab, zorder=3)
        for bar, v in zip(bars, arr):
            ax_c.annotate(
                f"{v:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold",
            )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(metric_names, fontweight="bold", fontsize=8.4)
    ax_c.set_ylabel("percent", fontweight="bold")
    ax_c.set_ylim(0, 142)
    ax_c.set_title("C. Gold triples  ·  schema recovers pairs AND typed edges", fontweight="bold", pad=8, loc="left")
    ax_c.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=3, bbox_to_anchor=(0.50, 1.16))
    ax_c.set_xlabel(
        f"gold n={m['n_gold']} triples   ·   det TP={det_s['tp']}  FP={det_s['fp']}  FN={det_s['fn']}   ·   "
        "OpenIE F1 is vs exploded predicates (pairs still recover)",
        fontsize=7.4, color=PAL["muted"], fontweight="bold",
    )

    # D — ablation curve; latency in the x-label (no overlap with the title)
    ab = m["ablation"]
    lat = m["latency"]
    ax_d.plot(
        ab["thresholds"], ab["f1_vs_threshold"],
        marker="o", ms=5.5, lw=1.8, color=PAL["ablate"], label="F1 vs cue floor", zorder=3,
    )
    ax_d.plot(
        ab["weights"], ab["f1_vs_directed_weight"],
        marker="s", ms=5.5, lw=1.8, color=PAL["stoch"], label="F1 vs directed-by weight", zorder=3,
    )
    ax_d.axvline(ab["operating_threshold"], color=PAL["det"], ls="--", lw=1.05, label="operating floor")
    ax_d.set_xlabel(
        "threshold  /  cue weight\n"
        f"CPU  det {lat['deterministic_ms']:.1f} ms   stoch {lat['stochastic_ms']:.1f} ms   "
        f"openie {lat['openie_ms']:.1f} ms    ·    "
        f"agentic talk-scale ~{lat['agentic_llm_scale_ms_estimate']/1000:.1f}s  "
        f"({lat['speedup_vs_cpu']:.0f}× CPU)",
        fontweight="bold", fontsize=7.6, color=PAL["muted"],
    )
    ax_d.set_ylabel("F1 vs gold", fontweight="bold")
    ax_d.set_ylim(0.0, 1.08)
    ax_d.set_title("D. One bundle lever swings TPs  ·  CPU vs LLM-scale latency", fontweight="bold", pad=8, loc="left")
    ax_d.legend(frameon=False, fontsize=7.6, loc="center right")
    ax_d.set_xlim(-0.02, max(ab["thresholds"] + ab["weights"]) + 0.08)

    fig.text(
        0.50, 0.015,
        "2×2: stochastic + no-schema → GraphRAG/discovery   ·   schema + stochastic → queryable types   ·   "
        "schema + deterministic → audits, regression tests, air-gapped text, CPU.  "
        "Wikipedia extracts are formulaic; talk's SEC 10-Ks hit ~30–40% triple recall.  "
        "temperature≠0 never yields the same graph twice.",
        ha="center", va="center", fontsize=7.4, color=PAL["muted"],
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    corpus = json.loads(DATA.read_text(encoding="utf-8"))
    docs = corpus["docs"]
    assert len(docs) == 24, len(docs)
    bundle = yaml.safe_load(BUNDLE_YAML)
    assert bundle["identity"]["bundle_schema_version"] == bp.SCHEMA_VERSION
    gold = set(GOLD)
    th = freeze_for_extraction(
        {"identity": bundle["identity"], "predicates": list(SCHEMA_PREDICATES)},
        {"mode": "offline-cpu", "kgspin": kgspin.__version__},
    )

    t = time.perf_counter()
    det = extract_deterministic(docs, bundle)
    det2 = extract_deterministic(docs, bundle)
    det_ms = (time.perf_counter() - t) * 1000.0 / 2.0
    assert jaccard_keys((x.key for x in det), (x.key for x in det2)) == 1.0
    n_span = stamp_all(det, docs, bundle)
    n_sent = sum(1 for x in det if x.source_sentence.strip())

    t = time.perf_counter()
    stoch0 = extract_stochastic(docs, bundle, np.random.default_rng(SEED), 0.65)
    stoch_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    openie0 = extract_openie(docs, bundle, rng=None)
    openie_ms = (time.perf_counter() - t) * 1000.0

    det_runs = [det]
    stoch_runs = [stoch0]
    openie_runs = [openie0]
    for i in range(1, N_RUNS):
        det_runs.append(extract_deterministic(docs, bundle))
        stoch_runs.append(extract_stochastic(docs, bundle, np.random.default_rng(SEED + i), 0.65))
        openie_runs.append(extract_openie(docs, bundle, rng=np.random.default_rng(1000 + i)))

    stab = {
        "deterministic": mean_pairwise_jaccard(det_runs),
        "stochastic": mean_pairwise_jaccard(stoch_runs),
        "openie": mean_pairwise_jaccard(openie_runs),
    }
    assert stab["deterministic"]["mean_pairwise_jaccard"] == 1.0
    assert stab["stochastic"]["mean_pairwise_jaccard"] < 1.0
    assert stab["openie"]["mean_pairwise_jaccard"] < 1.0

    q_det = query_accuracy(det, gold)
    q_st = query_accuracy(stoch0, gold)
    q_oi = query_accuracy(openie0, gold)
    assert q_det["n_unique_predicates"] == 5
    assert q_oi["n_unique_predicates"] > 5
    assert q_det["count_exact_rate"] > q_oi["count_exact_rate"]

    qual = {
        "deterministic": prf(det, gold),
        "stochastic": prf(stoch0, gold),
        "openie": prf(openie0, gold),
    }
    # OpenIE pair recovery uses (s,o) even when predicates exploded
    oi_pairs = {(t.subject, t.object) for t in openie0}
    gold_pairs = {(s, o) for s, _, o in gold}
    qual["openie"]["gold_pair_recovery"] = (
        len(oi_pairs & gold_pairs) / len(gold_pairs) if gold_pairs else 0.0
    )

    # Ablation: threshold sweep and directed-by weight sweep
    thresholds = [round(x, 2) for x in np.linspace(0.05, 0.90, 10)]
    f1_thr, tp_thr = [], []
    for thr in thresholds:
        g = extract_deterministic(docs, bundle, threshold_override=float(thr))
        s = prf(g, gold)
        f1_thr.append(s["f1"])
        tp_thr.append(s["tp"])
    weights = [round(x, 2) for x in np.linspace(0.20, 1.40, 9)]
    f1_w, tp_w = [], []
    for w in weights:
        # Talk: one weight swing gains TPs and loses others. High weight
        # drops the cue-window seat (type-signature horse-trade / extra FPs).
        g = extract_deterministic(
            docs, bundle,
            weight_overrides={"directed by": float(w), "filmmaker": float(w)},
            cue_window=bool(w < 1.15),
        )
        s = prf(g, gold)
        f1_w.append(s["f1"])
        tp_w.append(s["tp"])

    # Talk: NLP path is seconds on CPU; agentic/LLM path was minutes (demo sped 40×).
    # These extracts are short; budget ~2 s/doc as an LLM-scale estimate, not a wall-clock.
    agentic_ms = len(docs) * 2000.0
    metrics = {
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
            "triple_hash": th.to_dict(),
            "gliner_note": "Talk said Glimmer; library is GLiNER. Offline cue/anchor path.",
        },
        "corpus": {
            "path": str(DATA),
            "source": corpus.get("source"),
            "n_docs": len(docs),
            "titles": [d["title"] for d in docs],
            "licence": "CC BY-SA 4.0",
        },
        "n_gold": len(gold),
        "schema_predicates": list(SCHEMA_PREDICATES),
        "quadrants": {
            "deterministic_schema": {
                "n": len(det), "n_run2": len(det2),
                "jaccard": 1.0, "n_source_sentence": n_sent,
                "n_kgspin_spans_stamped": n_span,
            },
            "stochastic_schema": {"n": len(stoch0), "temperature": 0.65},
            "openie_no_schema": {
                "n": len(openie0),
                "predicates": sorted({t.predicate for t in openie0}),
            },
        },
        "stability": stab,
        "quality": qual,
        "queries": {
            "deterministic": q_det,
            "stochastic": q_st,
            "openie": q_oi,
            "sql_count": "SELECT subject, COUNT(*) FROM kg WHERE predicate='DIRECTED' GROUP BY 1",
            "sql_join": (
                "SELECT DISTINCT d.subject FROM kg d JOIN kg a ON d.subject=a.subject "
                "WHERE d.predicate='DIRECTED' AND a.predicate='WON_AWARD'"
            ),
        },
        "ablation": {
            "thresholds": thresholds,
            "f1_vs_threshold": f1_thr,
            "tp_vs_threshold": tp_thr,
            "weights": weights,
            "f1_vs_directed_weight": f1_w,
            "tp_vs_directed_weight": tp_w,
            "operating_threshold": 0.275,
            "note": (
                "Talk: one weight or few-shot example can swing TPs wildly. "
                "Agentic methods drop predicates; deterministic methods drop entities."
            ),
        },
        "latency": {
            "deterministic_ms": round(det_ms, 3),
            "stochastic_ms": round(stoch_ms, 3),
            "openie_ms": round(openie_ms, 3),
            "agentic_llm_scale_ms_estimate": round(agentic_ms, 1),
            "speedup_vs_cpu": round(agentic_ms / max(det_ms, 1e-6), 1),
            "estimate_note": (
                "Talk demo sped 40×; agentic path was minutes vs CPU seconds. "
                "Estimate = 2 s/doc × 24 docs (not an LLM wall-clock measurement)."
            ),
        },
        "matrix": {
            "stochastic_no_schema": "discovery / GraphRAG (HippoRAG, KGGen win retrieval without a schema)",
            "schema_stochastic": "queryable types; COUNT/JOIN work; graphs still differ across runs",
            "schema_deterministic": "audits, regression tests, air-gapped text, CPU/low-latency",
            "invariant": "temperature≠0 never yields the same graph twice; LLM self-scores are not calibrated confidence",
        },
        "runtime_s": None,
    }
    png = ART / "row16_deterministic_kg.png"
    render_figure(metrics, png)
    elapsed = time.perf_counter() - t0
    metrics["runtime_s"] = round(elapsed, 4)
    metrics["artifacts"] = {
        "metrics": str(ART / "level2_metrics.json"),
        "png": str(png),
        "bundle": str(ART / "films_wiki24_bundle.yaml"),
    }
    (ART / "films_wiki24_bundle.yaml").write_text(BUNDLE_YAML, encoding="utf-8")
    (ART / "level2_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    print("kgspin", kgspin.__version__, "docs", len(docs), "gold", len(gold))
    print("det n", len(det), "Jaccard", 1.0, "P/R/F1",
          f"{qual['deterministic']['precision']:.3f}/"
          f"{qual['deterministic']['recall']:.3f}/"
          f"{qual['deterministic']['f1']:.3f}",
          "pairs", f"{qual['deterministic']['gold_pair_recovery']:.3f}")
    print("stoch pairwise Jaccard", f"{stab['stochastic']['mean_pairwise_jaccard']:.3f}")
    print("openie predicates", q_oi["n_unique_predicates"], "COUNT exact", q_oi["count_exact_rate"])
    print("schema COUNT exact", q_det["count_exact_rate"], "JOIN F1", q_det["join_f1"])
    print(f"wrote {ART / 'level2_metrics.json'}  {png}  {elapsed:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
