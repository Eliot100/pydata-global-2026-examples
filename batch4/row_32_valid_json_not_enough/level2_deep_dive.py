#!/usr/bin/env python3
"""Level 2 — Synthea FHIR R4 + RxNorm: schema-valid is not action-valid.

Talk: Jennifer Jiang-Kells, "When Valid JSON Isn't Enough" (PyData Global 2026).

Real data (cached, no network):
  /workspace/pydata-hackathon/data/row32_fhir/*.json
  - 118 Synthea patient bundles (synthetic but realistic, open license)
    https://synthetichealth.github.io/synthea-sample-data/
  - hospitalInformation + practitionerInformation metadata bundles
  - RxNav RxNorm responses for metoprolol, ibuprofen, lisinopril, atorvastatin

Validator: healthchain 0.18.1 validate_resource / FHIRToolkit.
What it checks: structure + required primitive code bindings.
What it does not: CodeableConcept bindings, reference integrity, clinical meaning.

Controlled labelled mutations per layer, then detection by
  (a) schema/shape  (b) value-set/workflow  (c) referential integrity
  (d) gold meaning / right-patient  — a generic validator cannot do (d).

Silent-drop: remap a fraction of Encounter.status "finished" to the site-local
synonym "current"; a filter on the allowed value drops them, validation flags
them. RxNorm: name-only lookup is ambiguous; the 25 mg ER tablet is rxcui 866427.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import copy
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from healthchain.fhir.validation import validate_resource
from healthchain.terminology import LocalCodeLookup
from healthchain.tools import FHIRToolkit

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row32_fhir")
LEVEL1 = ART / "level1_summary.json"

RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
SNOMED = "http://snomed.info/sct"
LBP_CODE = "278860009"
LBP_DISPLAY = "Chronic low back pain (finding)"
IBU_CODE = "310965"
IBU_DISPLAY = "Ibuprofen 200 MG Oral Tablet"
METO_25_ER = "866427"
METO_25_ER_NAME = "24 HR metoprolol succinate 25 MG Extended Release Oral Tablet"

VALIDATE_TYPES = (
    "Patient",
    "Encounter",
    "Condition",
    "MedicationRequest",
    "Medication",
    "MedicationAdministration",
    "ImagingStudy",
)
MUTATION_TYPES = ("Encounter", "MedicationRequest", "Condition")
N_OBS_SAMPLE = 800
N_MUT_ENC = 250
N_MUT_MR = 250
N_MUT_COND = 150
SEED = 32
OCC_N = 400  # occupancy sim on real Encounter shells

PASS_C = "#1B7F6A"
FAIL_C = "#C44536"
TEAL = "#2A6F7F"
GOLD = "#D4A017"
NAVY = "#1B3A4B"
SLATE = "#5C6B73"


def _patient_files() -> list[Path]:
    skip = {"hospitalInformation", "practitionerInformation"}
    out = []
    for p in sorted(DATA.glob("*.json")):
        if p.name.startswith("rxnorm_"):
            continue
        if any(p.name.startswith(s) for s in skip):
            continue
        out.append(p)
    return out


def _ref_token(ref: str | None) -> str | None:
    if not ref:
        return None
    r = str(ref).replace("urn:uuid:", "")
    if "/" in r:
        r = r.rsplit("/", 1)[-1]
    return r


def _subject_ref(resource: dict) -> str | None:
    for key in ("subject", "for", "patient"):
        val = resource.get(key)
        if isinstance(val, dict) and val.get("reference"):
            return val["reference"]
    return None


def _set_subject_ref(resource: dict, new_ref: str) -> None:
    for key in ("subject", "for", "patient"):
        val = resource.get(key)
        if isinstance(val, dict) and val.get("reference"):
            val["reference"] = new_ref
            return
    resource["subject"] = {"reference": new_ref}


def _primary_code(resource: dict) -> tuple[str, str]:
    rtype = resource.get("resourceType")
    if rtype == "Condition":
        coding = (resource.get("code") or {}).get("coding") or []
        if coding:
            return str(coding[0].get("code") or ""), str(coding[0].get("display") or "")
    if rtype == "MedicationRequest":
        med = resource.get("medicationCodeableConcept") or {}
        coding = med.get("coding") or []
        if coding:
            return str(coding[0].get("code") or ""), str(coding[0].get("display") or "")
    if rtype == "Encounter":
        types = resource.get("type") or []
        if types and isinstance(types, list):
            coding = (types[0].get("coding") or [])
            if coding:
                return str(coding[0].get("code") or ""), str(coding[0].get("display") or "")
    return "", ""


def _subject_exists(resource: dict, patient_ids: set[str]) -> bool:
    tok = _ref_token(_subject_ref(resource))
    if not tok:
        return False
    return tok in patient_ids


def _classify_report(report) -> dict:
    issues = [
        {
            "severity": i.severity,
            "code": i.code,
            "diagnostics": i.diagnostics,
            "expression": i.expression,
        }
        for i in report.issues
    ]
    fatalish = [i for i in issues if i["severity"] in ("error", "fatal")]
    shape = any(i["code"] in {"structure", "required", "value"} for i in fatalish)
    valueset = any(i["code"] == "code-invalid" for i in fatalish)
    return {
        "valid": bool(report.valid),
        "n_issues": len(issues),
        "shape_flag": shape,
        "valueset_flag": valueset,
        "issues": issues[:4],
    }


def _token_match(name: str, query: str) -> bool:
    n = name.lower()
    return all(tok in n for tok in query.lower().split())


def load_rxnorm() -> dict:
    drugs = {}
    catalog = []
    for drug in ("metoprolol", "ibuprofen", "lisinopril", "atorvastatin"):
        raw = json.loads((DATA / f"rxnorm_{drug}.json").read_text())
        products = []
        tty_counts: Counter = Counter()
        for g in raw["drugGroup"]["conceptGroup"]:
            tty = g.get("tty") or ""
            props = g.get("conceptProperties") or []
            tty_counts[tty] += len(props)
            if tty not in {"SBD", "SCD"}:
                continue
            for p in props:
                rec = {
                    "rxcui": p["rxcui"],
                    "name": p["name"],
                    "tty": tty,
                    "synonym": p.get("synonym") or "",
                }
                products.append(rec)
                catalog.append(
                    {"code": p["rxcui"], "display": p["name"], "system": RXNORM}
                )
        drugs[drug] = {
            "n_sbd_scd": len(products),
            "tty_counts": dict(tty_counts),
            "products": products,
        }
    queries = {
        "metoprolol": {
            "name_only": "metoprolol",
            "product": "metoprolol succinate 25 MG Extended Release Oral Tablet",
        },
        "ibuprofen": {
            "name_only": "ibuprofen",
            "product": "ibuprofen 200 MG Oral Tablet",
        },
        "lisinopril": {
            "name_only": "lisinopril",
            "product": "lisinopril 10 MG Oral Tablet",
        },
        "atorvastatin": {
            "name_only": "atorvastatin",
            "product": "atorvastatin 40 MG Oral Tablet",
        },
    }
    lookup_rows = {}
    for drug, qs in queries.items():
        products = drugs[drug]["products"]
        name_hits = [p for p in products if _token_match(p["name"], qs["name_only"])]
        prod_hits = [p for p in products if _token_match(p["name"], qs["product"])]
        lookup_rows[drug] = {
            "name_only_query": qs["name_only"],
            "product_query": qs["product"],
            "n_name_only": len(name_hits),
            "n_product": len(prod_hits),
            "product_rxcuis": [p["rxcui"] for p in prod_hits],
            "product_names": [p["name"] for p in prod_hits],
            "n_sbd_scd": drugs[drug]["n_sbd_scd"],
        }
    lookup = LocalCodeLookup(catalog=catalog)
    kit = FHIRToolkit(lookup=lookup)
    tool_hits = kit.run_tool("lookup_code", {"query": "metoprolol 25"})
    tool_name = kit.run_tool("lookup_code", {"query": "metoprolol"})
    exact_25 = [
        h
        for h in (tool_hits if isinstance(tool_hits, list) else [])
        if h.get("code") == METO_25_ER
    ]
    return {
        "drugs": {k: {kk: vv for kk, vv in v.items() if kk != "products"} for k, v in drugs.items()},
        "lookup": lookup_rows,
        "catalog_n": len(catalog),
        "toolkit_lookup_metoprolol_n": len(tool_name) if isinstance(tool_name, list) else 0,
        "toolkit_lookup_metoprolol_25_n": len(tool_hits) if isinstance(tool_hits, list) else 0,
        "toolkit_metoprolol_25_has_866427": bool(exact_25),
        "metoprolol_25er_rxcui": METO_25_ER,
        "metoprolol_25er_name": METO_25_ER_NAME,
        "talk_code_is_product_level": True,
    }


def load_synthea() -> dict:
    files = _patient_files()
    by_type: dict[str, list[dict]] = defaultdict(list)
    type_counts: Counter = Counter()
    enc_status: Counter = Counter()
    mr_status: Counter = Counter()
    lbp = 0
    patient_ids: set[str] = set()
    obs_sample: list[dict] = []
    rng = np.random.default_rng(SEED)

    for fp in files:
        bundle = json.loads(fp.read_text())
        for entry in bundle.get("entry") or []:
            res = entry.get("resource") or {}
            rtype = res.get("resourceType")
            if not rtype:
                continue
            type_counts[rtype] += 1
            if rtype == "Patient":
                pid = res.get("id")
                if pid:
                    patient_ids.add(str(pid))
                by_type[rtype].append(res)
            elif rtype == "Encounter":
                enc_status[res.get("status")] += 1
                by_type[rtype].append(res)
            elif rtype == "MedicationRequest":
                mr_status[res.get("status")] += 1
                by_type[rtype].append(res)
            elif rtype == "Condition":
                code, disp = _primary_code(res)
                text = (res.get("code") or {}).get("text") or ""
                if code == LBP_CODE or "low back pain" in (disp + " " + text).lower():
                    lbp += 1
                by_type[rtype].append(res)
            elif rtype in VALIDATE_TYPES:
                by_type[rtype].append(res)
            elif rtype == "Observation" and len(obs_sample) < N_OBS_SAMPLE * 3:
                # reservoir-style: keep a pool then subsample
                obs_sample.append(res)

    if len(obs_sample) > N_OBS_SAMPLE:
        idx = rng.choice(len(obs_sample), size=N_OBS_SAMPLE, replace=False)
        obs_sample = [obs_sample[int(i)] for i in idx]

    return {
        "n_patient_bundles": len(files),
        "n_json_files": len(list(DATA.glob("*.json"))),
        "type_counts": dict(type_counts),
        "enc_status": dict(enc_status),
        "mr_status": dict(mr_status),
        "n_chronic_lbp": lbp,
        "patient_ids": patient_ids,
        "by_type": dict(by_type),
        "obs_sample": obs_sample,
    }


def validate_corpus(by_type: dict, obs_sample: list[dict]) -> dict:
    per_type = {}
    fail_examples = []
    t0 = time.perf_counter()
    n_checked = 0
    n_valid = 0
    for rtype in VALIDATE_TYPES:
        resources = by_type.get(rtype, [])
        ok = 0
        bad = 0
        shape_f = 0
        valueset_f = 0
        for res in resources:
            report = validate_resource(res)
            n_checked += 1
            cls = _classify_report(report)
            if cls["valid"]:
                ok += 1
                n_valid += 1
            else:
                bad += 1
                if cls["shape_flag"]:
                    shape_f += 1
                if cls["valueset_flag"]:
                    valueset_f += 1
                if len(fail_examples) < 8:
                    fail_examples.append(
                        {"resourceType": rtype, "id": res.get("id"), "issues": cls["issues"]}
                    )
        n = len(resources)
        per_type[rtype] = {
            "n": n,
            "n_valid": ok,
            "n_invalid": bad,
            "valid_pct": round(100.0 * ok / n, 3) if n else None,
            "n_shape_flag": shape_f,
            "n_valueset_flag": valueset_f,
        }
    obs_ok = 0
    for res in obs_sample:
        report = validate_resource(res)
        n_checked += 1
        if report.valid:
            obs_ok += 1
            n_valid += 1
    per_type["Observation_sample"] = {
        "n": len(obs_sample),
        "n_valid": obs_ok,
        "n_invalid": len(obs_sample) - obs_ok,
        "valid_pct": round(100.0 * obs_ok / len(obs_sample), 3) if obs_sample else None,
        "sampled": True,
        "sample_cap": N_OBS_SAMPLE,
    }
    elapsed = time.perf_counter() - t0
    return {
        "per_type": per_type,
        "n_checked": n_checked,
        "n_valid": n_valid,
        "valid_pct": round(100.0 * n_valid / n_checked, 3) if n_checked else None,
        "validate_s": round(elapsed, 3),
        "fail_examples": fail_examples,
    }


def _mutate(resource: dict, kind: str, patient_ids: list[str], rng: np.random.Generator) -> dict:
    m = copy.deepcopy(resource)
    rtype = m["resourceType"]
    orig_subj = _subject_ref(m)
    orig_tok = _ref_token(orig_subj)
    if kind == "shape":
        if int(rng.integers(0, 2)) == 0:
            m["notAField"] = "agent-invented-extension"
            m["_shape_mode"] = "extra_field"
        else:
            m["status"] = 1 if rtype != "Condition" else m.get("status", 1)
            if rtype == "Condition":
                m["clinicalStatus"] = 1
            m["_shape_mode"] = "wrong_type"
    elif kind == "workflow":
        if rtype == "Encounter":
            m["status"] = "current"
        elif rtype == "MedicationRequest":
            m["status"] = "discontinued"
        elif rtype == "Condition":
            # CodeableConcept: healthchain does not bind this. Intentional.
            m["clinicalStatus"] = {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": "discontinued",
                        "display": "Discontinued",
                    }
                ]
            }
    elif kind == "dangling":
        _set_subject_ref(m, "Patient/does-not-exist-0000")
    elif kind == "swapped":
        others = [p for p in patient_ids if p != orig_tok]
        pick = str(others[int(rng.integers(0, len(others)))])
        _set_subject_ref(m, f"Patient/{pick}")
    elif kind == "meaning":
        if rtype == "Condition":
            m["code"] = {
                "coding": [{"system": SNOMED, "code": LBP_CODE, "display": LBP_DISPLAY}],
                "text": LBP_DISPLAY,
            }
        elif rtype == "MedicationRequest":
            for key in list(m.keys()):
                if key.startswith("medication") and key != "medicationCodeableConcept":
                    del m[key]
            m["medicationCodeableConcept"] = {
                "coding": [{"system": RXNORM, "code": IBU_CODE, "display": IBU_DISPLAY}],
                "text": IBU_DISPLAY,
            }
        elif rtype == "Encounter":
            m["type"] = [
                {
                    "coding": [
                        {"system": SNOMED, "code": LBP_CODE, "display": LBP_DISPLAY}
                    ],
                    "text": LBP_DISPLAY,
                }
            ]
    return m


def run_mutations(by_type: dict, patient_ids: set[str]) -> dict:
    rng = np.random.default_rng(SEED)
    pid_list = sorted(patient_ids)
    samples = {}
    for rtype, n in (
        ("Encounter", N_MUT_ENC),
        ("MedicationRequest", N_MUT_MR),
        ("Condition", N_MUT_COND),
    ):
        pool = by_type[rtype]
        n_take = min(n, len(pool))
        idx = rng.choice(len(pool), size=n_take, replace=False)
        chosen = []
        for i in idx:
            res = pool[int(i)]
            code, disp = _primary_code(res)
            chosen.append(
                {
                    "resource": res,
                    "gold_subject": _subject_ref(res),
                    "gold_code": code,
                    "gold_display": disp,
                }
            )
        samples[rtype] = chosen

    kinds = ["shape", "workflow", "dangling", "swapped", "meaning"]
    checkers = ["schema", "valueset", "referential", "gold"]
    counts = {
        k: {c: {"n": 0, "flag": 0} for c in checkers} for k in kinds
    }
    # also split workflow Condition (CodeableConcept) vs primitive status
    workflow_by_type = {t: {"n": 0, "valueset_flag": 0, "schema_valid": 0} for t in MUTATION_TYPES}

    gold_flag_detail = {k: 0 for k in kinds}

    for rtype, chosen in samples.items():
        for item in chosen:
            gold_code = item["gold_code"]
            gold_subj_tok = _ref_token(item["gold_subject"])
            for kind in kinds:
                if kind == "meaning" and rtype == "Condition" and (
                    not gold_code or gold_code == LBP_CODE
                ):
                    continue
                if kind == "meaning" and rtype == "MedicationRequest" and (
                    not gold_code or gold_code == IBU_CODE
                ):
                    continue
                if kind == "meaning" and rtype == "Encounter" and not gold_code:
                    continue
                mut = _mutate(item["resource"], kind, pid_list, rng)
                report = validate_resource(mut)
                cls = _classify_report(report)
                ref_ok = _subject_exists(mut, patient_ids)
                mut_code, _ = _primary_code(mut)
                mut_subj = _ref_token(_subject_ref(mut))
                gold_code_mismatch = bool(gold_code) and mut_code != gold_code
                gold_subj_mismatch = bool(gold_subj_tok) and mut_subj != gold_subj_tok
                gold_flag = gold_code_mismatch or gold_subj_mismatch

                flags = {
                    "schema": cls["shape_flag"],
                    "valueset": cls["valueset_flag"],
                    "referential": (not ref_ok),
                    "gold": gold_flag,
                }

                for c in checkers:
                    counts[kind][c]["n"] += 1
                    if flags[c]:
                        counts[kind][c]["flag"] += 1
                if gold_flag:
                    gold_flag_detail[kind] += 1
                if kind == "workflow":
                    workflow_by_type[rtype]["n"] += 1
                    workflow_by_type[rtype]["valueset_flag"] += int(cls["valueset_flag"])
                    workflow_by_type[rtype]["schema_valid"] += int(cls["valid"])

    detection = {}
    for kind in kinds:
        detection[kind] = {}
        for c in checkers:
            n = counts[kind][c]["n"]
            f = counts[kind][c]["flag"]
            detection[kind][c] = {
                "n": n,
                "n_flagged": f,
                "pct": round(100.0 * f / n, 2) if n else None,
            }

    return {
        "n_sampled": {t: len(v) for t, v in samples.items()},
        "detection": detection,
        "workflow_by_type": {
            t: {
                **v,
                "valueset_pct": round(100.0 * v["valueset_flag"] / v["n"], 2) if v["n"] else None,
                "schema_valid_pct": round(100.0 * v["schema_valid"] / v["n"], 2) if v["n"] else None,
            }
            for t, v in workflow_by_type.items()
        },
        "notes": {
            "schema": "healthchain structural issues (types, required, extra fields)",
            "valueset": "healthchain required primitive code bindings (status etc.)",
            "referential": "subject/for/patient reference resolves to a Patient id in the 118-patient set",
            "gold": "mutated code or subject differs from the original Synthea values — no generic validator has this label",
            "condition_clinicalStatus_is_codeableconcept": True,
        },
    }


def silent_drop(encounters: list[dict], med_requests: list[dict]) -> dict:
    """Remap a fraction of records to site-B synonyms; filter vs validate."""
    n_enc = len(encounters)
    n_mr = len(med_requests)
    percents = [0, 10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
    enc_curve = []
    for p in percents:
        n_remap = int(round(n_enc * p / 100.0))
        n_kept = n_enc - n_remap  # filter status == "finished"
        # validation flags the remapped rows (status "current" is illegal)
        enc_curve.append(
            {
                "site_b_pct": p,
                "n_remapped": n_remap,
                "filter_finished_kept": n_kept,
                "filter_finished_dropped": n_remap,
                "filter_kept_pct": round(100.0 * n_kept / n_enc, 2),
                "validation_flagged": n_remap,
                "validation_flagged_pct": round(100.0 * n_remap / n_enc, 2),
            }
        )

    # Confirm one remapped Encounter actually fails healthchain.
    probe = copy.deepcopy(encounters[0])
    probe["status"] = "current"
    probe_report = validate_resource(probe)
    probe_cls = _classify_report(probe_report)
    assert not probe_report.valid
    assert probe_cls["valueset_flag"]

    # MedicationRequest: completed -> discontinued, active -> current
    n_completed = sum(1 for r in med_requests if r.get("status") == "completed")
    n_active = sum(1 for r in med_requests if r.get("status") == "active")
    # A filter that only keeps "completed" already drops legal "active" rows.
    completed_only_drop = n_active
    completed_only_drop_pct = round(100.0 * n_active / n_mr, 2)

    mr_curve = []
    for p in percents:
        n_remap = int(round(n_mr * p / 100.0))
        n_kept = n_mr - n_remap
        mr_curve.append(
            {
                "site_b_pct": p,
                "n_remapped": n_remap,
                "filter_original_status_kept": n_kept,
                "validation_flagged": n_remap,
            }
        )
    mr_probe = copy.deepcopy(next(r for r in med_requests if r.get("status") == "completed"))
    mr_probe["status"] = "discontinued"
    mr_probe_report = validate_resource(mr_probe)
    assert not mr_probe_report.valid

    # Occupancy operating point on real Encounter shells (talk story 2).
    rng = np.random.default_rng(SEED + 1)
    idx = rng.choice(n_enc, size=OCC_N, replace=False)
    n_a = OCC_N // 2
    n_b = OCC_N - n_a
    occ_valid = 0
    occ_flagged = 0
    kept_in_progress = 0
    kept_active = 0
    for j, i in enumerate(idx):
        e = copy.deepcopy(encounters[int(i)])
        if j < n_a:
            e["status"] = "in-progress"
        else:
            e["status"] = "current"
        report = validate_resource(e)
        if report.valid:
            occ_valid += 1
        else:
            occ_flagged += 1
        if e["status"] == "in-progress":
            kept_in_progress += 1
        if e["status"] == "active":
            kept_active += 1

    p50 = next(x for x in enc_curve if x["site_b_pct"] == 50)
    p25 = next(x for x in enc_curve if x["site_b_pct"] == 25)

    return {
        "n_encounters": n_enc,
        "n_medication_requests": n_mr,
        "original_enc_status": {"finished": n_enc},
        "original_mr_status": {"completed": n_completed, "active": n_active},
        "completed_only_filter_drops_legal_active": completed_only_drop,
        "completed_only_filter_drop_pct": completed_only_drop_pct,
        "encounter_curve": enc_curve,
        "mr_curve": mr_curve,
        "p25": p25,
        "p50": p50,
        "probe_encounter_current": {
            "valid": bool(probe_report.valid),
            "valueset_flag": probe_cls["valueset_flag"],
            "diagnostics": probe_cls["issues"][0]["diagnostics"] if probe_cls["issues"] else None,
            "expression": probe_cls["issues"][0]["expression"] if probe_cls["issues"] else None,
        },
        "occupancy_sim": {
            "n": OCC_N,
            "n_site_a_in_progress": n_a,
            "n_site_b_current": n_b,
            "filter_in_progress_kept": kept_in_progress,
            "filter_in_progress_dropped": OCC_N - kept_in_progress,
            "filter_in_progress_drop_pct": round(100.0 * (OCC_N - kept_in_progress) / OCC_N, 2),
            "filter_active_kept": kept_active,
            "filter_active_dropped": OCC_N - kept_active,
            "validation_flagged": occ_flagged,
            "schema_valid": occ_valid,
            "note": (
                "Talk said site A uses Encounter.status 'active'; FHIR R4 Encounter.status "
                "does not include 'active' (live-stay value is 'in-progress'). Filtering on "
                "the talk's word 'active' keeps 0 of these occupancy rows."
            ),
        },
    }


def make_chart(level1: dict, metrics: dict) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(16.4, 11.6))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.12,
        right=0.97,
        top=0.91,
        bottom=0.16,
        wspace=0.38,
        hspace=0.55,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "When valid JSON isn't enough: four layers of FHIR action checks",
        color=NAVY,
        fontweight="bold",
        x=0.54,
        y=0.97,
    )

    # ----- A. Toy 4-layer pass/fail -----
    ax = ax_a
    rows_a = [
        "MRI Task\n(symptom code)",
        "ICU site B\n(status=current)",
        "Agent draft 1\n(discontinued)",
    ]
    cols_a = ["Shape", "Workflow", "Meaning", "Relationships"]
    mri = level1["mri_task"]["layers"]
    grid = np.array(
        [
            [mri["shape"]["ok"], mri["workflow"]["ok"], mri["meaning"]["ok"], mri["relationships"]["ok"]],
            [True, False, True, True],
            [True, False, True, True],
        ],
        dtype=bool,
    )
    cmap_ab = LinearSegmentedColormap.from_list("passfail", [FAIL_C, PASS_C])
    ax.imshow(np.where(grid, 1.0, 0.0), cmap=cmap_ab, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), cols_a)
    ax.set_yticks(range(3), rows_a)
    for i in range(3):
        for j in range(4):
            ax.text(
                j,
                i,
                "PASS" if grid[i, j] else "FAIL",
                ha="center",
                va="center",
                color="white",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_title("A. Toy: schema-valid can still be the wrong action", pad=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(
        0.0,
        -0.20,
        "MRI codes SNOMED 279039007 Low back pain while the note holds radiculopathy.\n"
        "Site B and agent draft 1 fail workflow only; a schema check still says valid.",
        transform=ax.transAxes,
        fontsize=9,
        color=SLATE,
        ha="left",
        va="top",
    )

    # ----- B. Detection heatmap -----
    ax = ax_b
    kinds = ["shape", "workflow", "dangling", "swapped", "meaning"]
    kind_labs = [
        "Shape (extra / type)",
        "Workflow (bad status)",
        "Dangling subject",
        "Swapped subject",
        "Wrong real code",
    ]
    checkers = ["schema", "valueset", "referential", "gold"]
    check_labs = ["Schema", "Value set", "Ref exists", "Gold label"]
    det = metrics["mutations"]["detection"]
    mat = np.array(
        [[det[k][c]["pct"] if det[k][c]["pct"] is not None else 0.0 for c in checkers] for k in kinds],
        dtype=float,
    )
    heat = LinearSegmentedColormap.from_list(
        "detect", ["#F7F3E8", "#C9D6A5", "#4C8C6A", "#1B4F4A"]
    )
    im = ax.imshow(mat, cmap=heat, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(4), check_labs)
    ax.set_yticks(range(5), kind_labs)
    for i in range(5):
        for j in range(4):
            val = mat[i, j]
            ax.text(
                j,
                i,
                f"{val:.0f}%",
                ha="center",
                va="center",
                color="white" if val >= 55 else NAVY,
                fontsize=10,
                fontweight="bold",
            )
    ax.set_title("B. Detection rate on labelled Synthea mutations", pad=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, shrink=0.92)
    cbar.set_label("flagged %", fontsize=9)
    cbar.ax.tick_params(labelsize=9)
    wf = metrics["mutations"]["workflow_by_type"]
    ax.text(
        0.0,
        -0.20,
        f"Illegal status: Encounter {wf['Encounter']['valueset_pct']:.0f}%, "
        f"MedicationRequest {wf['MedicationRequest']['valueset_pct']:.0f}% caught.\n"
        f"Condition.clinicalStatus is a CodeableConcept "
        f"({wf['Condition']['schema_valid_pct']:.0f}% still valid). Gold = original Synthea values.",
        transform=ax.transAxes,
        fontsize=9,
        color=SLATE,
        ha="left",
        va="top",
    )

    # ----- C. Silent drop -----
    ax = ax_c
    curve = metrics["silent_drop"]["encounter_curve"]
    xs = [r["site_b_pct"] for r in curve]
    kept = [r["filter_kept_pct"] for r in curve]
    flagged = [r["validation_flagged_pct"] for r in curve]
    ax.plot(xs, kept, color=FAIL_C, lw=2.2, marker="o", ms=5, label="Filter keeps (finished)")
    ax.plot(xs, flagged, color=PASS_C, lw=2.2, marker="s", ms=5, label="Validator flags (current)")
    ax.plot(xs, xs, color=SLATE, lw=1.2, ls="--", label="True site-B share")
    p50 = metrics["silent_drop"]["p50"]
    ax.axvline(50, color=GOLD, lw=1.0, ls=":", alpha=0.9)
    ax.plot(50, p50["filter_kept_pct"], marker="D", ms=8, color=GOLD, zorder=5)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-4, 108)
    occ = metrics["silent_drop"]["occupancy_sim"]
    ax.set_xlabel("Share of Encounter rows remapped to site-B synonym 'current' (%)")
    ax.set_ylabel("Percent of Encounter records")
    ax.set_title("C. Silent drop: filter on an allowed status vs validate", pad=8)
    ax.legend(loc="center left", frameon=True, fancybox=False, edgecolor="#DDD")
    ax.grid(axis="y", color="#EEE", lw=0.8)
    ax.text(
        0.0,
        -0.22,
        f"At 50% site B: filter keeps {p50['filter_kept_pct']:.0f}%, "
        f"validator flags {p50['validation_flagged_pct']:.0f}%.\n"
        f"Occupancy on {occ['n']} real Encounter shells: "
        f"in-progress {occ['filter_in_progress_kept']}/{occ['n']}; "
        f"'active' {occ['filter_active_kept']}/{occ['n']}.",
        transform=ax.transAxes,
        fontsize=9,
        color=SLATE,
        ha="left",
        va="top",
    )

    # ----- D. RxNorm ambiguity -----
    ax = ax_d
    lookup = metrics["rxnorm"]["lookup"]
    drugs = ["metoprolol", "ibuprofen", "lisinopril", "atorvastatin"]
    name_n = [lookup[d]["n_name_only"] for d in drugs]
    prod_n = [lookup[d]["n_product"] for d in drugs]
    x = np.arange(len(drugs))
    w = 0.36
    b1 = ax.bar(x - w / 2, name_n, w, color=TEAL, label="Name-only (ingredient)")
    b2 = ax.bar(x + w / 2, prod_n, w, color=GOLD, label="Product-level (dose + form)")
    ax.set_xticks(x, [d.capitalize() for d in drugs])
    ax.set_ylabel("Matching SBD + SCD concepts (RxNav)")
    ax.set_title("D. RxNorm: a drug name is not a product code", pad=8)
    ymax = max(name_n + prod_n) * 1.22
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, 3.6)
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + ymax * 0.012,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=NAVY,
            )
    ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#DDD")
    ax.grid(axis="y", color="#EEE", lw=0.8)
    ax.text(
        0.0,
        -0.20,
        f"Name-only 'metoprolol' hits {lookup['metoprolol']['n_name_only']} products; "
        f"25 mg ER tablet hits {lookup['metoprolol']['n_product']}\n"
        f"(SCD {METO_25_ER} + Toprol SBD). Talk's product: rxcui {METO_25_ER}.",
        transform=ax.transAxes,
        fontsize=9,
        color=SLATE,
        ha="left",
        va="top",
    )

    fig.text(
        0.11,
        0.02,
        "Synthea FHIR R4 sample (synthetic, open license) + NLM RxNav RxNorm.  "
        "healthchain 0.18.1 validates structure and primitive bindings only.  "
        "Level 1 agent drafts are scripted, not LLM output.  "
        "Talk said Encounter.status 'active'; R4 live-stay value is 'in-progress'.",
        fontsize=9,
        color=SLATE,
        ha="left",
        va="bottom",
        wrap=True,
    )

    path = ART / "row32_valid_json_not_enough.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    t0 = time.perf_counter()
    if not LEVEL1.exists():
        raise SystemExit("Run level1_toy.py first (needs artifacts/level1_summary.json)")
    level1 = json.loads(LEVEL1.read_text())

    rxnorm = load_rxnorm()
    synthea = load_synthea()
    by_type = synthea["by_type"]
    patient_ids = synthea["patient_ids"]

    corpus = validate_corpus(by_type, synthea["obs_sample"])
    mutations = run_mutations(by_type, patient_ids)
    drop = silent_drop(by_type["Encounter"], by_type["MedicationRequest"])

    # Assertions — talk claims, operationalised.
    enc_pt = corpus["per_type"]["Encounter"]
    mr_pt = corpus["per_type"]["MedicationRequest"]
    assert enc_pt["n"] == 6886
    assert mr_pt["n"] == 4686
    assert synthea["n_patient_bundles"] == 118
    assert len(patient_ids) == 118
    assert enc_pt["valid_pct"] == 100.0
    assert mr_pt["valid_pct"] == 100.0
    assert corpus["per_type"]["Patient"]["valid_pct"] == 100.0
    assert synthea["n_chronic_lbp"] == 24
    assert synthea["mr_status"].get("completed") == 4327
    assert synthea["mr_status"].get("active") == 359

    det = mutations["detection"]
    assert det["shape"]["schema"]["pct"] == 100.0
    assert det["workflow"]["valueset"]["pct"] >= 60.0  # Conditions dilute this; check by type
    assert mutations["workflow_by_type"]["Encounter"]["valueset_pct"] == 100.0
    assert mutations["workflow_by_type"]["MedicationRequest"]["valueset_pct"] == 100.0
    assert mutations["workflow_by_type"]["Condition"]["schema_valid_pct"] == 100.0
    assert det["dangling"]["referential"]["pct"] == 100.0
    assert det["dangling"]["schema"]["pct"] == 0.0
    assert det["swapped"]["referential"]["pct"] == 0.0
    assert det["swapped"]["gold"]["pct"] == 100.0
    assert det["meaning"]["schema"]["pct"] == 0.0
    assert det["meaning"]["valueset"]["pct"] == 0.0
    assert det["meaning"]["gold"]["pct"] == 100.0
    assert det["meaning"]["referential"]["pct"] == 0.0

    assert drop["p50"]["filter_kept_pct"] == 50.0
    assert drop["p50"]["validation_flagged_pct"] == 50.0
    assert drop["occupancy_sim"]["filter_active_kept"] == 0
    assert drop["occupancy_sim"]["filter_in_progress_kept"] == drop["occupancy_sim"]["n_site_a_in_progress"]

    assert rxnorm["lookup"]["metoprolol"]["n_name_only"] == 36
    assert rxnorm["lookup"]["metoprolol"]["n_product"] == 2
    assert METO_25_ER in rxnorm["lookup"]["metoprolol"]["product_rxcuis"]
    assert rxnorm["toolkit_metoprolol_25_has_866427"]

    # MRI from level 1 must stay 3/4.
    assert level1["mri_task"]["n_layers_pass"] == 3
    assert level1["mri_task"]["schema_valid"] is True

    elapsed = time.perf_counter() - t0
    metrics = {
        "talk": "Jennifer Jiang-Kells — When Valid JSON Isn't Enough — PyData Global 2026",
        "data": {
            "source": "Synthea FHIR R4 sample + NLM RxNav RxNorm (cached)",
            "synthea_url": "https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_fhir_latest.zip",
            "n_json_files": synthea["n_json_files"],
            "n_patient_bundles": synthea["n_patient_bundles"],
            "n_patients": len(patient_ids),
            "n_hospital_org_location_bundle": 1,
            "n_practitioner_bundle": 1,
            "n_rxnorm_files": 4,
            "synthetic": True,
            "license_note": "Synthea sample data is synthetic and openly licensed; RxNorm via NLM RxNav.",
            "type_counts": synthea["type_counts"],
            "enc_status": synthea["enc_status"],
            "mr_status": synthea["mr_status"],
            "n_encounters": synthea["type_counts"]["Encounter"],
            "n_medication_requests": synthea["type_counts"]["MedicationRequest"],
            "n_conditions": synthea["type_counts"]["Condition"],
            "n_observations": synthea["type_counts"]["Observation"],
            "n_imaging_studies": synthea["type_counts"]["ImagingStudy"],
            "n_chronic_lbp": synthea["n_chronic_lbp"],
            "chronic_lbp_code": LBP_CODE,
            "chronic_lbp_display": LBP_DISPLAY,
        },
        "validator": {
            "library": "healthchain 0.18.1 (healthchain.fhir.validation.validate_resource, FHIRToolkit)",
            "fhir_version": "R4/R4B",
            "checks": "structure (types, required, extra fields) + required primitive code bindings",
            "does_not_check": [
                "CodeableConcept/Coding bindings (no ValueSet expansion)",
                "reference integrity",
                "clinical meaning / right code for this patient",
                "FHIRPath invariants",
                "profile conformance (US Core etc.)",
            ],
        },
        "corpus_validation": corpus,
        "mutations": mutations,
        "silent_drop": drop,
        "rxnorm": rxnorm,
        "level1_echo": {
            "mri_schema_valid": level1["mri_task"]["schema_valid"],
            "mri_layers_pass": level1["mri_task"]["n_layers_pass"],
            "mri_symptom_code": level1["mri_task"]["symptom_code"],
            "mri_diagnosis_code": level1["mri_task"]["diagnosis_code"],
            "icu_filter_in_progress_drop_pct": level1["icu_occupancy"]["filter_in_progress_drop_pct"],
            "icu_filter_active_drop_pct": level1["icu_occupancy"]["filter_active_drop_pct"],
            "agent_draft1_ok": level1["agent_loop"]["gate2_validation"]["draft1_ok"],
            "agent_draft2_ok": level1["agent_loop"]["gate2_validation"]["draft2_ok"],
            "agent_rxcui": level1["agent_loop"]["gate1_lookup"]["chosen_rxcui"],
            "n_allowed_medicationstatement_statuses": level1["agent_loop"]["gate2_validation"]["n_allowed_statuses"],
        },
        "chart": "artifacts/row32_valid_json_not_enough.png",
        "takeaway": "Validate actions, not payloads.",
        "runtime_s": round(elapsed, 3),
    }

    chart_path = make_chart(level1, metrics)
    metrics["chart_path"] = str(chart_path)
    metrics["runtime_s"] = round(time.perf_counter() - t0, 3)
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n")

    print("=== level2_deep_dive.py ===")
    print(
        f"Synthea: {synthea['n_patient_bundles']} patients, "
        f"{synthea['type_counts']['Encounter']} Encounter (all finished), "
        f"{synthea['type_counts']['MedicationRequest']} MedicationRequest "
        f"({synthea['mr_status']['completed']} completed / {synthea['mr_status']['active']} active), "
        f"{synthea['n_chronic_lbp']} chronic low-back-pain Conditions"
    )
    print(
        f"Corpus validation: {corpus['n_valid']}/{corpus['n_checked']} valid "
        f"({corpus['valid_pct']}%) in {corpus['validate_s']}s"
    )
    print(
        f"Mutations: meaning schema-detect {det['meaning']['schema']['pct']}% / "
        f"gold {det['meaning']['gold']['pct']}%; "
        f"dangling ref-detect {det['dangling']['referential']['pct']}%; "
        f"Condition discontinued clinicalStatus still valid "
        f"{mutations['workflow_by_type']['Condition']['schema_valid_pct']}%"
    )
    print(
        f"Silent drop p=50%: filter keeps {drop['p50']['filter_kept_pct']}% of Encounters, "
        f"validator flags {drop['p50']['validation_flagged_pct']}%"
    )
    print(
        f"RxNorm metoprolol: name-only {rxnorm['lookup']['metoprolol']['n_name_only']} vs "
        f"25 mg ER tablet {rxnorm['lookup']['metoprolol']['n_product']} (rxcui {METO_25_ER})"
    )
    print(f"Wrote {out}")
    print(f"Wrote {chart_path}")
    print(f"elapsed_s={metrics['runtime_s']:.3f}")
    print("TAKEAWAY: validate actions, not payloads.")


if __name__ == "__main__":
    main()
