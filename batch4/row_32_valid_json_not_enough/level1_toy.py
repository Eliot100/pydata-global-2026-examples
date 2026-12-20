#!/usr/bin/env python3
"""Level 1 toy — when valid FHIR JSON is still the wrong action.

Talk: Jennifer Jiang-Kells, "When Valid JSON Isn't Enough" (PyData Global 2026).

Three stories from the talk, as small FHIR R4 resources, checked with
healthchain 0.18.1 (FHIRToolkit + validate_resource):

  1. MRI prior-auth Task: schema-valid, but the code is the symptom
     "low back pain" while the note holds the spinal-nerve diagnosis
     that would actually justify the scan.
  2. Same ICU occupancy, two sites: site A uses Encounter.status
     "in-progress" (the R4 live-stay value; the talk said "active");
     site B uses the site-local synonym "current". A filter on the
     allowed value silently drops site B.
  3. Agent loop, three gates: narrow typed tool + RxNorm lookup so the
     model never invents a drug code; validation that returns a
     structured report ("discontinued" is not one of the eight
     MedicationStatement statuses — use "stopped"); a clinician for
     meaning errors a schema cannot catch.

Agent drafts are deterministic scripted faults, not LLM output.
No network. Takeaway: validate actions, not payloads.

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

from healthchain.fhir.validation import validate_resource
from healthchain.tools import FHIRToolkit

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
SNOMED = "http://snomed.info/sct"

# Talk: symptom code is a perfect lexical match; the diagnosis that
# justifies an MRI is lumbar radiculopathy / spinal-nerve compression.
SYMPTOM_CODE = "279039007"
SYMPTOM_DISPLAY = "Low back pain"
DX_CODE = "128196005"
DX_DISPLAY = "Lumbar radiculopathy"
NOTE = (
    "Please review MRI lumbar spine. HPI: low back pain. "
    "Assessment: L5 spinal nerve root compression with lumbar radiculopathy."
)

# MedicationStatement.status (R4) has exactly eight values; the talk's
# "stopped taking this medicine" record uses this resource, not Medication.
MS_ALLOWED = [
    "active",
    "completed",
    "entered-in-error",
    "intended",
    "stopped",
    "on-hold",
    "unknown",
    "not-taken",
]
METOPROLOL_25_ER = "866427"
METOPROLOL_25_ER_NAME = (
    "24 HR metoprolol succinate 25 MG Extended Release Oral Tablet"
)

# FHIR R4 Encounter.status does not include the talk's word "active"
# (that is MedicationStatement / EpisodeOfCare / Condition). The live
# occupancy value is "in-progress". "current" is a site-local synonym.
ENC_LIVE = "in-progress"
ENC_SITE_B = "current"
TALK_FILTER = "active"


def _issue_rows(report) -> list[dict]:
    return [
        {
            "severity": i.severity,
            "code": i.code,
            "diagnostics": i.diagnostics,
            "expression": i.expression,
        }
        for i in report.issues
    ]


def _subject_exists(resource: dict, patient_ids: set[str]) -> bool:
    ref = None
    for key in ("subject", "for", "patient"):
        if isinstance(resource.get(key), dict):
            ref = resource[key].get("reference")
            break
    if not ref:
        return False
    token = ref.split("/")[-1]
    token = token.replace("urn:uuid:", "")
    return token in patient_ids or ref in patient_ids


def _meaning_mri(task: dict) -> dict:
    """Symptom-vs-diagnosis: a schema cannot see this, a clinician can."""
    code = ""
    display = ""
    coding = (task.get("code") or {}).get("coding") or []
    if coding:
        code = str(coding[0].get("code") or "")
        display = str(coding[0].get("display") or "")
    note = (task.get("description") or "").lower()
    has_nerve_dx = ("radicul" in note) or ("spinal nerve" in note)
    is_symptom = code == SYMPTOM_CODE or "low back pain" in display.lower()
    ok = not (has_nerve_dx and is_symptom)
    return {
        "ok": ok,
        "coded_as": display or code,
        "coded_code": code,
        "note_has_spinal_nerve_dx": has_nerve_dx,
        "reason": (
            "code is the symptom 'low back pain' while the note documents "
            "lumbar radiculopathy / L5 spinal nerve root compression — too "
            "vague to justify the MRI, so prior auth is denied"
            if not ok
            else "code matches the diagnosis in the note"
        ),
    }


def story1_mri_task() -> dict:
    patient = {
        "resourceType": "Patient",
        "id": "pat-mri",
        "name": [{"family": "Rivera", "given": ["Alex"]}],
        "gender": "female",
        "birthDate": "1978-04-12",
    }
    order = {
        "resourceType": "ServiceRequest",
        "id": "mri-lumbar",
        "status": "active",
        "intent": "order",
        "code": {
            "coding": [
                {
                    "system": SNOMED,
                    "code": "24120004",
                    "display": "Magnetic resonance imaging of lumbar spine",
                }
            ]
        },
        "subject": {"reference": "Patient/pat-mri"},
    }
    task = {
        "resourceType": "Task",
        "id": "mri-pa-wrong-code",
        "status": "requested",
        "intent": "order",
        "code": {
            "coding": [
                {
                    "system": SNOMED,
                    "code": SYMPTOM_CODE,
                    "display": SYMPTOM_DISPLAY,
                }
            ],
            "text": SYMPTOM_DISPLAY,
        },
        "description": NOTE,
        "for": {"reference": "Patient/pat-mri"},
        "focus": {"reference": "ServiceRequest/mri-lumbar"},
        "authoredOn": "2026-03-12T09:15:00Z",
    }
    patient_ids = {"pat-mri"}
    report = validate_resource(task)
    meaning = _meaning_mri(task)
    shape_ok = report.valid and not any(
        i.code in {"structure", "required", "value"} for i in report.issues
    )
    workflow_ok = report.valid and not any(i.code == "code-invalid" for i in report.issues)
    rel_ok = _subject_exists(task, patient_ids) and task["focus"]["reference"].endswith(
        "mri-lumbar"
    )
    layers = {
        "shape": {
            "ok": bool(shape_ok),
            "detail": "Task has status, intent, code, for, focus with the right types",
        },
        "workflow": {
            "ok": bool(workflow_ok),
            "detail": "Task.status 'requested' is in the required value set",
        },
        "meaning": {
            "ok": bool(meaning["ok"]),
            "detail": meaning["reason"],
        },
        "relationships": {
            "ok": bool(rel_ok),
            "detail": "for -> Patient/pat-mri (exists); focus -> ServiceRequest/mri-lumbar",
        },
    }
    n_pass = sum(1 for v in layers.values() if v["ok"])
    assert report.valid, "MRI Task must be schema-valid (the whole point)"
    assert layers["shape"]["ok"] and layers["workflow"]["ok"]
    assert layers["relationships"]["ok"]
    assert not layers["meaning"]["ok"]
    assert n_pass == 3

    corrected = json.loads(json.dumps(task))
    corrected["id"] = "mri-pa-right-code"
    corrected["code"] = {
        "coding": [{"system": SNOMED, "code": DX_CODE, "display": DX_DISPLAY}],
        "text": DX_DISPLAY,
    }
    corrected_report = validate_resource(corrected)
    corrected_meaning = _meaning_mri(corrected)
    assert corrected_report.valid and corrected_meaning["ok"]

    return {
        "resource_type": "Task",
        "schema_valid": bool(report.valid),
        "n_issues": len(report.issues),
        "layers": layers,
        "n_layers_pass": n_pass,
        "n_layers": 4,
        "symptom_code": SYMPTOM_CODE,
        "symptom_display": SYMPTOM_DISPLAY,
        "diagnosis_code": DX_CODE,
        "diagnosis_display": DX_DISPLAY,
        "note_excerpt": NOTE,
        "corrected_schema_valid": bool(corrected_report.valid),
        "corrected_meaning_ok": bool(corrected_meaning["ok"]),
        "takeaway": "A valid record can still be wrong.",
        "patient_ok": bool(validate_resource(patient).valid),
        "order_ok": bool(validate_resource(order).valid),
    }


def story2_icu_occupancy() -> dict:
    """Same eight ICU patients; two encodings of 'this patient is in this bed'."""
    patients = []
    encounters = []
    # Allowed site difference (talk): bed names and acuity codes need a mapping.
    site_a_bed, site_b_bed = "ICU-3", "dependency-3"
    site_a_acuity = {
        "system": SNOMED,
        "code": "24484000",
        "display": "Severe",
    }
    site_b_acuity = {
        "system": "http://example.org/nhs/icu-acuity",
        "code": "red",
        "display": "Red",
    }
    n_each = 4
    for i in range(n_each):
        pid = f"icu-a-{i}"
        patients.append(
            {
                "resourceType": "Patient",
                "id": pid,
                "name": [{"family": f"SiteA{i}", "given": ["Pat"]}],
            }
        )
        encounters.append(
            {
                "resourceType": "Encounter",
                "id": f"enc-a-{i}",
                "status": ENC_LIVE,
                "class": {
                    "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                    "code": "IMP",
                    "display": "inpatient encounter",
                },
                "type": [
                    {
                        "coding": [site_a_acuity],
                        "text": "Severe",
                    }
                ],
                "subject": {"reference": f"Patient/{pid}"},
                "location": [{"location": {"display": site_a_bed}}],
                "meta": {"tag": [{"code": "site-a"}]},
            }
        )
    for i in range(n_each):
        pid = f"icu-b-{i}"
        patients.append(
            {
                "resourceType": "Patient",
                "id": pid,
                "name": [{"family": f"SiteB{i}", "given": ["Pat"]}],
            }
        )
        encounters.append(
            {
                "resourceType": "Encounter",
                "id": f"enc-b-{i}",
                "status": ENC_SITE_B,
                "class": {
                    "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                    "code": "IMP",
                    "display": "inpatient encounter",
                },
                "type": [
                    {
                        "coding": [site_b_acuity],
                        "text": "Red",
                    }
                ],
                "subject": {"reference": f"Patient/{pid}"},
                "location": [{"location": {"display": site_b_bed}}],
                "meta": {"tag": [{"code": "site-b"}]},
            }
        )

    reports = [validate_resource(e) for e in encounters]
    n_schema_valid = sum(1 for r in reports if r.valid)
    n_flagged = sum(1 for r in reports if not r.valid)
    site_b_issues = _issue_rows(reports[n_each])  # first site-B encounter

    kept_in_progress = [e for e in encounters if e["status"] == ENC_LIVE]
    kept_active = [e for e in encounters if e["status"] == TALK_FILTER]
    n_dropped_in_progress = len(encounters) - len(kept_in_progress)
    n_dropped_active = len(encounters) - len(kept_active)

    # Bed-name / acuity differences are CodeableConcept + display — healthchain
    # does not bind those, so they stay schema-valid (need a mapping, not a reject).
    n_each_valid_shape_if_status_fixed = n_each  # site A all valid
    assert n_schema_valid == n_each
    assert n_flagged == n_each
    assert len(kept_in_progress) == n_each
    assert n_dropped_in_progress == n_each
    assert len(kept_active) == 0
    assert n_dropped_active == 2 * n_each
    assert any(i["code"] == "code-invalid" for i in site_b_issues)
    assert ENC_SITE_B in site_b_issues[0]["diagnostics"]

    # Allowed mapping: ICU-3 and dependency-3 are the same bed role.
    bed_map = {site_a_bed: "icu", site_b_bed: "icu"}
    acuity_map = {"Severe": "high", "Red": "high"}
    n_mappable_beds = sum(
        1
        for e in encounters
        if bed_map.get((e.get("location") or [{}])[0].get("location", {}).get("display"))
        == "icu"
    )

    return {
        "n_patients": len(patients),
        "n_encounters": len(encounters),
        "n_site_a": n_each,
        "n_site_b": n_each,
        "site_a_status": ENC_LIVE,
        "site_b_status": ENC_SITE_B,
        "talk_said_site_a_status": TALK_FILTER,
        "fhir_r4_encounter_active_in_valueset": False,
        "fhir_r4_encounter_live_status": ENC_LIVE,
        "n_schema_valid": n_schema_valid,
        "n_validation_flagged": n_flagged,
        "filter_in_progress_kept": len(kept_in_progress),
        "filter_in_progress_dropped": n_dropped_in_progress,
        "filter_in_progress_drop_pct": round(100.0 * n_dropped_in_progress / len(encounters), 1),
        "filter_active_kept": len(kept_active),
        "filter_active_dropped": n_dropped_active,
        "filter_active_drop_pct": round(100.0 * n_dropped_active / len(encounters), 1),
        "site_b_issue_diagnostics": site_b_issues[0]["diagnostics"],
        "site_b_issue_expression": site_b_issues[0]["expression"],
        "site_a_bed": site_a_bed,
        "site_b_bed": site_b_bed,
        "n_beds_mappable_to_icu": n_mappable_beds,
        "acuity_map": acuity_map,
        "takeaway": "Same word, different data: allowed differences need a mapping; illegal statuses fail silently unless you validate.",
    }


def story3_agent_loop() -> dict:
    """Three gates: typed tool + lookup, structured validation, human review."""
    patient = {
        "resourceType": "Patient",
        "id": "pat-meds",
        "name": [{"family": "Chen", "given": ["Jordan"]}],
        "gender": "male",
        "birthDate": "1955-08-03",
    }
    bundle = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "fullUrl": "urn:uuid:pat-meds",
                "resource": patient,
            }
        ],
    }
    kit = FHIRToolkit(bundle=bundle)
    tool_names = [t.name for t in kit.get_tools()]
    lookup_spec = next(t for t in kit.get_tools() if t.name == "lookup_code")
    lookup_never_invent = "never invent" in (lookup_spec.description or "").lower()

    # Gate 1: codes come from lookup, never from model memory.
    hits_name_only = kit.run_tool("lookup_code", {"query": "metoprolol"})
    hits_product = kit.run_tool("lookup_code", {"query": "metoprolol 25"})
    invented = kit.run_tool("lookup_code", {"query": "METO-25-ER"})
    catalog_codes = {h["code"] for h in hits_name_only} | {h["code"] for h in hits_product}
    invented_rejected = (not invented) or (
        isinstance(invented, dict) and invented.get("ok") is False
    ) or (isinstance(invented, list) and len(invented) == 0)
    assert isinstance(hits_product, list) and len(hits_product) >= 1
    assert hits_product[0]["code"] == METOPROLOL_25_ER
    assert len(hits_name_only) >= 2  # 25 mg ER and 100 mg ER in the demo catalog
    assert invented_rejected

    chosen = hits_product[0]
    patient_ref = "Patient/pat-meds"

    # Gate 2: first draft uses a reasonable English word that is not in the
    # eight-value MedicationStatement.status set. Validation returns the
    # allowed list so the agent can retry.
    draft1 = kit.run_tool(
        "build_resource",
        {
            "resource_type": "MedicationStatement",
            "subject": patient_ref,
            "code": chosen["code"],
            "display": chosen["display"],
            "system": chosen["system"],
            "status": "discontinued",
        },
    )
    assert draft1.get("ok") is False
    issues = draft1.get("issues") or []
    assert issues and issues[0]["code"] == "code-invalid"
    diagnostics = issues[0]["diagnostics"]
    assert "discontinued" in diagnostics
    assert "stopped" in diagnostics
    allowed_in_report = [s for s in MS_ALLOWED if s in diagnostics]
    assert "stopped" in allowed_in_report
    assert len(MS_ALLOWED) == 8

    draft2 = kit.run_tool(
        "build_resource",
        {
            "resource_type": "MedicationStatement",
            "subject": patient_ref,
            "code": chosen["code"],
            "display": chosen["display"],
            "system": chosen["system"],
            "status": "stopped",
        },
    )
    assert draft2.get("ok") is True
    resource = draft2["resource"]
    assert resource["status"] == "stopped"
    rxcui = resource["medicationCodeableConcept"]["coding"][0]["code"]
    assert rxcui == METOPROLOL_25_ER

    # Gate 3: the MRI wrong-code Task is still schema-valid, so it would pass
    # gates 1–2 if the code is a real catalog hit. Human review is required.
    mri = story1_mri_task()
    human_review_required_for_meaning = mri["schema_valid"] and (
        not mri["layers"]["meaning"]["ok"]
    )
    assert human_review_required_for_meaning

    return {
        "simulation": "deterministic scripted drafts, not LLM output",
        "library": "healthchain.tools.FHIRToolkit (run_tool / get_tools) + validate_resource",
        "tool_names": tool_names,
        "lookup_description_says_never_invent": lookup_never_invent,
        "gate1_lookup": {
            "query_name_only": "metoprolol",
            "n_hits_name_only": len(hits_name_only),
            "name_only_codes": [h["code"] for h in hits_name_only],
            "name_only_displays": [h["display"] for h in hits_name_only],
            "query_product": "metoprolol 25",
            "n_hits_product": len(hits_product),
            "chosen_rxcui": chosen["code"],
            "chosen_display": chosen["display"],
            "invented_query": "METO-25-ER",
            "invented_rejected": bool(invented_rejected),
            "patient_reference_from_bundle": patient_ref,
        },
        "gate2_validation": {
            "draft1_status": "discontinued",
            "draft1_ok": False,
            "draft1_issue_code": issues[0]["code"],
            "draft1_expression": issues[0].get("expression"),
            "draft1_diagnostics": diagnostics,
            "n_allowed_statuses": len(MS_ALLOWED),
            "allowed_statuses": MS_ALLOWED,
            "hint_use": "stopped",
            "draft2_status": "stopped",
            "draft2_ok": True,
            "draft2_rxcui": rxcui,
            "n_retries": 1,
        },
        "gate3_human_review": {
            "required_for_meaning_errors": True,
            "mri_schema_valid_but_wrong_code": True,
            "reason": "whether the diagnosis is the right one is clinical judgment; a validator cannot decide it",
        },
        "n_gates": 3,
        "n_gates_that_catch_discontinued": 2,  # tool is typed; validation returns the fix
        "n_gates_that_catch_mri_symptom_code": 1,  # only the clinician
        "takeaway": "Validate actions, not payloads.",
    }


def main() -> None:
    t0 = time.perf_counter()
    mri = story1_mri_task()
    icu = story2_icu_occupancy()
    agent = story3_agent_loop()

    summary = {
        "talk": "Jennifer Jiang-Kells — When Valid JSON Isn't Enough — PyData Global 2026",
        "library": "healthchain 0.18.1 (FHIRToolkit, validate_resource). fhir.resources Pydantic models under the hood.",
        "agent_drafts": "deterministic simulation of agent behaviour, not real LLM output",
        "fhir_version": "R4 / R4B (healthchain default)",
        "mri_task": mri,
        "icu_occupancy": icu,
        "agent_loop": agent,
        "four_layers": ["shape", "workflow", "meaning", "relationships"],
        "takeaway": "Validate actions, not payloads. Narrow typed tools so the agent is not relying on memory; validation so it can fix its own mistakes; a person in the loop for the things that are valid but still wrong.",
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    elapsed = time.perf_counter() - t0
    summary["runtime_s"] = round(elapsed, 3)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print("=== level1_toy.py ===")
    print(
        f"MRI Task schema_valid={mri['schema_valid']} layers_pass={mri['n_layers_pass']}/4 "
        f"(meaning FAIL: {SYMPTOM_DISPLAY} vs {DX_DISPLAY})"
    )
    print(
        f"ICU n={icu['n_encounters']} siteA={icu['site_a_status']} siteB={icu['site_b_status']}: "
        f"filter in-progress kept {icu['filter_in_progress_kept']} dropped {icu['filter_in_progress_dropped']}; "
        f"filter '{TALK_FILTER}' kept {icu['filter_active_kept']}; "
        f"validation flagged {icu['n_validation_flagged']}"
    )
    g1 = agent["gate1_lookup"]
    g2 = agent["gate2_validation"]
    print(
        f"Agent: lookup '{g1['query_product']}' -> rxcui {g1['chosen_rxcui']}; "
        f"draft1 '{g2['draft1_status']}' ok={g2['draft1_ok']}; "
        f"draft2 '{g2['draft2_status']}' ok={g2['draft2_ok']}; "
        f"human review required for MRI meaning"
    )
    print(f"Wrote {out}")
    print(f"elapsed_s={elapsed:.3f}")
    print("TAKEAWAY: validate actions, not payloads.")


if __name__ == "__main__":
    main()
