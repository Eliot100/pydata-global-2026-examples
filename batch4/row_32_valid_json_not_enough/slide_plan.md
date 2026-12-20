# Slide Plan — Row 32: When Valid JSON Isn’t Enough

- **Source Talk**: Jennifer Jiang-Kells — *When Valid JSON Isn’t Enough* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=80-sD_5yjzM
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/row32_valid_json_not_enough.png`
- **GPU Needed**: No (healthchain 0.18.1 FHIR validator + RxNorm JSON; no LLM)

---

## Slide 1 — Schema-valid JSON can still deny the MRI and drop the ward

**Headline**: *A FHIR Task for MRI prior auth is valid JSON with the symptom code “Low back pain” (SNOMED 279039007) while the same note holds lumbar radiculopathy (128196005) — 3 of 4 layers pass, meaning fails, the scan is denied.*

**Core Idea (Level 1 toy — healthchain FHIRToolkit, scripted agent drafts)**:
- Four layers: **shape** (fields/types), **workflow** (allowed statuses), **meaning** (right code for this patient), **relationships** (subject points at a real Patient).
- **Story 1 — MRI Task**: `validate_resource` returns `valid=true`, 0 issues. Shape, workflow (`Task.status` = `requested`), and relationships pass. Meaning fails: the coded concept is the symptom; the diagnosis that would justify the MRI sits in `description`. Correcting the code to 128196005 keeps the Task schema-valid and passes meaning.
- **Story 2 — ICU occupancy**: 8 Encounter shells, 4 site A with FHIR R4 live-stay status `in-progress`, 4 site B with the site-local synonym `current`. Filter on `in-progress` keeps **4**, silently drops **4** (**50.0%**). Filter on the talk’s word `active` keeps **0** / drops **8** (**100.0%**) — `active` is not in Encounter.status. Validation flags all **4** site-B rows (`Encounter.status`, `code-invalid`). Bed names `ICU-3` vs `dependency-3` still need a mapping; that difference is allowed.
- **Story 3 — three gates**: (1) `lookup_code("metoprolol 25")` returns rxcui **866427** (the 25 mg ER tablet); name-only `"metoprolol"` is already **2** hits (25 mg vs 100 mg ER); invented `"METO-25-ER"` is rejected. (2) `build_resource(..., status="discontinued")` fails with a structured report: *Value 'discontinued' is not in the required value set* on `MedicationStatement.status` — **8** allowed values, hint **stopped**. Retry with `stopped` passes, still rxcui **866427**. (3) The MRI wrong-code Task still needs a clinician. Agent drafts are a **deterministic simulation**, not LLM output.

**Short Code Snippet (gate 2 — errors as data)**:
```python
kit = FHIRToolkit(bundle=patient_bundle)          # healthchain 0.18.1
code = kit.run_tool("lookup_code", {"query": "metoprolol 25"})[0]
draft = kit.run_tool("build_resource", {
    "resource_type": "MedicationStatement", "subject": "Patient/pat-meds",
    "code": code["code"], "status": "discontinued",   # English, not in the 8-value set
})
# draft["ok"] is False; issues[0]["expression"] == "MedicationStatement.status"
# diagnostics lists: active, completed, entered-in-error, intended, stopped, ...
draft = kit.run_tool("build_resource", {**same, "status": "stopped"})  # ok True
```

**Bottom Takeaway**: *Validate actions, not payloads. Narrow typed tools so the agent is not relying on memory; validation so it can fix its own mistakes; a person in the loop for the things that are valid but still wrong.*

---

## Slide 2 — 21,272 Synthea resources are 100% schema-valid; meaning and swapped patients still sail through

**Headline**: *On 118 Synthea patients, healthchain accepts every Encounter, Condition, and MedicationRequest (21,272/21,272 = 100.0%). Illegal status is caught 100% on Encounter/MedicationRequest and 0% on Condition.clinicalStatus. A 50% site-B remap of “finished” → “current” silently drops 3,443 encounters; RxNorm “metoprolol” hits 36 products, the 25 mg ER tablet is 2 (rxcui 866427).*

**Real Open-Source Dataset**:
- [Synthea FHIR R4 sample](https://synthetichealth.github.io/synthea-sample-data/) (synthetic, openly licensed), cached at `/workspace/pydata-hackathon/data/row32_fhir/`: **124** JSON files = **118** patient bundles + hospitalInformation + practitionerInformation + **4** RxNav RxNorm responses (metoprolol, ibuprofen, lisinopril, atorvastatin).
- **118** Patient, **6,886** Encounter (all `finished`), **4,686** MedicationRequest (**4,327** completed / **359** active), **4,453** Condition including **24** *Chronic low back pain (finding)* (SNOMED **278860009**), **1,906** Medication / MedicationAdministration, **517** ImagingStudy, **64,460** Observation.
- Validator: **healthchain 0.18.1** `validate_resource` / `FHIRToolkit` (structure + required primitive code bindings). It does **not** check CodeableConcept bindings, reference integrity, or clinical meaning.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

Corpus (all Patient, Encounter, Condition, MedicationRequest, Medication, MedicationAdministration, ImagingStudy, plus an 800-Observation sample): **21,272 / 21,272 valid (100.0%)** in **3.95 s**.

| Mutation (n) | Schema | Value set | Ref exists | Gold label |
|---|---|---|---|---|
| Shape extra/wrong type (650) | **100%** | 0% | 0% | 0% |
| Workflow illegal status (650) | 0% | **76.92%** | 0% | 0% |
| Dangling subject (650) | 0% | 0% | **100%** | 100% |
| Swapped subject, real other patient (650) | 0% | 0% | **0%** | **100%** |
| Wrong real code (549) | **0%** | **0%** | 0% | **100%** |

- Sample: **250** Encounter + **250** MedicationRequest + **150** Condition. Workflow **76.92%** is the mix: Encounter and MedicationRequest illegal status (`current` / `discontinued`) are caught **100%**; `Condition.clinicalStatus` is a CodeableConcept, so **150 / 150 = 100%** of `discontinued` Conditions still look valid.
- Silent drop on all **6,886** Encounters: remap a fraction from `finished` → `current`. At **50%** site B, a `status == finished` filter keeps **3,443 (50.0%)** and validation flags **3,443 (50.0%)**. At **25%**, filter keeps **74.99%**, validator flags **1,722 (25.01%)**. Occupancy sim on **400** real Encounter shells: filter `in-progress` keeps **200/400**; filter `active` keeps **0/400**.
- A `completed`-only MedicationRequest filter already drops the **359** legal `active` rows (**7.66%**) — an incomplete allowed-value list, on top of illegal synonyms.
- RxNorm (SBD+SCD): name-only vs product-level hits — metoprolol **36 vs 2**, ibuprofen **79 vs 24**, lisinopril **21 vs 5**, atorvastatin **32 vs 8**. FHIRToolkit `lookup_code("metoprolol")` returns **36**; `"metoprolol 25"` returns **10** and includes rxcui **866427**. Catalog size **168** product concepts.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/row32_valid_json_not_enough.png` (4-panel: A. toy four-layer PASS/FAIL for the MRI Task, site-B Encounter, and agent draft 1; B. detection heatmap on labelled Synthea mutations; C. silent-drop curves as site-B share of Encounter.status `current` grows; D. RxNorm name-only vs product-level hit counts).

**What is real vs simulated / not reproduced**:
- Real: Synthea FHIR R4 sample bundles and NLM RxNav RxNorm JSON (cached); healthchain 0.18.1 validation, `FHIRToolkit.run_tool` lookup/build/validate; labelled mutations and the site-B status remap measured against that validator.
- Simulated: Level 1 MRI Task, 8-bed ICU, and agent drafts (scripted `discontinued` → `stopped`, not an LLM); occupancy statuses written onto real Encounter shells; gold-label meaning checks use the original Synthea code/subject, not a clinician.
- Not reproduced: the speaker’s NHS Mage deployment and clinician evaluation; the 2024 “70% of US hospitals using FHIR” figure; a live LLM in the agent loop (no model available offline); full `$validate` against US Core / UK Core profiles; SNOMED licensing (symptom/diagnosis codes are cited as in the talk, not expanded from a terminology server).
- Talk vs spec: the talk’s occupancy status `active` is **not** in FHIR R4 `Encounter.status` (live-stay value is `in-progress`; `active` is MedicationStatement / EpisodeOfCare / Condition language). The talk’s eight-value “stopped taking this medicine” record is **MedicationStatement.status**, not `Medication.status` (three values: active, inactive, entered-in-error). Both mismatches are measured.

**Bottom Takeaway**: *A 100% schema-valid extract can still drop a site, code the symptom instead of the diagnosis, and point at the wrong real patient. Work out what a correct action looks like in your domain — lookup, value-set, referential integrity, and a human for meaning — before it is saved or sent.*
