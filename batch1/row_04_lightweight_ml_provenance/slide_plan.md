# Slide Plan — Row 4: Lightweight Provenance for Large-Scale ML Experiments

- **Source Talk**: Salih Serdar Guclu — *Lightweight Provenance for Large-Scale ML Experiments* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=vKbBAteY988
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/artifacts/row04_provenance_forensics.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Server-Free ML Provenance: Immutable Per-Attempt JSON + W3C PROV

**Headline**: *Decouple recording from investigation: mint immutable per-attempt URIs and reconstruct full lineage offline in pandas.*

**Core Idea (Level 1 Toy Takeaways)**:
- **Zero Lineage Server**: Wrap each DAG task in a Python context manager that captures inputs, mints immutable URIs keyed by `(run_id, task, attempt)` so retries **never overwrite** `train.parquet`, and writes one string-only JSON + pointer file. Fail the task if the provenance write fails.
- **Offline W3C PROV Reconstruction**: Fetch pointer JSONs into 3 pandas tables (`activities`, `was_generated_by`, `used`) plus in-memory BFS reachability — no database or lineage service required.
- **Retry Isolation Verified**: Retried task mints distinct URIs (`.../train/1/train.parquet` vs `.../train/2/train.parquet`), preserving failed-attempt forensics.

**Short Code Snippet (Provenance Context Manager)**:
```python
with ProvStep(store, run_id="run_11", task="train", attempt=2, commit="9d4f2b7") as p:
    p.register_input(train_uri)
    model_uri = p.new_output("model.json")   # -> s3://run-data/run_11/train/2/model.json
    model = fit_tfidf_logreg(train_data)
    p.log_metric("accuracy", f"{acc:.4f}")   # string-only immutable JSON written on exit
```

**Bottom Takeaway**: *Immutable per-attempt JSONs give you audit-grade lineage for pennies — without operating a lineage server.*

---

## Slide 2 — Deep Dive: 4 Forensic Queries with 1.00 Precision & Recall on AG News

**Headline**: *Across 12 real NLP training runs (`fancyzhx/ag_news`), pandas merges + BFS pinpoint every tainted model with 100% accuracy.*

**Real Open-Source Dataset**:
- **Source**: `fancyzhx/ag_news` (`train` split, **1,000 real news articles**, 4 classes) fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=fancyzhx/ag_news&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row04_ag_news.json`.
- **Pipeline**: 12 end-to-end TF-IDF + LogisticRegression runs (`ingest_labels → ingest_features → combine → split → train → evaluate → register`), producing **86** immutable pointer JSONs.

**Verified Deep-Dive Metrics**:
- **Reconstructed W3C PROV Graph (from JSON only)**: **86** activities, **98** `wasGeneratedBy` edges, **122** `used` edges, **248** transitive BFS reachability pairs.
- **Model Accuracy Impact**: Clean runs **0.77–0.79** vs bad-window runs **0.41–0.51** vs buggy-commit runs **0.48** vs hotfix-retry runs **0.79**.
- **All 4 Forensic Queries Achieved Precision = 1.00, Recall = 1.00**:
  1. *Bad data window (May 2–4)*: flagged `run_04, run_05`
  2. *Stale ingest (>7 days lag)*: flagged `run_06, run_07`
  3. *Buggy commit (`e4b9d2a`) blast radius*: flagged `run_08, run_09, run_10`
  4. *Heterogeneous commits (mid-DAG retry-with-hotfix)*: flagged `run_11, run_12`

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/artifacts/row04_provenance_forensics.png` (3-panel figure: A. reconstructed W3C PROV DAG for `run_11` showing failed attempt 1 vs hotfix attempt 2, B. 4 forensic queries table, C. test accuracy across clean vs tainted runs).

**Bottom Takeaway**: *When a production NLP model degrades, 3 pandas tables + BFS over object-store JSONs answer "which models are tainted?" in milliseconds.*
