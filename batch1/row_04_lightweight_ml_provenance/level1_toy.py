#!/usr/bin/env python3
"""Level 1 — server-free provenance: context manager, immutable URIs, W3C PROV + BFS.

Talk: Salih Serdar Guclu, "Lightweight Provenance for Large-Scale ML Experiments"
(PyData Global 2026). Run: python level1_toy.py
"""
from __future__ import annotations

import json
import shutil
from collections import deque
from pathlib import Path

import pandas as pd

ART = Path(__file__).resolve().parent / "artifacts"
STORE, REC, PTR = ART / "prov_l1", ART / "prov_l1" / "records", ART / "prov_l1" / "pointers"
BUGGY = "deadbeef"


class ProvenanceTask:
    """Wrap one pipeline step. URIs are keyed by (run_id, task, attempt)."""

    def __init__(self, run_id, task, attempt, git_commit, ts="2026-05-10T12:00:00Z"):
        self.run_id, self.task, self.attempt = run_id, task, int(attempt)
        self.git_commit, self.ts = git_commit, ts
        self.inputs, self.outputs, self.metrics, self.status = [], [], {}, "success"

    def register_input(self, uri):
        self.inputs.append(str(uri))

    def new_output(self, name):
        uri = f"s3://run-data/{self.run_id}/{self.task}/{self.attempt}/{name}"
        self.outputs.append(uri)
        return uri

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _tb):
        self.status = "failed" if exc_type else self.status
        rec = {"run_id": self.run_id, "task": self.task, "attempt": str(self.attempt),
               "git_commit": self.git_commit, "image_digest": "sha256:toy",
               "inputs": list(self.inputs), "outputs": list(self.outputs),
               "metrics": {k: str(v) for k, v in self.metrics.items()},
               "timestamp": self.ts, "status": str(self.status)}
        key = f"{self.run_id}__{self.task}__{self.attempt}"
        rec_path, ptr_path = REC / f"{key}.json", PTR / f"{key}.ptr"
        try:
            rec_path.write_text(json.dumps(rec, sort_keys=True))
            ptr_path.write_text(str(rec_path.resolve()))
        except OSError as exc:
            raise RuntimeError(f"provenance write failed: {key}") from exc
        return False


def reconstruct(store):
    recs = [json.loads(Path(p.read_text().strip()).read_text())
            for p in sorted((store / "pointers").glob("*.ptr"))]
    acts, wgb, used = [], [], []
    for r in recs:
        aid = f"{r['run_id']}:{r['task']}:{r['attempt']}"
        acts.append(dict(activity_id=aid, run_id=r["run_id"], task=r["task"],
                         attempt=int(r["attempt"]), git_commit=r["git_commit"],
                         timestamp=r["timestamp"], status=r["status"], metrics=r["metrics"]))
        wgb.extend({"artifact_uri": o, "activity_id": aid} for o in r["outputs"])
        used.extend({"activity_id": aid, "artifact_uri": i} for i in r["inputs"])
    return pd.DataFrame(acts), pd.DataFrame(wgb), pd.DataFrame(used)


def bfs_down(start, wgb, used):
    gen = wgb.groupby("activity_id")["artifact_uri"].apply(list).to_dict() if len(wgb) else {}
    cons = used.groupby("artifact_uri")["activity_id"].apply(list).to_dict() if len(used) else {}
    arts, acts, q = set(), set(), deque(list(start))
    while q:
        uri = q.popleft()
        if uri in arts:
            continue
        arts.add(uri)
        for aid in cons.get(uri, []):
            acts.add(aid)
            q.extend(gen.get(aid, []))
    return arts, acts


def pipe(run_id, commit, train_attempts=1):
    with ProvenanceTask(run_id, "ingest", 1, commit) as t:
        t.register_input("s3://raw/labels.csv")
        raw = t.new_output("raw.parquet")
    train_uris = []
    for att in range(1, train_attempts + 1):
        with ProvenanceTask(run_id, "train", att, commit) as t:
            t.register_input(raw)
            train_uris.append(t.new_output("train.parquet"))
            if att < train_attempts:
                t.status = "failed"
    with ProvenanceTask(run_id, "register", 1, commit) as t:
        t.register_input(train_uris[-1])
        t.new_output("model.bin")
    return train_uris


def main():
    if STORE.exists():
        shutil.rmtree(STORE)
    REC.mkdir(parents=True)
    PTR.mkdir(parents=True)
    u_clean = pipe("run_clean", "abc1234")
    u_retry = pipe("run_retry", "abc1234", train_attempts=2)
    pipe("run_buggy", BUGGY)
    assert u_retry[0] != u_retry[1]
    assert "/train/1/train.parquet" in u_retry[0] and "/train/2/train.parquet" in u_retry[1]
    acts, wgb, used = reconstruct(STORE)
    seeds = wgb.merge(acts, on="activity_id").query("git_commit == @BUGGY")["artifact_uri"]
    blast_art, blast_act = bfs_down(list(seeds), wgb, used)
    models = sorted(a for a in blast_art if a.endswith("model.bin"))
    summary = {"retry_uris": u_retry, "retry_never_collide": True, "clean_train_uri": u_clean[0],
               "n_activities": int(len(acts)), "n_was_generated_by": int(len(wgb)), "n_used": int(len(used)),
               "buggy_commit": BUGGY, "blast_artifacts": sorted(blast_art),
               "blast_activities": sorted(blast_act), "blast_models": models}
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
    print(acts.to_string(index=False))
    print("retry URIs", u_retry)
    print("buggy blast models", models)
    print("wrote", ART / "level1_summary.json")


if __name__ == "__main__":
    main()
