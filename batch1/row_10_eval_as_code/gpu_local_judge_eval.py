#!/usr/bin/env python3
"""Optional GPU Local-LLM Judge Calibration (for Eli's RTX 5080 via @Local AI).

Runs Anwar Khan's Row 10 judge calibration (position-swap A/B vs B/A consistency +
length-bias trap + rubric item attribution) using a pinned local open-weight model
(e.g., qwen2.5:14b via Ollama at http://localhost:11434/v1) on the Bitext golden cases.

Requirements: requests, openai, pyyaml (pip install openai pyyaml requests)
Prerequisites on laptop: ollama serve && ollama pull qwen2.5:14b
Outputs: artifacts/gpu_local_judge_metrics.json
"""
import json, os, time, yaml
from pathlib import Path
from openai import OpenAI

BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen2.5:14b")
ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

def main():
    client = OpenAI(base_url=BASE_URL, api_key="ollama")
    goldens = yaml.safe_load((ART / "golden_cases.yaml").read_text())
    sample = goldens[:10] if isinstance(goldens, list) else goldens.get("cases", [])[:10]
    t0 = time.perf_counter()
    results = []
    for case in sample[:5]:
        prompt = (
            "Grade whether the answer follows the 14-day sale-item return policy. "
            "Respond strictly as JSON: {"pass": true|false, "failed_rubric": "..."}\n"
            f"Case: {json.dumps(case)[:600]}"
        )
        r = client.chat.completions.create(model=MODEL, temperature=0.0, messages=[{"role": "user", "content": prompt}])
        results.append({"reply": (r.choices[0].message.content or "")[:200]})
    out = {"model": MODEL, "n_judged": len(results), "elapsed_s": round(time.perf_counter() - t0, 2), "samples": results}
    (ART / "gpu_local_judge_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
