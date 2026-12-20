# Slide Plan — Row 22: World Models for Long-Horizon Computer Use

- **Source Talk**: Nevasini Sasikumar — *World Models for Long-Horizon Computer Use* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=ODP2SoNA6Tc
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/artifacts/row22_world_models_computer_use.png`
- **GPU Needed**: No (CPU-only toy env + sklearn/torch action-type proxy; combined runtime ~7 s)

---

## Slide 1 — Per-step 90% is the wrong dashboard: 0.90^30 = 4.24%, and cliffs are not slips

**Headline**: *A 90% per-step agent finishes a 30-step report 4.2391% of the time — unless it can imagine the click before it commits.*

**Core Idea (Level 1 Toy — SIMULATED form/report state machine, seed 2026, 250 episodes/cell)**:
- **Compounding math** (exact, asserted): `0.90^30 = 0.04239116` (**4.2391%**); `0.95^30 = 0.21463876` (**21.4639%**); `0.99^30 = 0.73970037` (**73.97%**). The speaker rounded these to ~4% / ~21% / ~75%. By step 10 a 90% agent has already lost **65.1322%** of runs (`0.90^10 = 0.34867844`).
- **Slips vs cliffs**: the `p^n` curve treats every mistake as fatal. In the toy GUI, `SUBMIT` unsaved/incomplete and `CLOSE` without save are irreversible; a wrong `FILL` is a recoverable slip. Naive `0.90^16 = 0.185302`; a reactive 90% policy on the 16-step form actually succeeds **0.68** of the time because most random actions are slips, but it still walks off a cliff in **0.264** of runs.
- **Short-horizon MPC** (talk's plug-in): collect **7179** transitions (scripted + demos + failed rollouts, **383** cliff transitions); a tabular `P(s'|s,a)` plus progress/cliff heads (holdout next-state acc **1.0** on **6901** scored pairs). The policy proposes a handful of actions, the model rolls each **H=3** imagined steps, only the first action of the best branch is executed, then re-encode and replan. On the 16-step form: MPC success **1.0**, cliff rate **0.0**, lift **+32.0 pp** vs reactive. On the short 6-step form reactive is already **0.84** (talk: stay reactive when tasks are short). Ensemble disagreement averaged **3.652** human-fallback blocks per long episode.

**Short Code Snippet (compounding + one MPC step)**:
```python
finish_prob = 0.90 ** 30          # 0.04239116 — per-step 90% is not a 30-step metric

action, fallback = mpc_act(state, world_model, horizon=3, ensemble=models)
# if ensemble disagrees on SUBMIT/CLOSE: do not take the irreversible click
state = env.step(action)          # commit one real action, then replan
assert checkpoint(state)["file_saved"]   # grade application state, not the action sequence
```

**Bottom Takeaway**: *Per-step accuracy hides compounding error; a world model earns its keep on long tasks with irreversible clicks.*

---

## Slide 2 — OSWorld-Verified: success collapses at the step cap, not along p^n

**Headline**: *On 2,523 real scored computer-use rollouts, failed trajectories hit the step limit 61.983% of the time; stretching UI-TARS from 15 to 50 steps does not raise success.*

**Real Open-Source Dataset**:
- **Source**: OSWorld-Verified agent trajectories, `xlangai/ubuntu_osworld_verified_trajs` (Hugging Face), **361** Ubuntu desktop tasks × 10 domains. Cache: `/workspace/pydata-hackathon/data/row22_osworld/`. Screenshots were **not** extracted; each `traj.jsonl` line is one step (`step_num`, `action_timestamp`, `action`, `reward`, `done`).
- **Runs scored**: **7** dumps, **2,551** trajectories, **2,523** with `result.txt`, **48,211** consecutive transitions. Unique task ids in the dump: **369** (8 extra folders have no score). UI-TARS is missing 2 scores at each budget. Qwen2.5-VL-72B is 15-step only. Cached `all_result.json` is a **separate** per-domain snapshot (mean score **0.401546** on 361 tasks) and does not exactly match any of the 7 runs.

**Verified Deep-Dive Metrics** (full success = score ≥ 1):
- **Per run, full-success rate**: Claude Sonnet 4.5 **0.418283** (15-step, n=361, mean score **0.42882**) → **0.562327** (50-step, mean score **0.580819**), lift **+14.404 pp**. UI-TARS-1.5-7B **0.247911** → **0.24234** (**-0.557 pp**). o3 **0.088643** → **0.166205** (**+7.756 pp**). Qwen2.5-VL-72B 15-step **0.041551**. Pooled 15-step **0.199029** (n=1,442); pooled 50-step **0.323774** (n=1,081).
- **Survivorship vs naive p^n**: Claude-15 successes average **10.821** steps, failures **15.748** steps, and **0.861905** of those failures sit at the 15-step cap. Implied i.i.d. `p̂ = 0.418283^(1/10.821) = 0.922613` — this is **not** per-step accuracy (OSWorld scores application state). Pooled length bins: 15-step **1–5** **0.261603** (n=237), **6–10** **0.521951** (n=205), **11–15** **0.112971** (n=956, **0.849372** at cap). 50-step **1–10** **0.645161** (n=248) down to **36–50** **0.08742** (n=469). Real success-by-length follows the cap, not the talk's `0.90^n` curve.
- **Behavioural signals** (637 successes / 1,886 failures): hit step cap **0.149137** vs **0.61983**; action loop **0.160126** vs **0.40456**; repeat×3+ **0.10989** vs **0.297455**; `FAIL` action **0.076923** vs **0.203606**; `DONE` **0.839874** vs **0.232238**. Mean step interval **19.7128 s** (success) vs **26.2716 s** (fail).
- **Per-domain (Claude 4.5, 50-step)**: hardest `multi_apps` **0.430108** (n=93); easiest `os` **0.708333** (n=24).
- **World-model PROXY** (discretised action types, **not** the talk's pixel + accessibility-tree latent): task-holdout next-type logreg acc **0.672686** vs majority **0.63203** (n_test=9,691); tiny CPU MLP **0.68899**. Task-family holdout (`multi_apps`): **0.610448** vs majority **0.550946**. Prefix/behaviour success head AUC **0.829047** vs length-only **0.705259**; family-holdout AUC **0.8728**.
- **Not reproduced**: speaker-reported **~15%** long-horizon gain from SFT on successful trajectories then preference/reward modelling with task-family holdout; pixel+a11y encoder; JEPA as an action-conditioned, time-stepped predictor (Q&A only).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/artifacts/row22_world_models_computer_use.png` (4-panel: A. toy `p^n` compounding; B. real OSWorld success vs length vs `0.90^n`; C. 15 vs 50-step budget by agent; D. repeat / loop / cap / FAIL / DONE rates by outcome).

**Bottom Takeaway**: *Score checkpoints on application state, treat the step cap as right-censoring, and do not read a world model into a reactive agent's extra steps.*
