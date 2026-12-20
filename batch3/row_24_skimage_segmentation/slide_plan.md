# Slide Plan — Row 24: Images Are Data — A scikit-image Segmentation Playbook

- **Source Talk**: Dr. Nisha Arora — *Images Are Data — A scikit-image Segmentation Playbook* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=BecPaA2eh1g
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/row24_skimage_segmentation.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/level1_toy_pipeline.png`
- **GPU Needed**: No (CPU verified; Cellpose/SAM not installed)

---

## Slide 1 — A grayscale image is a NumPy array, and Otsu is not a count

**Headline**: *Watershed recovered 38 touching nuclei that connected components merged — 288 vs 250 on `human_mitosis` — and intensities were measured on the RAW image.*

**Core Idea (Level 1 Toy — `skimage.data.human_mitosis()`, 512×512 uint8)**:
- **Images are arrays.** Drop the alpha channel of RGBA; convert to grayscale; do **not** filter RGB channels independently for bio analysis.
- **Talk pipeline (scikit-image 0.26):** Gaussian σ=**1.0** → Otsu threshold **35.9506** → `remove_small_objects(max_size=64)` → SciPy EDT → `peak_local_max(min_distance=7)` → `watershed(-distance)`. API note: 0.26 replaced `min_size` with `max_size` (drops area ≤ max_size) and `selem` with `footprint`.
- **Connected components under-count touching nuclei.** CC = **250**; watershed = **288** (`watershed_minus_cc` = **38**). Talk counted **26** on a private PNG (not bundled); this public sample is denser.
- **Measure on raw, segment on processed.** `regionprops_table` on the RAW field: **288** rows, mean area **104.024** px, median area **90.0**, mean equivalent diameter **11.363**, mean intensity **62.933**.
- **Filters on grayscale.** Salt-and-pepper (amount **0.08**) MAE **10.086** → median-filter MAE **0.903**. Gaussian std falls with σ (**17.92** → **13.527** → **8.045** at σ=1/3/8). Sobel mean magnitude **4.088**; DoG abs-mean **5.856**; large-σ Gaussian subtract abs-mean **9.84**; white top-hat mean **8.536**.

**Short Code Snippet (0.26 names; intensities on RAW)**:
```python
smooth = gaussian(gray, sigma=1.0, preserve_range=True)
mask = remove_small_objects(smooth > threshold_otsu(smooth), max_size=64)
dist = distance_transform_edt(mask)
peaks = peak_local_max(dist, min_distance=7, labels=mask, exclude_border=False)
markers = np.zeros(dist.shape, np.int32); markers[tuple(peaks.T)] = np.arange(1, len(peaks)+1)
labels = watershed(-dist, markers, mask=mask)
props = regionprops_table(labels, intensity_image=raw,  # RAW, not the smoothed image
                          properties=("area", "equivalent_diameter_area", "intensity_mean"))
```

**Bottom Takeaway**: *Otsu gives a binary mask; watershed on the distance transform is what turns that mask into a countable instance table.*

---

## Slide 2 — BBBC039v1 test split: instance F1 is not the same as a count

**Headline**: *On 5,720 held-out U2OS nuclei, watershed cuts count MAE from 27.1 to 8.24 and lifts object F1@0.5 from 0.7849 to 0.8766 — and still under-counts 46 / 50 fields.*

**Real Open-Source Data (not synthetic)**:
- **BBBC039v1** (Broad Bioimage Benchmark Collection, CC0, https://bbbc.broadinstitute.org/BBBC039): **200** Hoechst DNA fields, **520×696** 16-bit TIFF, U2OS nuclei. Official gist: `gt[:,:,0]` then `skimage.morphology.label`. Decoding all 200 masks = **23,615** nuclei.
- **Split:** `metadata/test.txt`, **50** held-out fields, **5,720** GT nuclei (per-image min **7** / median **118.5** / max **202**). Cached at `/workspace/pydata-hackathon/data/row24_bbbc039/`.
- **Variants:** connected components; Gaussian σ=**1.5** + Otsu + `max_size=64` + watershed (`min_distance=8`); white top-hat (`disk(15)`) then the same watershed. Object match = Hungarian assignment at IoU **0.5**.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| Check | Connected components | Watershed | White top-hat + WS |
|---|---|---|---|
| Count MAE / bias | **27.1** / **−27.1** | **8.24** / **−7.8** | **6.34** / **−4.9** |
| Micro F1 @ IoU 0.5 | **0.7849** (P **0.9068**, R **0.692**) | **0.8766** (P **0.9086**, R **0.8467**) | **0.8395** (P **0.8583**, R **0.8215**) |
| Pixel IoU / Dice | **0.8855** / **0.9391** | **0.8855** / **0.9391** (same binary) | **0.8286** / **0.9056** |
| Predicted / GT nuclei | **4,365** / **5,720** | **5,330** / **5,720** | **5,475** / **5,720** |
| MAE, low- vs high-touch | **16.48** vs **37.72** | **5.8** vs **10.68** | — |

- **Touching nuclei drive the error.** Mean touching fraction **0.3231** (median **0.3087**). Watershed |count error| correlates with touch fraction at Pearson **r = 0.7192**, and only **r = 0.1966** with raw density. CC |error| vs n_GT is **r = 0.8286**.
- **Where it fails.** Watershed over-segments **3** fields, under-segments **46**, exact count on **1**. Worst field `IXMtest_A12_s7_...`: GT **69** vs pred **20** (error **−49**) at touch fraction **0.8986**. Demo field `IXMtest_C23_s2_...`: GT **119**, CC **97**, WS **110**.
- **Count is not match.** White top-hat wins MAE (**6.34**) and loses instance F1 (**0.8395** vs **0.8766**) because the foreground itself drifts (pixel IoU **0.8286** vs **0.8855**).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/row24_skimage_segmentation.png` (4-panel: A. pipeline stages on one test field with GT cyan / WS orange outlines; B. predicted vs GT counts, CC vs watershed; C. object precision / recall / F1 by variant; D. watershed count error vs density, colored by touching fraction).
- Extra toy stages: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/level1_toy_pipeline.png`.

**What is real vs not reproduced**:
- Real: BBBC039v1 images + official mask gist, 50-image test split, `human_mitosis` sample, classical scikit-image / SciPy / pandas pipeline, object F1 at IoU 0.5, pixel IoU/Dice.
- Simulated (Level 1 only): salt-and-pepper noise added to `human_mitosis` to quantify the median filter.
- Not reproduced (and not claimed): the talk’s private nuclei PNG count of **26**; Cellpose / SAM GUI or Hugging Face (~**28** vs **26**, speaker-reported); napari / stackview.

**Bottom Takeaway**: *Watershed is the cheap way to split touching nuclei — evaluate instance F1 against GT, not just the count, and expect the classical pipeline to still miss the densest clumps.*
