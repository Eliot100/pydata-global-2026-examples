#!/usr/bin/env python3
"""Level 1 toy — scikit-image nuclei segmentation playbook.

Talk: Dr. Nisha Arora, “Images Are Data — A scikit-image Segmentation Playbook”
(PyData Global 2026). Reproduces the classical pipeline on the public
skimage.data.human_mitosis() grayscale field (the talk's 26-count PNG is not
bundled). Intensities are measured on the RAW image; segmentation runs on the
processed binary.

Run: OMP_NUM_THREADS=3 python level1_toy.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import color, data, filters, morphology, segmentation, util
from skimage.feature import peak_local_max
from skimage.measure import regionprops_table
from skimage.segmentation import watershed

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# scikit-image 0.26: remove_small_objects uses max_size (area <= max_size dropped).
# Older docs used min_size (strictly smaller). Footprint replaced selem.
MAX_SIZE = 64
GAUSS_SIGMA = 1.0
PEAK_MIN_DISTANCE = 7


def as_grayscale(img: np.ndarray) -> np.ndarray:
    """Read-path helper: drop RGBA alpha; never filter RGB channels independently."""
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[-1] == 3:
        arr = color.rgb2gray(arr)
        arr = (arr * 255.0).astype(np.float32)
    return np.asarray(arr, dtype=np.float32)


def connected_components(binary: np.ndarray) -> np.ndarray:
    return morphology.label(binary)


def watershed_from_distance(
    binary: np.ndarray, min_distance: int = PEAK_MIN_DISTANCE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(
        distance, min_distance=min_distance, labels=binary, exclude_border=False
    )
    markers = np.zeros(distance.shape, dtype=np.int32)
    if len(coords):
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = watershed(-distance, markers, mask=binary)
    return labels, distance, coords


def n_objects(lab: np.ndarray) -> int:
    return int(np.unique(lab[lab > 0]).size)


def main() -> None:
    t0 = time.perf_counter()
    raw_u8 = data.human_mitosis()
    raw = as_grayscale(raw_u8)
    assert raw.ndim == 2, "toy image must be 2-D grayscale"
    h, w = raw.shape

    # --- filters on grayscale (talk: median, Gaussian, Sobel, DoG, background, top-hat)
    rng = np.random.default_rng(24)
    noisy = util.random_noise(raw / 255.0, mode="s&p", amount=0.08, rng=rng)
    noisy_u8 = util.img_as_ubyte(noisy)
    median_restored = filters.median(noisy_u8, morphology.disk(2))
    mae_noisy = float(np.mean(np.abs(noisy_u8.astype(np.float32) - raw)))
    mae_median = float(np.mean(np.abs(median_restored.astype(np.float32) - raw)))

    gauss_s1 = filters.gaussian(raw, sigma=1.0, preserve_range=True)
    gauss_s3 = filters.gaussian(raw, sigma=3.0, preserve_range=True)
    gauss_s8 = filters.gaussian(raw, sigma=8.0, preserve_range=True)
    sobel_mag = filters.sobel(raw)
    dog = filters.difference_of_gaussians(raw, low_sigma=1.0, high_sigma=5.0)
    background = filters.gaussian(raw, sigma=12.0, preserve_range=True)
    bg_sub = raw - background
    tophat = morphology.white_tophat(raw, footprint=morphology.disk(15))
    blackhat = morphology.black_tophat(raw, footprint=morphology.disk(15))

    # --- morphology on an Otsu binary (erosion/dilation then opening/closing)
    otsu_raw = filters.threshold_otsu(raw)
    bin_raw = raw > otsu_raw
    foot = morphology.disk(3)
    # skimage 0.26 deprecates binary_* in favour of erosion/dilation/opening/closing.
    eroded = morphology.erosion(bin_raw, footprint=foot).astype(bool)
    dilated = morphology.dilation(bin_raw, footprint=foot).astype(bool)
    opened = morphology.opening(bin_raw, footprint=foot).astype(bool)
    closed = morphology.closing(bin_raw, footprint=foot).astype(bool)

    # --- talk pipeline: Gaussian -> Otsu -> remove_small_objects -> EDT -> peaks -> watershed
    smoothed = filters.gaussian(raw, sigma=GAUSS_SIGMA, preserve_range=True)
    otsu = float(filters.threshold_otsu(smoothed))
    binary = smoothed > otsu
    cleaned = morphology.remove_small_objects(binary, max_size=MAX_SIZE)
    cc_labels = connected_components(cleaned)
    ws_labels, distance, coords = watershed_from_distance(cleaned, PEAK_MIN_DISTANCE)
    n_cc = n_objects(cc_labels)
    n_ws = n_objects(ws_labels)
    n_peaks = int(len(coords))

    # Measure intensities on the RAW image; segment on the processed binary.
    props = regionprops_table(
        ws_labels,
        intensity_image=raw,
        properties=("label", "area", "equivalent_diameter_area", "intensity_mean"),
    )
    df = pd.DataFrame(props)
    assert len(df) == n_ws, "regionprops rows must match watershed object count"
    table_path = ART / "level1_regionprops.csv"
    df.to_csv(table_path, index=False)

    extra_split = int(n_ws - n_cc)

    runtime_s = time.perf_counter() - t0

    summary = {
        "image": "skimage.data.human_mitosis",
        "source": "pooch / scikit-image sample (512x512 uint8 fluorescence nuclei)",
        "shape": [int(h), int(w)],
        "dtype_raw": str(raw_u8.dtype),
        "pipeline": {
            "gaussian_sigma": GAUSS_SIGMA,
            "otsu_threshold": round(otsu, 4),
            "remove_small_objects_max_size": MAX_SIZE,
            "skimage_api_note": (
                "scikit-image 0.26 remove_small_objects(max_size=...) drops objects "
                "with area <= max_size; older min_size dropped strictly smaller objects. "
                "Morphology uses footprint= (not selem=)."
            ),
            "peak_local_max_min_distance": PEAK_MIN_DISTANCE,
            "n_peaks": n_peaks,
        },
        "n_connected_components": n_cc,
        "n_watershed": n_ws,
        "watershed_minus_cc": extra_split,
        "talk_count_on_their_png": 26,
        "talk_cellpose_count_reported": 28,
        "talk_png_reproduced": False,
        "regionprops": {
            "n_rows": int(len(df)),
            "area_mean": round(float(df["area"].mean()), 3),
            "area_median": round(float(df["area"].median()), 3),
            "equivalent_diameter_mean": round(
                float(df["equivalent_diameter_area"].mean()), 3
            ),
            "intensity_mean_of_means": round(float(df["intensity_mean"].mean()), 3),
            "intensity_measured_on": "raw_image",
            "csv": str(table_path.name),
        },
        "filters": {
            "salt_pepper_amount": 0.08,
            "mae_salt_pepper_vs_raw": round(mae_noisy, 3),
            "mae_median_restored_vs_raw": round(mae_median, 3),
            "median_mae_reduction": round(mae_noisy - mae_median, 3),
            "gaussian_std_sigma1": round(float(np.std(gauss_s1)), 3),
            "gaussian_std_sigma3": round(float(np.std(gauss_s3)), 3),
            "gaussian_std_sigma8": round(float(np.std(gauss_s8)), 3),
            "sobel_mean_magnitude": round(float(np.mean(sobel_mag)), 3),
            "dog_abs_mean": round(float(np.mean(np.abs(dog))), 3),
            "bg_subtract_abs_mean": round(float(np.mean(np.abs(bg_sub))), 3),
            "white_tophat_mean": round(float(np.mean(tophat)), 3),
            "black_tophat_mean": round(float(np.mean(blackhat)), 3),
        },
        "morphology_foreground_fraction": {
            "otsu": round(float(bin_raw.mean()), 4),
            "erosion_disk3": round(float(eroded.mean()), 4),
            "dilation_disk3": round(float(dilated.mean()), 4),
            "opening_disk3": round(float(opened.mean()), 4),
            "closing_disk3": round(float(closed.mean()), 4),
        },
        "runtime_s": round(runtime_s, 3),
    }

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")

    # Extra toy figure: pipeline stages + CC vs watershed on a crop of touching nuclei.
    _save_toy_figure(
        raw, cleaned, distance, cc_labels, ws_labels, n_cc, n_ws, ART / "level1_toy_pipeline.png"
    )

    assert n_ws > 0 and n_cc > 0
    assert n_ws >= n_cc, "watershed should split touching nuclei that CC merges"
    assert mae_median < mae_noisy
    assert out.is_file() and (ART / "level1_toy_pipeline.png").is_file()

    print("=== Level 1 toy summary ===")
    print(f"image            : human_mitosis {h}x{w}")
    print(f"Otsu threshold   : {otsu:.2f}")
    print(f"connected components : {n_cc}")
    print(f"watershed objects    : {n_ws}  (+{extra_split} splits vs CC)")
    print(f"regionprops rows     : {len(df)}  mean area={df['area'].mean():.1f}px")
    print(f"median vs salt-pepper MAE: {mae_noisy:.1f} -> {mae_median:.1f}")
    print(f"wrote {out}  runtime={runtime_s:.2f}s")
    print(
        "Note: talk counted 26 nuclei on a private PNG; Cellpose/SAM ~28 was "
        "speaker-reported and is not reproduced here."
    )


def _save_toy_figure(
    raw, cleaned, distance, cc_labels, ws_labels, n_cc, n_ws, path: Path
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.4), dpi=150)
    ax = axes.ravel()
    ax[0].imshow(raw, cmap="gray")
    ax[0].set_title("A. Raw grayscale (human_mitosis)")
    ax[1].imshow(cleaned, cmap="gray")
    ax[1].set_title("B. Gaussian + Otsu + remove_small_objects")
    ax[2].imshow(distance, cmap="gray")
    ax[2].set_title("C. Euclidean distance transform")

    overlay = np.stack([raw / max(raw.max(), 1), raw / max(raw.max(), 1), raw / max(raw.max(), 1)], -1)
    overlay = np.clip(overlay, 0, 1)
    cc_b = segmentation.find_boundaries(cc_labels, mode="outer")
    ws_b = segmentation.find_boundaries(ws_labels, mode="outer")
    overlay[cc_b] = (0.0, 0.55, 0.90)
    overlay[ws_b] = (0.90, 0.45, 0.0)
    both = cc_b & ws_b
    overlay[both] = (0.85, 0.15, 0.70)
    ax[3].imshow(overlay)
    ax[3].set_title(f"D. Outlines  CC={n_cc} (cyan)  watershed={n_ws} (orange)")

    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)

    fig.suptitle(
        "Level 1 — classical nuclei pipeline (scikit-image 0.26)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    main()
