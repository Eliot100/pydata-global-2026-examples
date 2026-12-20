#!/usr/bin/env python3
"""Level 2 — classical nuclei segmentation on BBBC039v1 held-out test fields.

Talk: Dr. Nisha Arora, “Images Are Data — A scikit-image Segmentation Playbook”
(PyData Global 2026).

Real data: Broad Bioimage Benchmark Collection BBBC039v1 (CC0) — 200 U2OS
Hoechst DNA fields (520x696, 16-bit TIFF) with instance masks. Official gist:
load PNG, keep channel 0, then skimage.morphology.label. Decoding all 200
masks yields 23,615 nuclei. Evaluation is on the 50-image test split.

Cellpose / SAM is not installed and is not run; the talk's ~28 vs 26 comparison
is speaker-reported.

Run: OMP_NUM_THREADS=3 python level2_deep_dive.py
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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage import filters, morphology, segmentation
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
import imageio.v3 as iio

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row24_bbbc039")
IMAGES = DATA / "images"
MASKS = DATA / "masks"
TEST_LIST = DATA / "metadata" / "test.txt"

IOU_MATCH = 0.5
GAUSS_SIGMA = 1.5
MAX_SIZE = 64
TOPHAT_RADIUS = 15
CHART = ART / "row24_skimage_segmentation.png"

VARIANTS = (
    "connected_components",
    "watershed",
    "tophat_watershed",
)
VARIANT_LABELS = {
    "connected_components": "Connected components",
    "watershed": "Watershed (min-dist 8)",
    "tophat_watershed": "White top-hat + watershed",
}
VARIANT_COLORS = {
    "connected_components": "#0072B2",
    "watershed": "#E69F00",
    "tophat_watershed": "#009E73",
}


def decode_gt(path: Path) -> np.ndarray:
    """Official BBBC039 gist: channel 0 only, then connected-component label."""
    gt = iio.imread(path)
    if gt.ndim == 3:
        gt = gt[:, :, 0]
    return morphology.label(gt)


def n_objects(lab: np.ndarray) -> int:
    return int(np.unique(lab[lab > 0]).size)


def count_touching(gt: np.ndarray) -> int:
    """Count GT instances that share a 4-connected border with another instance."""
    if gt.max() == 0:
        return 0
    touching: set[int] = set()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.roll(gt, (dy, dx), axis=(0, 1))
        mask = (gt > 0) & (shifted > 0) & (gt != shifted)
        if mask.any():
            touching.update(np.unique(gt[mask]).tolist())
    return len(touching)


def segment(img: np.ndarray, variant: str) -> np.ndarray:
    """Talk pipeline, plus two variants (no watershed; white top-hat first)."""
    img_f = img.astype(np.float32)
    min_distance = 8
    if variant == "tophat_watershed":
        img_f = morphology.white_tophat(img_f, footprint=morphology.disk(TOPHAT_RADIUS))
    smoothed = filters.gaussian(img_f, sigma=GAUSS_SIGMA, preserve_range=True)
    thresh = filters.threshold_otsu(smoothed)
    binary = smoothed > thresh
    binary = morphology.remove_small_objects(binary, max_size=MAX_SIZE)
    if variant == "connected_components":
        return morphology.label(binary)
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(
        distance, min_distance=min_distance, labels=binary, exclude_border=False
    )
    markers = np.zeros(distance.shape, dtype=np.int32)
    if len(coords) == 0:
        return markers
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    return watershed(-distance, markers, mask=binary)


def pairwise_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    n_pred = int(pred.max())
    n_gt = int(gt.max())
    if n_pred == 0 or n_gt == 0:
        return np.zeros((n_pred, n_gt), dtype=np.float64)
    p = pred.ravel()
    g = gt.ravel()
    both = (p > 0) & (g > 0)
    inter = np.zeros((n_pred + 1, n_gt + 1), dtype=np.int64)
    np.add.at(inter, (p[both], g[both]), 1)
    pred_area = np.bincount(p, minlength=n_pred + 1)[1:]
    gt_area = np.bincount(g, minlength=n_gt + 1)[1:]
    inter = inter[1:, 1:]
    union = pred_area[:, None] + gt_area[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


def match_at_iou(pred: np.ndarray, gt: np.ndarray, thr: float = IOU_MATCH) -> dict:
    iou = pairwise_iou(pred, gt)
    n_pred, n_gt = int(pred.max()), int(gt.max())
    if n_pred == 0 or n_gt == 0:
        tp = 0
    else:
        ri, ci = linear_sum_assignment(1.0 - iou)
        tp = int((iou[ri, ci] >= thr).sum())
    fp = n_pred - tp
    fn = n_gt - tp
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gt if n_gt else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "n_pred": n_pred,
        "n_gt": n_gt,
    }


def pixel_iou_dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pb = pred > 0
    gb = gt > 0
    inter = np.logical_and(pb, gb).sum()
    union = np.logical_or(pb, gb).sum()
    iou = float(inter / union) if union else 0.0
    denom = float(pb.sum() + gb.sum())
    dice = float(2 * inter / denom) if denom else 0.0
    return iou, dice


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def count_all_masks() -> int:
    total = 0
    for p in sorted(MASKS.glob("IXMtest_*.png")):
        total += n_objects(decode_gt(p))
    return total


def main() -> None:
    t0 = time.perf_counter()
    test_names = [ln.strip() for ln in TEST_LIST.read_text().splitlines() if ln.strip()]
    assert len(test_names) == 50, f"expected 50 test images, got {len(test_names)}"

    rows: list[dict] = []
    stage_cache: dict | None = None
    example_name = test_names[0]

    for i, name in enumerate(test_names):
        stem = Path(name).stem
        img = iio.imread(IMAGES / f"{stem}.tif")
        gt = decode_gt(MASKS / name)
        n_gt = n_objects(gt)
        n_touch = count_touching(gt)
        touch_frac = n_touch / n_gt if n_gt else 0.0
        area_px = int(img.shape[0] * img.shape[1])
        density = n_gt / area_px * 1e4  # nuclei per 10k pixels

        preds: dict[str, np.ndarray] = {}
        for var in VARIANTS:
            pred = segment(img, var)
            preds[var] = pred
            m = match_at_iou(pred, gt)
            pix_iou, pix_dice = pixel_iou_dice(pred, gt)
            n_pred = m["n_pred"]
            rows.append(
                {
                    "image": stem,
                    "variant": var,
                    "n_gt": n_gt,
                    "n_pred": n_pred,
                    "count_error": n_pred - n_gt,
                    "abs_count_error": abs(n_pred - n_gt),
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "pixel_iou": pix_iou,
                    "pixel_dice": pix_dice,
                    "n_touching": n_touch,
                    "touch_frac": touch_frac,
                    "density_per_10kpx": density,
                }
            )

        # Cache a moderately dense field for the stage panel (first image near median later).
        if i == 0:
            example_name = stem
            img_f = img.astype(np.float32)
            smoothed = filters.gaussian(img_f, sigma=GAUSS_SIGMA, preserve_range=True)
            thresh = filters.threshold_otsu(smoothed)
            binary = morphology.remove_small_objects(smoothed > thresh, max_size=MAX_SIZE)
            distance = ndi.distance_transform_edt(binary)
            stage_cache = {
                "name": stem,
                "img": img,
                "gt": gt,
                "binary": binary,
                "distance": distance,
                "pred_ws": preds["watershed"],
                "pred_cc": preds["connected_components"],
                "n_gt": n_gt,
            }
        print(f"  [{i+1:02d}/50] {stem[-12:]}  GT={n_gt}  WS={n_objects(preds['watershed'])}", flush=True)

    df = pd.DataFrame(rows)
    assert len(df) == 50 * len(VARIANTS)

    # Prefer a demo field close to median GT count for readable outlines.
    ws_df = df[df["variant"] == "watershed"]
    median_gt = float(ws_df["n_gt"].median())
    demo_stem = str(ws_df.iloc[(ws_df["n_gt"] - median_gt).abs().argsort().iloc[0]]["image"])
    demo_img = iio.imread(IMAGES / f"{demo_stem}.tif")
    demo_gt = decode_gt(MASKS / f"{demo_stem}.png")
    demo_pred = segment(demo_img, "watershed")
    demo_cc = segment(demo_img, "connected_components")
    img_f = demo_img.astype(np.float32)
    smoothed = filters.gaussian(img_f, sigma=GAUSS_SIGMA, preserve_range=True)
    thresh = filters.threshold_otsu(smoothed)
    demo_binary = morphology.remove_small_objects(smoothed > thresh, max_size=MAX_SIZE)
    demo_distance = ndi.distance_transform_edt(demo_binary)
    stage_cache = {
        "name": demo_stem,
        "img": demo_img,
        "gt": demo_gt,
        "binary": demo_binary,
        "distance": demo_distance,
        "pred_ws": demo_pred,
        "pred_cc": demo_cc,
        "n_gt": n_objects(demo_gt),
    }

    variant_metrics: dict[str, dict] = {}
    for var in VARIANTS:
        sub = df[df["variant"] == var]
        tp, fp, fn = int(sub["tp"].sum()), int(sub["fp"].sum()), int(sub["fn"].sum())
        micro_p = tp / (tp + fp) if (tp + fp) else 0.0
        micro_r = tp / (tp + fn) if (tp + fn) else 0.0
        micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0
        variant_metrics[var] = {
            "n_images": 50,
            "n_pred_total": int(sub["n_pred"].sum()),
            "n_gt_total": int(sub["n_gt"].sum()),
            "mae_count": round(float(sub["abs_count_error"].mean()), 4),
            "bias_count": round(float(sub["count_error"].mean()), 4),
            "median_abs_count_error": round(float(sub["abs_count_error"].median()), 4),
            "mean_per_image_f1": round(float(sub["f1"].mean()), 4),
            "mean_per_image_precision": round(float(sub["precision"].mean()), 4),
            "mean_per_image_recall": round(float(sub["recall"].mean()), 4),
            "micro_tp": tp,
            "micro_fp": fp,
            "micro_fn": fn,
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "micro_f1_iou05": round(micro_f1, 4),
            "mean_pixel_iou": round(float(sub["pixel_iou"].mean()), 4),
            "mean_pixel_dice": round(float(sub["pixel_dice"].mean()), 4),
            "pearson_abs_err_vs_n_gt": round(
                pearson(sub["n_gt"].to_numpy(), sub["abs_count_error"].to_numpy()), 4
            ),
            "pearson_abs_err_vs_touch_frac": round(
                pearson(sub["touch_frac"].to_numpy(), sub["abs_count_error"].to_numpy()), 4
            ),
            "pearson_count_error_vs_touch_frac": round(
                pearson(sub["touch_frac"].to_numpy(), sub["count_error"].to_numpy()), 4
            ),
        }

    n_gt_test = int(ws_df["n_gt"].sum())
    n_gt_all = count_all_masks()
    assert n_gt_all == 23615, f"expected 23615 nuclei over 200 masks, got {n_gt_all}"

    # Split test images into high/low touching to show where CC fails.
    touch_median = float(ws_df["touch_frac"].median())
    high_touch = ws_df[ws_df["touch_frac"] >= touch_median]
    low_touch = ws_df[ws_df["touch_frac"] < touch_median]
    cc_df = df[df["variant"] == "connected_components"]
    cc_high = cc_df[cc_df["touch_frac"] >= touch_median]
    cc_low = cc_df[cc_df["touch_frac"] < touch_median]

    overseg = int((ws_df["count_error"] > 0).sum())
    underseg = int((ws_df["count_error"] < 0).sum())
    exact = int((ws_df["count_error"] == 0).sum())

    runtime_s = time.perf_counter() - t0

    metrics = {
        "dataset": "BBBC039v1",
        "license": "CC0",
        "url": "https://bbbc.broadinstitute.org/BBBC039",
        "split": "metadata/test.txt (50 held-out fields)",
        "n_test_images": 50,
        "image_shape": [520, 696],
        "bit_depth": 16,
        "n_gt_nuclei_test": n_gt_test,
        "n_gt_nuclei_all_200": n_gt_all,
        "mask_decode": "png[:,:,0] then skimage.morphology.label (official gist)",
        "iou_match_threshold": IOU_MATCH,
        "pipeline": {
            "gaussian_sigma": GAUSS_SIGMA,
            "remove_small_objects_max_size": MAX_SIZE,
            "peak_min_distance": 8,
            "white_tophat_disk_radius": TOPHAT_RADIUS,
            "skimage_version_api": "0.26 max_size / footprint",
        },
        "variants": variant_metrics,
        "watershed_over_under": {
            "n_oversegmented_images": overseg,
            "n_undersegmented_images": underseg,
            "n_exact_count": exact,
        },
        "touching": {
            "median_touch_frac": round(touch_median, 4),
            "mean_touch_frac": round(float(ws_df["touch_frac"].mean()), 4),
            "mean_n_touching": round(float(ws_df["n_touching"].mean()), 3),
            "cc_mae_low_touch": round(float(cc_low["abs_count_error"].mean()), 4),
            "cc_mae_high_touch": round(float(cc_high["abs_count_error"].mean()), 4),
            "ws_mae_low_touch": round(float(low_touch["abs_count_error"].mean()), 4),
            "ws_mae_high_touch": round(float(high_touch["abs_count_error"].mean()), 4),
            "cc_mean_count_error_high_touch": round(float(cc_high["count_error"].mean()), 4),
            "ws_mean_count_error_high_touch": round(float(high_touch["count_error"].mean()), 4),
        },
        "gt_count_stats": {
            "min": int(ws_df["n_gt"].min()),
            "median": round(float(ws_df["n_gt"].median()), 1),
            "mean": round(float(ws_df["n_gt"].mean()), 3),
            "max": int(ws_df["n_gt"].max()),
        },
        "example_image": stage_cache["name"],
        "example_n_gt": int(stage_cache["n_gt"]),
        "example_n_ws": n_objects(stage_cache["pred_ws"]),
        "example_n_cc": n_objects(stage_cache["pred_cc"]),
        "worst_watershed_field": {
            "image": str(ws_df.loc[ws_df["abs_count_error"].idxmax(), "image"]),
            "n_gt": int(ws_df.loc[ws_df["abs_count_error"].idxmax(), "n_gt"]),
            "n_pred": int(ws_df.loc[ws_df["abs_count_error"].idxmax(), "n_pred"]),
            "count_error": int(ws_df.loc[ws_df["abs_count_error"].idxmax(), "count_error"]),
            "touch_frac": round(
                float(ws_df.loc[ws_df["abs_count_error"].idxmax(), "touch_frac"]), 4
            ),
        },
        "cellpose_sam": {
            "reproduced": False,
            "talk_reported": "Cellpose/SAM counted ~28 vs classical 26 on the speaker PNG",
        },
        "chart": CHART.name,
        "runtime_s": round(runtime_s, 3),
    }

    metrics_path = ART / "level2_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    df.to_csv(ART / "level2_per_image.csv", index=False)

    _save_chart(df, stage_cache, metrics, CHART)

    ws_m = variant_metrics["watershed"]
    cc_m = variant_metrics["connected_components"]
    th_m = variant_metrics["tophat_watershed"]
    assert 0.0 <= ws_m["micro_f1_iou05"] <= 1.0
    assert CHART.is_file() and CHART.stat().st_size > 10_000
    assert n_gt_test > 0

    print("=== Level 2 BBBC039 test (n=50) ===")
    print(f"GT nuclei test={n_gt_test}  all-200={n_gt_all}")
    print(
        f"CC     MAE={cc_m['mae_count']:.2f}  bias={cc_m['bias_count']:.2f}  "
        f"F1@0.5={cc_m['micro_f1_iou05']:.3f}  pixIoU={cc_m['mean_pixel_iou']:.3f}"
    )
    print(
        f"WS     MAE={ws_m['mae_count']:.2f}  bias={ws_m['bias_count']:.2f}  "
        f"F1@0.5={ws_m['micro_f1_iou05']:.3f}  pixIoU={ws_m['mean_pixel_iou']:.3f}"
    )
    print(
        f"TopHat MAE={th_m['mae_count']:.2f}  bias={th_m['bias_count']:.2f}  "
        f"F1@0.5={th_m['micro_f1_iou05']:.3f}  pixIoU={th_m['mean_pixel_iou']:.3f}"
    )
    print(
        f"CC MAE low-touch={metrics['touching']['cc_mae_low_touch']:.2f}  "
        f"high-touch={metrics['touching']['cc_mae_high_touch']:.2f}"
    )
    print(f"WS over/under/exact images: {overseg}/{underseg}/{exact}")
    print(f"chart {CHART}  runtime={runtime_s:.2f}s")
    print("Cellpose/SAM not reproduced (not installed; talk ~28 vs 26 is speaker-reported).")


def _norm01(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99.5))
    if hi <= lo:
        hi = float(a.max()) + 1e-6
        lo = float(a.min())
    return np.clip((a - lo) / (hi - lo), 0, 1)


def _thick_boundary(lab: np.ndarray) -> np.ndarray:
    b = segmentation.find_boundaries(lab, mode="outer")
    return morphology.dilation(b, footprint=morphology.disk(1))


def _overlay_outlines(img: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    gray = np.clip(_norm01(img) * 1.2, 0, 1)
    rgb = np.stack([gray, gray, gray], axis=-1)
    gt_b = _thick_boundary(gt)
    pr_b = _thick_boundary(pred)
    rgb[gt_b] = (0.10, 0.82, 1.00)
    rgb[pr_b] = (1.00, 0.45, 0.05)
    rgb[gt_b & pr_b] = (1.00, 0.20, 0.85)
    return rgb


def _save_chart(df: pd.DataFrame, stage: dict, metrics: dict, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )

    fig = plt.figure(figsize=(14.8, 11.4), dpi=150)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        wspace=0.26,
        hspace=0.42,
        left=0.055,
        right=0.97,
        top=0.88,
        bottom=0.07,
    )

    # ---- Panel A: pipeline stages (nested 2x2) ----
    gs_a = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0], wspace=0.08, hspace=0.22)
    ax_raw = fig.add_subplot(gs_a[0, 0])
    ax_bin = fig.add_subplot(gs_a[0, 1])
    ax_dist = fig.add_subplot(gs_a[1, 0])
    ax_ovl = fig.add_subplot(gs_a[1, 1])

    ax_raw.imshow(_norm01(stage["img"]), cmap="gray")
    ax_raw.set_title("Raw Hoechst", fontsize=10, pad=4)
    ax_bin.imshow(stage["binary"], cmap="gray")
    ax_bin.set_title("Otsu + debris drop", fontsize=10, pad=4)
    ax_dist.imshow(_norm01(stage["distance"]), cmap="gray")
    ax_dist.set_title("Distance transform", fontsize=10, pad=4)
    ax_ovl.imshow(_overlay_outlines(stage["img"], stage["gt"], stage["pred_ws"]))
    ax_ovl.set_title(
        f"GT cyan / WS orange  (GT={stage['n_gt']})",
        fontsize=10,
        pad=4,
    )
    for a in (ax_raw, ax_bin, ax_dist, ax_ovl):
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    pos_a = gs[0, 0].get_position(fig)
    fig.text(
        pos_a.x0 + pos_a.width / 2,
        pos_a.y1 + 0.018,
        "A. Pipeline stages on one BBBC039 test field",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        transform=fig.transFigure,
    )

    # ---- Panel B: predicted vs GT counts ----
    ax_b = fig.add_subplot(gs[0, 1])
    ws = df[df["variant"] == "watershed"]
    cc = df[df["variant"] == "connected_components"]
    ax_b.scatter(
        cc["n_gt"],
        cc["n_pred"],
        s=36,
        c=VARIANT_COLORS["connected_components"],
        alpha=0.88,
        edgecolors="white",
        linewidths=0.4,
        label="Connected components",
        zorder=3,
    )
    ax_b.scatter(
        ws["n_gt"],
        ws["n_pred"],
        s=36,
        c=VARIANT_COLORS["watershed"],
        marker="s",
        alpha=0.88,
        edgecolors="white",
        linewidths=0.4,
        label="Watershed",
        zorder=4,
    )
    lo = 0
    hi = int(max(df["n_gt"].max(), df["n_pred"].max()) * 1.08)
    ax_b.plot([lo, hi], [lo, hi], color="#333333", ls="--", lw=1.0, label="Identity", zorder=2)
    ax_b.set_xlim(lo, hi)
    ax_b.set_ylim(lo, hi)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel("Ground-truth nucleus count")
    ax_b.set_ylabel("Predicted count")
    ax_b.set_title("B. Predicted vs GT counts (50 test fields)", pad=10)
    ax_b.legend(frameon=False, loc="upper left")
    ax_b.grid(True, alpha=0.25, lw=0.6)
    cc_mae = metrics["variants"]["connected_components"]["mae_count"]
    ws_mae = metrics["variants"]["watershed"]["mae_count"]
    ax_b.text(
        0.97,
        0.03,
        f"MAE  CC={cc_mae:.1f}   WS={ws_mae:.1f}",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # ---- Panel C: object F1 / P / R by variant ----
    ax_c = fig.add_subplot(gs[1, 0])
    x = np.arange(len(VARIANTS))
    width = 0.24
    prec = [metrics["variants"][v]["micro_precision"] for v in VARIANTS]
    rec = [metrics["variants"][v]["micro_recall"] for v in VARIANTS]
    f1 = [metrics["variants"][v]["micro_f1_iou05"] for v in VARIANTS]
    bars_p = ax_c.bar(x - width, prec, width, color="#56B4E9", label="Precision", zorder=3)
    bars_r = ax_c.bar(x, rec, width, color="#CC79A7", label="Recall", zorder=3)
    bars_f = ax_c.bar(x + width, f1, width, color="#E69F00", label="F1 (IoU 0.5)", zorder=3)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(
        ["Connected\ncomponents", "Watershed", "White top-hat\n+ watershed"],
        fontsize=9,
    )
    ax_c.set_ylim(0.0, 1.18)
    ax_c.set_ylabel("Micro-averaged score")
    ax_c.set_title("C. Object-level match at IoU 0.5", pad=8)
    ax_c.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax_c.grid(True, axis="y", alpha=0.25, lw=0.6)
    for bars in (bars_p, bars_r, bars_f):
        for b in bars:
            h = b.get_height()
            ax_c.text(
                b.get_x() + b.get_width() / 2,
                h + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    # ---- Panel D: count error vs density, colored by touching fraction ----
    ax_d = fig.add_subplot(gs[1, 1])
    sc = ax_d.scatter(
        ws["density_per_10kpx"],
        ws["count_error"],
        c=ws["touch_frac"],
        cmap="viridis",
        s=46,
        edgecolors="#222222",
        linewidths=0.35,
        zorder=3,
    )
    ax_d.axhline(0.0, color="#333333", lw=1.0, ls="--", zorder=2)
    ax_d.set_xlabel("Nucleus density (count per 10,000 pixels)")
    ax_d.set_ylabel("Count error  (predicted − GT)")
    ax_d.set_title("D. Watershed count error vs density", pad=10)
    ax_d.grid(True, alpha=0.25, lw=0.6)
    cbar = fig.colorbar(sc, ax=ax_d, fraction=0.046, pad=0.04)
    cbar.set_label("Touching-nuclei fraction", fontsize=9)
    cbar.ax.tick_params(labelsize=9)
    r_den = metrics["variants"]["watershed"]["pearson_abs_err_vs_n_gt"]
    r_tch = metrics["variants"]["watershed"]["pearson_abs_err_vs_touch_frac"]
    ax_d.text(
        0.98,
        0.04,
        f"Pearson |err| vs n_GT  r = {r_den:.2f}\nPearson |err| vs touch  r = {r_tch:.2f}",
        transform=ax_d.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.94),
    )
    # Call out the worst under-count (classical pipeline collapse on a clump).
    worst = ws.loc[ws["count_error"].idxmin()]
    ax_d.annotate(
        f"worst field: GT {int(worst['n_gt'])} vs pred {int(worst['n_pred'])}",
        xy=(float(worst["density_per_10kpx"]), float(worst["count_error"])),
        xytext=(2.55, -36.0),
        textcoords="data",
        fontsize=9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc"),
    )

    n_gt_test = metrics["n_gt_nuclei_test"]
    fig.suptitle(
        f"BBBC039v1 test split  —  classical scikit-image nuclei playbook  "
        f"(50 fields, {n_gt_test} GT nuclei)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


if __name__ == "__main__":
    main()
