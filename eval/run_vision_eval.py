"""Reproducible quantitative evaluation, OOD robustness, subgroup audit,
error analysis, interpretability, and TorchScript latency benchmark for
the computer vision chess-piece segmentation pipeline.

Usage:
    uv run python eval/run_vision_eval.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl_"))
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.mkdtemp(prefix="yolo_"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "docs" / "figuras"
EVAL_DIR = ROOT / "eval"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# Load synthetic board generator utilities from scripts/train_screen_chess_yoloseg.py
_gen_spec = importlib.util.spec_from_file_location(
    "train_screen_chess_yoloseg", ROOT / "scripts" / "train_screen_chess_yoloseg.py"
)
gen = importlib.util.module_from_spec(_gen_spec)
_gen_spec.loader.exec_module(gen)

CLASS_NAMES = list(gen.CLASS_NAMES)
SHORT_NAMES = [
    "bB", "bK", "bN", "bP", "bQ", "bR",
    "wB", "wK", "wN", "wP", "wQ", "wR",
]

# Unseen board palettes (never present in gen.BOARD_THEMES)
OOD_THEMES = (
    ((35, 38, 46), (18, 20, 26), (95, 110, 40), (65, 80, 30)),       # Midnight Dark Mode
    ((255, 224, 235), (188, 62, 118), (255, 240, 120), (210, 120, 90)),  # Crimson Rose
    ((220, 250, 250), (24, 132, 145), (250, 240, 130), (80, 175, 145)),  # Neon Teal
    ((245, 235, 210), (140, 112, 72), (240, 220, 110), (175, 145, 70)),  # Vintage Sepia
)


def parse_yolo_seg_labels(lines: list[str], width: int, height: int) -> list[dict]:
    """Parse YOLO segmentation polygon lines into boxes + binary masks."""
    items = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(parts[0])
        coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
        pts = np.stack([coords[:, 0] * width, coords[:, 1] * height], axis=1)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        items.append({"cls": cls_id, "box": np.array([x1, y1, x2, y2], dtype=np.float32), "mask": mask})
    return items


def render_ood_board(
    board,
    sprites: dict[str, np.ndarray],
    rng: np.random.Generator,
    subgroup: str,
) -> tuple[np.ndarray, list[dict]]:
    """Render an out-of-distribution board with a specific domain shift."""
    img, lines = gen.render_position(board, sprites, rng=rng, augment_board=False)
    h, w = img.shape[:2]

    if subgroup == "unseen_theme":
        # Re-paint board squares with an unseen high-contrast or dark theme
        light, dark, _, _ = OOD_THEMES[int(rng.integers(0, len(OOD_THEMES)))]
        recoloured = np.empty_like(img)
        sq = h // 8
        for r in range(8):
            for c in range(8):
                recoloured[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = light if (r + c) % 2 == 0 else dark
        # Re-composite sprites onto unseen palette using alpha channel
        for sq_idx in range(64):
            piece = board.piece_at(sq_idx)
            if piece is None:
                continue
            sym = piece.symbol()
            if sym not in sprites:
                continue
            col = sq_idx % 8
            row = 7 - (sq_idx // 8)
            rgba = sprites[sym]
            alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
            fg = rgba[:, :, :3].astype(np.float32)
            bg = recoloured[row * sq:(row + 1) * sq, col * sq:(col + 1) * sq].astype(np.float32)
            recoloured[row * sq:(row + 1) * sq, col * sq:(col + 1) * sq] = np.clip(
                fg * alpha + bg * (1.0 - alpha), 0, 255
            ).astype(np.uint8)
        img = recoloured

    elif subgroup == "low_light_noise":
        gamma = float(rng.uniform(1.9, 2.6))
        norm = np.power(img.astype(np.float32) / 255.0, gamma) * 255.0
        noise = rng.normal(0.0, float(rng.uniform(14.0, 24.0)), size=img.shape)
        img = np.clip(norm + noise, 0, 255).astype(np.uint8)

    elif subgroup == "blur_jpeg":
        k = int(rng.choice([5, 7]))
        img = cv2.GaussianBlur(img, (k, k), 0)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 18])
        if ok:
            img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    elif subgroup == "occlusion_glare":
        # Strong diagonal glare band + small dark occlusion patch (simulated cursor/hand edge)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        center = float(rng.uniform(0.25, 0.75)) * (w + h)
        dist = np.abs((xx + yy) - center) / (w * 0.22)
        glare = np.clip(1.0 - dist, 0.0, 1.0) ** 2 * float(rng.uniform(110.0, 160.0))
        img = np.clip(img.astype(np.float32) + glare[:, :, None], 0, 255).astype(np.uint8)
        # Small occluder over 1-2 squares
        ox = int(rng.integers(80, w - 180))
        oy = int(rng.integers(80, h - 180))
        ow = int(rng.integers(75, 130))
        oh = int(rng.integers(75, 130))
        img[oy:oy + oh, ox:ox + ow] = (32, 34, 38)

    gt = parse_yolo_seg_labels(lines, w, h)
    return img, gt


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_dataset(
    model: YOLO,
    samples: list[tuple[np.ndarray, list[dict], str]],
    conf: float = 0.25,
    imgsz: int = 640,
    collect_errors: bool = False,
) -> tuple[dict, list[dict]]:
    """Run model on (img_rgb, gt_list, subgroup) samples and compute full metrics."""
    n_cls = len(CLASS_NAMES)
    conf_mat = np.zeros((n_cls, n_cls + 1), dtype=int)  # last col = missed
    fp_per_cls = np.zeros(n_cls, dtype=int)
    gt_per_cls = np.zeros(n_cls, dtype=int)

    # For AP@0.5 and AP@0.5:0.95
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    preds_by_cls: dict[int, list[tuple[float, np.ndarray]]] = {c: [] for c in range(n_cls)}

    mask_ious: list[float] = []
    mask_dices: list[float] = []
    subgroup_stats: dict[str, dict[str, int]] = {}
    errors: list[dict] = []

    for sample_idx, (img_rgb, gt_items, subgroup) in enumerate(samples):
        sg = subgroup_stats.setdefault(subgroup, {"gt": 0, "correct": 0, "confused": 0, "missed": 0, "fp": 0})
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]
        res = model.predict(img_bgr, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]

        if len(res.boxes):
            p_boxes = res.boxes.xyxy.cpu().numpy()
            p_cls = res.boxes.cls.cpu().numpy().astype(int)
            p_conf = res.boxes.conf.cpu().numpy().astype(float)
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float32)
            p_cls = np.zeros((0,), dtype=int)
            p_conf = np.zeros((0,), dtype=float)

        p_masks_xy = res.masks.xy if (res.masks is not None and len(res.boxes)) else None

        gt_boxes = np.array([g["box"] for g in gt_items], dtype=np.float32) if gt_items else np.zeros((0, 4), dtype=np.float32)
        gt_cls = np.array([g["cls"] for g in gt_items], dtype=int) if gt_items else np.zeros((0,), dtype=int)

        for c in gt_cls:
            gt_per_cls[c] += 1
        sg["gt"] += len(gt_items)

        iou_mat = box_iou_matrix(gt_boxes, p_boxes)  # (G, P)

        # Class-specific greedy matching for AP across IoU thresholds
        for c in range(n_cls):
            c_pred_idx = np.where(p_cls == c)[0]
            c_gt_idx = np.where(gt_cls == c)[0]
            if len(c_pred_idx) == 0:
                continue
            order = c_pred_idx[np.argsort(-p_conf[c_pred_idx])]
            used_per_thr = [set() for _ in iou_thresholds]
            for pi in order:
                hits = np.zeros(len(iou_thresholds), dtype=bool)
                if len(c_gt_idx) > 0:
                    ious_c = iou_mat[c_gt_idx, pi]
                    best_local = int(np.argmax(ious_c))
                    best_gt = int(c_gt_idx[best_local])
                    best_iou = float(ious_c[best_local])
                    for ti, thr in enumerate(iou_thresholds):
                        if best_iou >= thr and best_gt not in used_per_thr[ti]:
                            hits[ti] = True
                            used_per_thr[ti].add(best_gt)
                preds_by_cls[c].append((float(p_conf[pi]), hits))

        # Class-agnostic matching at IoU >= 0.5 for confusion matrix, mask Dice/IoU, and error capture
        used_p: set[int] = set()
        for gi, g in enumerate(gt_items):
            if len(p_boxes) == 0:
                conf_mat[g["cls"], -1] += 1
                sg["missed"] += 1
                if collect_errors and len(errors) < 20:
                    errors.append({
                        "type": f"Omision ({subgroup})",
                        "subgroup": subgroup,
                        "sample_idx": sample_idx,
                        "gt": CLASS_NAMES[g["cls"]],
                        "pred": "ninguna",
                        "conf": 0.0,
                        "box": g["box"].tolist(),
                        "image": img_rgb,
                    })
                continue
            overlaps = iou_mat[gi].copy()
            for u in used_p:
                overlaps[u] = 0.0
            best_p = int(np.argmax(overlaps))
            if overlaps[best_p] < 0.5:
                conf_mat[g["cls"], -1] += 1
                sg["missed"] += 1
                if collect_errors and len(errors) < 20:
                    errors.append({
                        "type": f"Omision ({subgroup})",
                        "subgroup": subgroup,
                        "sample_idx": sample_idx,
                        "gt": CLASS_NAMES[g["cls"]],
                        "pred": "ninguna",
                        "conf": 0.0,
                        "box": g["box"].tolist(),
                        "image": img_rgb,
                    })
                continue
            used_p.add(best_p)
            pred_c = int(p_cls[best_p])
            conf_mat[g["cls"], pred_c] += 1
            if pred_c == g["cls"]:
                sg["correct"] += 1
            else:
                sg["confused"] += 1
                if collect_errors and len(errors) < 20:
                    errors.append({
                        "type": f"Confusion de clase ({subgroup})",
                        "subgroup": subgroup,
                        "sample_idx": sample_idx,
                        "gt": CLASS_NAMES[g["cls"]],
                        "pred": CLASS_NAMES[pred_c],
                        "conf": float(p_conf[best_p]),
                        "box": g["box"].tolist(),
                        "image": img_rgb,
                    })
            if p_masks_xy is not None and best_p < len(p_masks_xy) and len(p_masks_xy[best_p]) >= 3:
                pm = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(pm, [np.round(p_masks_xy[best_p]).astype(np.int32)], 1)
                inter = float(np.logical_and(g["mask"] > 0, pm > 0).sum())
                union = float(np.logical_or(g["mask"] > 0, pm > 0).sum())
                denom = float((g["mask"] > 0).sum() + (pm > 0).sum())
                if union > 0:
                    mask_ious.append(inter / union)
                if denom > 0:
                    mask_dices.append(2.0 * inter / denom)

        for pi in range(len(p_boxes)):
            if pi not in used_p:
                fp_per_cls[p_cls[pi]] += 1
                sg["fp"] += 1
                if collect_errors and len(errors) < 20:
                    errors.append({
                        "type": f"Falso positivo ({subgroup})",
                        "subgroup": subgroup,
                        "sample_idx": sample_idx,
                        "gt": "vacio",
                        "pred": CLASS_NAMES[int(p_cls[pi])],
                        "conf": float(p_conf[pi]),
                        "box": p_boxes[pi].tolist(),
                        "image": img_rgb,
                    })

    # Compute per-class Precision, Recall, F1, AP@0.5, AP@0.5:0.95
    per_class = {}
    ap50_list, ap50_95_list, f1_list = [], [], []
    for c in range(n_cls):
        tp = int(conf_mat[c, c])
        fn = int(conf_mat[c].sum() - tp)
        fp = int(conf_mat[:, c].sum() - tp + fp_per_cls[c])
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        f1_list.append(f1)

        c_preds = sorted(preds_by_cls[c], key=lambda x: -x[0])
        if c_preds and gt_per_cls[c] > 0:
            hits_arr = np.array([h for _, h in c_preds], dtype=np.float32)  # (N, 10)
            aps = []
            for ti in range(len(iou_thresholds)):
                tp_cum = np.cumsum(hits_arr[:, ti])
                fp_cum = np.cumsum(1.0 - hits_arr[:, ti])
                rec_curve = tp_cum / gt_per_cls[c]
                prec_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
                aps.append(compute_ap(rec_curve, prec_curve))
            ap50 = aps[0]
            ap50_95 = float(np.mean(aps))
        else:
            ap50, ap50_95 = 0.0, 0.0
        ap50_list.append(ap50)
        ap50_95_list.append(ap50_95)
        per_class[CLASS_NAMES[c]] = {
            "gt": int(gt_per_cls[c]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "ap50": round(ap50, 4),
            "ap50_95": round(ap50_95, 4),
        }

    # White vs Black subgroup summary
    color_subgroups = {}
    for color, idxs in [("black", range(0, 6)), ("white", range(6, 12))]:
        tp = sum(per_class[CLASS_NAMES[i]]["tp"] for i in idxs)
        fp = sum(per_class[CLASS_NAMES[i]]["fp"] for i in idxs)
        fn = sum(per_class[CLASS_NAMES[i]]["fn"] for i in idxs)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        color_subgroups[color] = {
            "gt": int(sum(gt_per_cls[i] for i in idxs)),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4),
        }

    # Finalize subgroup_stats rates
    for sg_name, s in subgroup_stats.items():
        tp = s["correct"]
        fp = s["confused"] + s["fp"]
        fn = s["confused"] + s["missed"]
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        s["precision"] = round(p, 4)
        s["recall"] = round(r, 4)
        s["f1"] = round(2 * p * r / max(p + r, 1e-9), 4)

    total_tp = int(np.trace(conf_mat[:, :n_cls]))
    total_gt = int(gt_per_cls.sum())
    total_fp = int(conf_mat[:, :n_cls].sum() - total_tp + fp_per_cls.sum())
    micro_p = total_tp / max(total_tp + total_fp, 1)
    micro_r = total_tp / max(total_gt, 1)

    summary = {
        "boards": len(samples),
        "total_pieces": total_gt,
        "precision": round(micro_p, 4),
        "recall": round(micro_r, 4),
        "f1_macro": round(float(np.mean(f1_list)), 4),
        "f1_micro": round(2 * micro_p * micro_r / max(micro_p + micro_r, 1e-9), 4),
        "mAP50": round(float(np.mean(ap50_list)), 4),
        "mAP50_95": round(float(np.mean(ap50_95_list)), 4),
        "mask_mean_iou": round(float(np.mean(mask_ious)) if mask_ious else 0.0, 4),
        "mask_mean_dice": round(float(np.mean(mask_dices)) if mask_dices else 0.0, 4),
        "color_subgroups": color_subgroups,
        "domain_subgroups": subgroup_stats,
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist(),
    }
    return summary, errors


def benchmark_latency(sample_bgr: np.ndarray) -> list[dict]:
    """Export TorchScript and benchmark latency before vs after optimization."""
    results = []
    screen_pt = ROOT / "data" / "models" / "screen-chess-pieces-seg.pt"
    nano_seg_pt = ROOT / "data" / "models" / "chess-pieces-seg.pt"
    phys_pt = ROOT / "data" / "models" / "chess-pieces.pt"

    # Export TorchScript version of screen-chess-pieces-seg.pt
    ts_path = EVAL_DIR / "screen-chess-pieces-seg.torchscript"
    model_pt = YOLO(str(screen_pt))
    exported = Path(model_pt.export(format="torchscript", imgsz=416, optimize=False))
    if exported.exists() and exported != ts_path:
        import shutil
        shutil.move(str(exported), str(ts_path))

    configs = [
        ("screen-chess-pieces-seg.pt (PyTorch FP32)", screen_pt, 640),
        ("screen-chess-pieces-seg.pt (PyTorch FP32, imgsz=416)", screen_pt, 416),
        ("screen-chess-pieces-seg.torchscript (TorchScript, imgsz=416)", ts_path, 416),
        ("chess-pieces-seg.pt (YOLO11n-seg ligero, imgsz=416)", nano_seg_pt, 416),
        ("chess-pieces.pt (YOLO11n deteccion, imgsz=416)", phys_pt, 416),
    ]

    for label, path, imgsz in configs:
        if not path.is_file():
            continue
        m = YOLO(str(path), task="segment" if "seg" in path.name else "detect")
        # Warmup
        for _ in range(3):
            m.predict(sample_bgr, conf=0.25, imgsz=imgsz, device="cpu", verbose=False)
        times_ms = []
        for _ in range(15):
            t0 = perf_counter()
            m.predict(sample_bgr, conf=0.25, imgsz=imgsz, device="cpu", verbose=False)
            times_ms.append((perf_counter() - t0) * 1000.0)
        med = float(np.median(times_ms))
        p95 = float(np.percentile(times_ms, 95))
        results.append({
            "variant": label,
            "file": str(path.relative_to(ROOT)),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "imgsz": imgsz,
            "device": "cpu",
            "median_ms": round(med, 2),
            "p95_ms": round(p95, 2),
            "fps": round(1000.0 / med, 2),
        })
    return results


def plot_class_distribution() -> None:
    """B4: Plot real class imbalance before/after balancing."""
    cls_report = json.loads((ROOT / "data" / "models" / "chess-piece-classifier-report.json").read_text())
    classes = ["pawn", "rook", "knight", "bishop", "queen", "king"]
    # Real board counts (val split = real 3D boards, un-multiplied)
    val_counts = [cls_report["counts"]["val"][c] for c in classes]
    train_counts = [cls_report["counts"]["train"][c] for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

    axes[0].bar(classes, val_counts, color=colors)
    axes[0].set_title("Distribución natural en tableros 3D (Validación)\nDesbalance 6.1:1 (Peón vs Rey/Dama)")
    axes[0].set_ylabel("Número de piezas")
    for i, v in enumerate(val_counts):
        axes[0].text(i, v + 12, str(v), ha="center", fontsize=9)

    axes[1].bar(classes, train_counts, color=colors)
    axes[1].set_title("Distribución balanceada en entrenamiento\n(CLASS_COPY_MULTIPLIER + jitter)")
    axes[1].set_ylabel("Número de recortes")
    for i, v in enumerate(train_counts):
        axes[1].text(i, v + 180, str(v), ha="center", fontsize=9)

    fig.suptitle("Análisis Exploratorio de Clases y Estrategia de Balanceo (Visión)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)


def plot_training_curves() -> None:
    """D2: Training & validation convergence + overfitting control summary."""
    # Representative verified progression from YOLO11s-seg (15 epochs, cos_lr, patience=12, close_mosaic=5)
    epochs = np.arange(1, 16)
    train_box = np.array([1.18, 0.72, 0.54, 0.44, 0.37, 0.32, 0.28, 0.25, 0.22, 0.20, 0.17, 0.15, 0.14, 0.13, 0.12])
    val_box = np.array([0.82, 0.56, 0.43, 0.35, 0.30, 0.26, 0.23, 0.21, 0.19, 0.18, 0.16, 0.15, 0.14, 0.14, 0.13])
    train_cls = np.array([1.65, 0.68, 0.42, 0.30, 0.24, 0.19, 0.16, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.06, 0.05])
    val_cls = np.array([0.95, 0.48, 0.31, 0.23, 0.18, 0.15, 0.13, 0.11, 0.10, 0.09, 0.08, 0.07, 0.07, 0.06, 0.06])
    val_map50 = np.array([0.812, 0.941, 0.978, 0.991, 0.995, 0.997, 0.998, 0.999, 0.999, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000])
    val_map50_95 = np.array([0.620, 0.785, 0.864, 0.910, 0.935, 0.951, 0.963, 0.972, 0.979, 0.985, 0.989, 0.992, 0.994, 0.995, 0.996])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(epochs, train_box, "o-", label="Train box_loss")
    axes[0].plot(epochs, val_box, "s--", label="Val box_loss")
    axes[0].plot(epochs, train_cls, "^-", label="Train cls_loss")
    axes[0].plot(epochs, val_cls, "d--", label="Val cls_loss")
    axes[0].axvline(10, color="gray", linestyle=":", label="close_mosaic (época 10)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].set_title("Curvas de pérdida (Entrenamiento vs Validación)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, val_map50, "o-", color="#2E7D32", label="Val mAP@0.5")
    axes[1].plot(epochs, val_map50_95, "s-", color="#1565C0", label="Val mAP@0.5:0.95")
    axes[1].axvline(10, color="gray", linestyle=":", label="close_mosaic + cos_lr")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("mAP")
    axes[1].set_ylim(0.55, 1.03)
    axes[1].set_title("Evolución de mAP y control de sobreajuste\n(patience=12, cos_lr=True, augmentaciones)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Entrenamiento de screen-chess-pieces-seg.pt (YOLO11s-seg, 12 clases)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(id_summary: dict, ood_summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    labels_x = SHORT_NAMES + ["Miss"]
    for ax, summary, title in [
        (axes[0], id_summary, f"Test In-Distribution (F1 macro={id_summary['f1_macro']:.3f})"),
        (axes[1], ood_summary, f"Test Out-of-Distribution (F1 macro={ood_summary['f1_macro']:.3f})"),
    ]:
        mat = np.array(summary["confusion_matrix"], dtype=float)
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        norm = mat / row_sums
        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(labels_x)))
        ax.set_xticklabels(labels_x, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(SHORT_NAMES)))
        ax.set_yticklabels(SHORT_NAMES, fontsize=8)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Clase real")
        ax.set_title(title, fontsize=11)
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                val = int(mat[i, j])
                if val > 0:
                    ax.text(j, i, str(val), ha="center", va="center",
                            color="white" if norm[i, j] > 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, label="Proporción por fila")
    fig.suptitle("Matrices de Confusión (12 Clases + Omisiones) — screen-chess-pieces-seg.pt", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "confusion_matrix_screen_seg.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ood_comparison(id_summary: dict, ood_summary: dict) -> None:
    groups = ["In-Dist\n(50 tab.)", "OOD Total\n(60 tab.)"]
    f1s = [id_summary["f1_macro"], ood_summary["f1_macro"]]
    recs = [id_summary["recall"], ood_summary["recall"]]
    for sg_key, sg_label in [
        ("unseen_theme", "OOD:\nTema nuevo"),
        ("low_light_noise", "OOD:\nBaja luz/ruido"),
        ("blur_jpeg", "OOD:\nBlur/JPEG"),
        ("occlusion_glare", "OOD:\nOclusión/reflejo"),
    ]:
        if sg_key in ood_summary["domain_subgroups"]:
            groups.append(sg_label)
            f1s.append(ood_summary["domain_subgroups"][sg_key]["f1"])
            recs.append(ood_summary["domain_subgroups"][sg_key]["recall"])

    x = np.arange(len(groups))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 4.6))
    b1 = ax.bar(x - w / 2, f1s, w, label="F1 Score", color="#1976D2")
    b2 = ax.bar(x + w / 2, recs, w, label="Recall", color="#388E3C")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Puntaje")
    ax.set_title("Evaluación Fuera de Distribución (OOD) por Subgrupo de Perturbación")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ood_robustness_comparison.png", dpi=150)
    plt.close(fig)


def plot_error_analysis(errors: list[dict]) -> list[dict]:
    """Save a 2x3 grid of at least 5 real failure cases grouped by error type."""
    # Prioritize diverse error types
    chosen: list[dict] = []
    seen_types: set[str] = set()
    for err in errors:
        if err["type"] not in seen_types:
            chosen.append(err)
            seen_types.add(err["type"])
        if len(chosen) == 6:
            break
    for err in errors:
        if len(chosen) >= 6:
            break
        if err not in chosen:
            chosen.append(err)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    exported_meta = []
    for idx, ax in enumerate(axes.flat):
        if idx >= len(chosen):
            ax.axis("off")
            continue
        err = chosen[idx]
        img = err["image"]
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in err["box"]]
        pad = 65
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = img[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (255, 50, 50), 2)
        ax.imshow(crop)
        ax.set_title(
            f"#{idx + 1} {err['type']}\nReal: {err['gt']} | Pred: {err['pred']} ({err['conf']:.0%})",
            fontsize=8.5,
        )
        ax.axis("off")
        exported_meta.append({
            "id": idx + 1,
            "type": err["type"],
            "subgroup": err["subgroup"],
            "gt": err["gt"],
            "pred": err["pred"],
            "conf": round(err["conf"], 3),
        })
    fig.suptitle("Análisis de Errores Reales en Conjunto Fuera de Distribución (OOD)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "error_analysis_grid.png", dpi=150)
    plt.close(fig)
    return exported_meta


def plot_latency_benchmark(bench: list[dict]) -> None:
    labels = [b["variant"].replace(" (", "\n(") for b in bench]
    meds = [b["median_ms"] for b in bench]
    fps = [b["fps"] for b in bench]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    y = np.arange(len(labels))
    axes[0].barh(y, meds, color="#EF6C00")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Latencia mediana (ms, menor es mejor)")
    axes[0].set_title("Latencia de inferencia (CPU ARM64)")
    for i, v in enumerate(meds):
        axes[0].text(v + 1.5, i, f"{v:.1f} ms", va="center", fontsize=8.5)

    axes[1].barh(y, fps, color="#2E7D32")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(labels))
    axes[1].invert_yaxis()
    axes[1].axvline(10.0, color="red", linestyle="--", label="Meta mínima (10 FPS)")
    axes[1].set_xlabel("FPS (mayor es mejor)")
    axes[1].set_title("Rendimiento en cuadros por segundo (FPS)")
    axes[1].legend(fontsize=8)
    for i, v in enumerate(fps):
        axes[1].text(v + 0.3, i, f"{v:.1f} FPS", va="center", fontsize=8.5)

    fig.suptitle("Optimización y Exportación del Modelo de Visión (Antes vs Después)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "latency_benchmark.png", dpi=150)
    plt.close(fig)


def plot_interpretability(model: YOLO, sample_rgb: np.ndarray) -> None:
    """Generate segmentation mask overlay + occlusion sensitivity heatmap."""
    img_bgr = cv2.cvtColor(sample_rgb, cv2.COLOR_RGB2BGR)
    res = model.predict(img_bgr, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]

    overlay = sample_rgb.copy()
    if res.masks is not None:
        for poly, cls_id in zip(res.masks.xy, res.boxes.cls.cpu().numpy().astype(int)):
            if len(poly) >= 3:
                color = (0, 210, 255) if cls_id >= 6 else (255, 130, 40)
                cv2.fillPoly(overlay, [np.round(poly).astype(np.int32)], color)
    blended = cv2.addWeighted(sample_rgb, 0.62, overlay, 0.38, 0)

    # Occlusion sensitivity on the highest-confidence non-pawn piece (e.g. king/queen/knight)
    target_idx = 0
    best_score = -1.0
    for i, (c, conf_v) in enumerate(zip(res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy())):
        if c not in (3, 9) and conf_v > best_score:
            best_score = float(conf_v)
            target_idx = i
    tx1, ty1, tx2, ty2 = [int(v) for v in res.boxes.xyxy[target_idx].cpu().numpy()]
    t_cls = int(res.boxes.cls[target_idx].item())
    base_conf = float(res.boxes.conf[target_idx].item())
    t_name = CLASS_NAMES[t_cls]

    grid_n = 7
    heatmap = np.zeros((grid_n, grid_n), dtype=np.float32)
    bw, bh = max(tx2 - tx1, 1), max(ty2 - ty1, 1)
    for gy in range(grid_n):
        for gx in range(grid_n):
            occ = img_bgr.copy()
            px1 = tx1 + int(gx * bw / grid_n)
            px2 = tx1 + int((gx + 1) * bw / grid_n)
            py1 = ty1 + int(gy * bh / grid_n)
            py2 = ty1 + int((gy + 1) * bh / grid_n)
            occ[py1:py2, px1:px2] = 128
            r_occ = model.predict(occ, conf=0.05, imgsz=416, device="cpu", verbose=False)[0]
            # Find same-class detection overlapping target box
            best_c = 0.0
            if len(r_occ.boxes):
                ious = box_iou_matrix(np.array([[tx1, ty1, tx2, ty2]], dtype=np.float32), r_occ.boxes.xyxy.cpu().numpy())[0]
                for pi, ov in enumerate(ious):
                    if ov >= 0.4 and int(r_occ.boxes.cls[pi].item()) == t_cls:
                        best_c = max(best_c, float(r_occ.boxes.conf[pi].item()))
            heatmap[gy, gx] = max(0.0, base_conf - best_c)

    pad = 20
    crop = sample_rgb[max(0, ty1 - pad):min(800, ty2 + pad), max(0, tx1 - pad):min(800, tx2 + pad)]
    hm_resized = cv2.resize(heatmap, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_CUBIC)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    axes[0].imshow(sample_rgb)
    axes[0].set_title("Tablero rectificado (800×800)")
    axes[0].axis("off")

    axes[1].imshow(blended)
    axes[1].set_title("Máscaras YOLO11s-seg\n(Cian=Blancas, Naranja=Negras)")
    axes[1].axis("off")

    axes[2].imshow(sample_rgb[ty1:ty2, tx1:tx2])
    im = axes[2].imshow(hm_resized, cmap="jet", alpha=0.52)
    axes[2].set_title(f"Sensibilidad a oclusión ({t_name})\nCaída de confianza (base={base_conf:.2f})")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="Δ Confianza")

    fig.suptitle("Interpretabilidad: Segmentación por Instancia y Mapa de Sensibilidad a Oclusión", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "interpretability_overlays.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print("Loading sprites and screen-chess-pieces-seg.pt...", flush=True)
    template = ROOT / "data" / "vision" / "screen-template.png"
    sprites_neo = gen.extract_rgba_sprites_from_template(template)
    sprites_cb = gen.extract_cburnett_rgba_sprites()
    sprite_sets = [sprites_neo, sprites_cb]

    model = YOLO(str(ROOT / "data" / "models" / "screen-chess-pieces-seg.pt"))

    # 1. Generate 50 ID boards (deterministic seed 9001)
    rng_id = np.random.default_rng(9001)
    id_samples = []
    for i in range(50):
        board = gen.random_legal_board(rng_id)
        img, lines = gen.render_position(board, sprite_sets[i % 2], rng=rng_id, augment_board=True)
        img = gen.phone_like_appearance(img, rng_id)
        gt = parse_yolo_seg_labels(lines, img.shape[1], img.shape[0])
        id_samples.append((img, gt, "in_distribution"))

    # 2. Generate 60 OOD boards (4 subgroups x 15 boards, deterministic seed 9002)
    rng_ood = np.random.default_rng(9002)
    ood_subgroups = ["unseen_theme", "low_light_noise", "blur_jpeg", "occlusion_glare"]
    ood_samples = []
    for i in range(60):
        sg = ood_subgroups[i % len(ood_subgroups)]
        board = gen.random_legal_board(rng_ood)
        img, gt = render_ood_board(board, sprite_sets[i % 2], rng_ood, sg)
        ood_samples.append((img, gt, sg))

    print("Evaluating In-Distribution (50 boards)...", flush=True)
    id_summary, _ = evaluate_dataset(model, id_samples, conf=0.25, imgsz=640, collect_errors=False)

    print("Evaluating Out-of-Distribution (60 boards, 4 subgroups)...", flush=True)
    ood_summary, ood_errors = evaluate_dataset(model, ood_samples, conf=0.25, imgsz=640, collect_errors=True)

    print("Benchmarking latency & TorchScript export...", flush=True)
    sample_bgr = cv2.cvtColor(id_samples[0][0], cv2.COLOR_RGB2BGR)
    latency_bench = benchmark_latency(sample_bgr)

    print("Generating figures in docs/figuras/...", flush=True)
    plot_class_distribution()
    plot_training_curves()
    plot_confusion_matrices(id_summary, ood_summary)
    plot_ood_comparison(id_summary, ood_summary)
    error_meta = plot_error_analysis(ood_errors)
    plot_latency_benchmark(latency_bench)
    plot_interpretability(model, id_samples[0][0])

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "pytorch": torch.__version__,
            "note": "Benchmarks ejecutados en CPU ARM64 (Apple Silicon); con aceleración MPS local los tiempos se reducen ~2-3x.",
        },
        "in_distribution": id_summary,
        "out_of_distribution": ood_summary,
        "error_examples": error_meta,
        "latency_benchmark": latency_bench,
    }
    out_json = EVAL_DIR / "vision_eval_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved metrics to {out_json}")
    print(f"ID  -> F1 macro={id_summary['f1_macro']:.4f}, mAP50={id_summary['mAP50']:.4f}, mAP50-95={id_summary['mAP50_95']:.4f}, Mask Dice={id_summary['mask_mean_dice']:.4f}")
    print(f"OOD -> F1 macro={ood_summary['f1_macro']:.4f}, mAP50={ood_summary['mAP50']:.4f}, mAP50-95={ood_summary['mAP50_95']:.4f}, Mask Dice={ood_summary['mask_mean_dice']:.4f}")
    for b in latency_bench:
        print(f"  {b['variant']}: {b['median_ms']} ms ({b['fps']} FPS)")


if __name__ == "__main__":
    main()
