from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import cv2  # type: ignore


def preprocess_for_ocr(bgr_img: np.ndarray) -> np.ndarray:
    gray_local = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray_local.shape[:2]
    target_h = 96 if h < 96 else h
    scale = target_h / float(h)
    resized = cv2.resize(gray_local, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    denoised = cv2.bilateralFilter(resized, d=7, sigmaColor=75, sigmaSpace=75)
    try:
        th = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    except Exception:
        _, th = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = cv2.bitwise_not(th)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    return th


def normalize_text(raw: str) -> str:
    s = raw.strip().upper()
    allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    s = "".join(ch for ch in s if ch in allowed)
    # common swaps
    s = s.replace("O", "0") if s.count("O") and s.count("0") == 0 else s
    s = s.replace("I", "1") if s.count("I") and s.count("1") == 0 else s
    s = s.replace("S", "5") if s.count("S") and s.count("5") == 0 else s
    s = s.replace("B", "8") if s.count("B") and s.count("8") == 0 else s
    return s


def levenshtein(a: str, b: str) -> int:
    dp = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    dp[:, 0] = np.arange(len(a) + 1)
    dp[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return int(dp[len(a), len(b)])


def ocr_accuracy(crops_dir: Path, labels_csv: Path) -> None:
    import easyocr  # type: ignore

    reader = easyocr.Reader(["en"], gpu=False)
    gt: Dict[str, str] = {}
    with labels_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt[row["filename"]] = normalize_text(row["text"])

    total = 0
    exact = 0
    total_chars = 0
    total_edit = 0

    for fname, target in gt.items():
        img_path = crops_dir / fname
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        pre = preprocess_for_ocr(img)
        lines = reader.readtext(pre, detail=1, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        preds: List[str] = []
        for line in lines:
            if isinstance(line, (list, tuple)) and len(line) >= 2:
                preds.append(normalize_text(str(line[1])))
        pred = max(preds, key=len) if preds else ""

        total += 1
        if pred == target:
            exact += 1
        total_edit += levenshtein(pred, target)
        total_chars += max(1, len(target))

    acc = exact / total if total else 0.0
    cer = total_edit / total_chars if total_chars else 0.0
    print({"samples": total, "exact_match_accuracy": round(acc, 4), "character_error_rate": round(cer, 4)})


@dataclass
class Det:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float


def iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box1
    bx1, by1, bx2, by2 = box2
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = a + b - inter + 1e-6
    return inter / union


def detect_metrics(images_dir: Path, gt_csv: Path, imgsz: int = 1280) -> None:
    from ultralytics import YOLO  # type: ignore

    # Try to match app.py load order
    model_candidates = [
        str(Path("models") / "license_plate.pt"),
        "keremberke/yolov8n-license-plate",
        "yolo11n.pt",
    ]
    model = None
    for cand in model_candidates:
        try:
            model = YOLO(cand)
            break
        except Exception:
            model = None
    if model is None:
        raise RuntimeError("Failed to load any model for evaluation")

    # Load ground truth
    # CSV headers: filename,x1,y1,x2,y2
    gt_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    with gt_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt_boxes[row["filename"]] = (
                int(float(row["x1"])),
                int(float(row["y1"])),
                int(float(row["x2"])),
                int(float(row["y2"])),
            )

    # Collect detections with confidences
    all_dets: List[Tuple[float, float]] = []  # (conf, is_tp)
    iou_thr = 0.5
    for fname, gt in gt_boxes.items():
        img_path = images_dir / fname
        if not img_path.exists():
            continue
        rs = model.predict(source=str(img_path), imgsz=imgsz, conf=0.2, iou=0.5, verbose=False)
        dets: List[Det] = []
        if rs and len(rs) > 0:
            r = rs[0]
            if r.boxes is not None and getattr(r.boxes, "xyxy", None) is not None:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), c in zip(xyxy, confs):
                    dets.append(Det(int(x1), int(y1), int(x2), int(y2), float(c)))

        # Pick highest IoU detection as candidate
        matched = False
        best_conf = 0.0
        for d in dets:
            if iou((d.x1, d.y1, d.x2, d.y2), gt) >= iou_thr:
                matched = True
                best_conf = max(best_conf, d.conf)
        if matched:
            all_dets.append((best_conf, 1.0))
        elif dets:
            # use the highest conf as a false positive example
            best = max(dets, key=lambda t: t.conf)
            all_dets.append((best.conf, 0.0))
        else:
            # no detections -> implicit FN handled later via recall
            all_dets.append((0.0, 0.0))

    # Compute precision-recall by threshold sweeping
    if not all_dets:
        print({"images": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0})
        return

    # Sort by conf desc
    all_dets.sort(key=lambda x: x[0], reverse=True)
    tp_cum = 0
    fp_cum = 0
    precisions = []
    recalls = []
    num_gt = len(gt_boxes)
    for conf, is_tp in all_dets:
        if is_tp >= 0.5:
            tp_cum += 1
        else:
            fp_cum += 1
        prec = tp_cum / max(1, tp_cum + fp_cum)
        rec = tp_cum / max(1, num_gt)
        precisions.append(prec)
        recalls.append(rec)
    # AP via trapezoidal rule over recall
    ap = 0.0
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * max(precisions[i], precisions[i - 1])

    precision = precisions[-1] if precisions else 0.0
    recall = recalls[-1] if recalls else 0.0
    f1 = 2 * precision * recall / max(1e-6, precision + recall) if (precision + recall) > 0 else 0.0
    print({
        "images": num_gt,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "AP@0.5": round(ap, 4),
    })


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate detection and OCR components")
    sub = p.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("ocr", help="Evaluate OCR crops")
    o.add_argument("crops_dir", type=Path, help="Directory of plate crops")
    o.add_argument("labels_csv", type=Path, help="CSV with columns: filename,text")

    d = sub.add_parser("detect", help="Evaluate detection")
    d.add_argument("images_dir", type=Path, help="Directory of images")
    d.add_argument("gt_csv", type=Path, help="CSV with columns: filename,x1,y1,x2,y2")
    d.add_argument("--imgsz", type=int, default=1280)

    args = p.parse_args()
    if args.cmd == "ocr":
        ocr_accuracy(args.crops_dir, args.labels_csv)
    else:
        detect_metrics(args.images_dir, args.gt_csv, args.imgsz)


if __name__ == "__main__":
    main()


