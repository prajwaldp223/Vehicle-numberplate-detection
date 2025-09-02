from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
    app.config["RESULTS_FOLDER"] = str(RESULTS_DIR)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/upload", methods=["POST"])
    def upload():
        if "image" not in request.files:
            return redirect(url_for("index"))

        file = request.files["image"]
        if file.filename == "":
            return redirect(url_for("index"))

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        save_name = f"upload_{timestamp}.jpg"
        save_path = UPLOAD_DIR / save_name
        file.save(save_path)

        return redirect(url_for("detect", filename=save_name))

    @app.route("/detect/<path:filename>")
    def detect(filename: str):
        # Lazy imports to speed cold start and keep step-by-step installs working
        try:
            from ultralytics import YOLO
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except Exception as e:
            return render_template(
                "result.html",
                image_url=url_for("uploaded_file", filename=filename),
                boxes=[],
                texts=[],
                error="Detection dependencies not installed yet. Install ultralytics and opencv-python.",
            )

        image_path = UPLOAD_DIR / filename
        if not image_path.exists():
            return redirect(url_for("index"))

        # Load detection model
        weights_path_env = os.getenv("PLATE_WEIGHTS", "")
        weights_path = Path(weights_path_env) if weights_path_env else BASE_DIR / "models" / "license_plate.pt"

        model_load_order = []
        if weights_path.exists():
            model_load_order.append(str(weights_path))
        # Prefer a community license-plate model if no local weights
        model_load_order.append("keremberke/yolov8n-license-plate")  # robust default
        # Final fallback: generic YOLOv11n (not plate-specific)
        model_load_order.append("yolo11n.pt")

        last_err = None
        model = None
        for candidate in model_load_order:
            try:
                model = YOLO(candidate)
                break
            except Exception as e:
                last_err = e
                model = None
        if model is None:
            return render_template(
                "result.html",
                image_url=url_for("uploaded_file", filename=filename),
                boxes=[],
                texts=[],
                error=f"Failed to load any model candidate: {last_err}",
            )

        # Run detection with light TTA: multi-scale + small rotations
        import math

        def nms_merge(boxes: List[Tuple[int, int, int, int, float]], iou_thr: float = 0.5) -> List[Tuple[int, int, int, int, float]]:
            if not boxes:
                return []
            # Sort by confidence
            boxes_sorted = sorted(boxes, key=lambda b: b[4], reverse=True)
            kept: List[Tuple[int, int, int, int, float]] = []
            def iou(a, b) -> float:
                ax1, ay1, ax2, ay2, _ = a
                bx1, by1, bx2, by2, _ = b
                inter_x1 = max(ax1, bx1)
                inter_y1 = max(ay1, by1)
                inter_x2 = min(ax2, bx2)
                inter_y2 = min(ay2, by2)
                inter_w = max(0, inter_x2 - inter_x1)
                inter_h = max(0, inter_y2 - inter_y1)
                inter = inter_w * inter_h
                area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
                area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
                union = area_a + area_b - inter + 1e-6
                return inter / union
            while boxes_sorted:
                current = boxes_sorted.pop(0)
                kept.append(current)
                boxes_sorted = [b for b in boxes_sorted if iou(current, b) < iou_thr]
            return kept

        def detect_on_img(bgr_img, imgsz: int) -> List[Tuple[int, int, int, int, float]]:
            rs = model.predict(source=bgr_img[:, :, ::-1], imgsz=imgsz, conf=0.20, iou=0.5, verbose=False)
            out: List[Tuple[int, int, int, int, float]] = []
            if rs and len(rs) > 0:
                rr = rs[0]
                # Filter to 'plate' class if model provides names
                cls_idx = None
                try:
                    names = rr.names if hasattr(rr, 'names') else getattr(model.model, 'names', None)
                    if isinstance(names, dict):
                        for k, v in names.items():
                            if isinstance(v, str) and ('plate' in v.lower() or 'license' in v.lower()):
                                cls_idx = int(k)
                                break
                except Exception:
                    cls_idx = None
                if rr.boxes is not None and getattr(rr.boxes, "xyxy", None) is not None:
                    xyxy = rr.boxes.xyxy.cpu().numpy()
                    confs = rr.boxes.conf.cpu().numpy()
                    clses = rr.boxes.cls.cpu().numpy() if getattr(rr.boxes, 'cls', None) is not None else None
                    for i, (x1, y1, x2, y2) in enumerate(xyxy):
                        if clses is not None and cls_idx is not None and int(clses[i]) != cls_idx:
                            continue
                        out.append((int(x1), int(y1), int(x2), int(y2), float(confs[i])))
            return out

        img = cv2.imread(str(image_path))
        if img is None:
            return render_template(
                "result.html",
                image_url=url_for("uploaded_file", filename=filename),
                boxes=[],
                texts=[],
                error="Failed to read uploaded image.",
            )

        scales = [960, 1280, 1536]
        angles = [0, -8, 8]
        all_boxes: List[Tuple[int, int, int, int, float]] = []
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        for a in angles:
            if a == 0:
                rotated = img
                inv_M = None
            else:
                M = cv2.getRotationMatrix2D(center, a, 1.0)
                rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                # Inverse matrix to map boxes back
                M_inv = cv2.getRotationMatrix2D(center, -a, 1.0)
                inv_M = M_inv
            for s in scales:
                boxes_s = detect_on_img(rotated, s)
                # Map boxes back if rotated
                if a != 0 and inv_M is not None and boxes_s:
                    mapped: List[Tuple[int, int, int, int, float]] = []
                    for x1, y1, x2, y2, conf in boxes_s:
                        pts = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
                        pts = np.concatenate([pts, np.ones((2, 1), dtype=np.float32)], axis=1)
                        mapped_pts = (inv_M @ pts.T).T
                        mx1, my1 = mapped_pts[0]
                        mx2, my2 = mapped_pts[1]
                        mx1i, my1i = int(max(0, min(mx1, mx2))), int(max(0, min(my1, my2)))
                        mx2i, my2i = int(min(w - 1, max(mx1, mx2))), int(min(h - 1, max(my1, my2)))
                        mapped.append((mx1i, my1i, mx2i, my2i, conf))
                    boxes_s = mapped
                all_boxes.extend(boxes_s)

        detections = nms_merge(all_boxes, iou_thr=0.55)

        # Draw boxes and collect crops
        crops: List[Tuple[str, Tuple[int, int, int, int], float]] = []
        annotated = img.copy()
        for idx, (x1, y1, x2, y2, conf) in enumerate(detections):
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(img.shape[1] - 1, x2), min(img.shape[0] - 1, y2)
            crop = img[y1c:y2c, x1c:x2c]
            crop_name = f"crop_{idx}_{Path(filename).stem}.jpg"
            crop_path = RESULTS_DIR / crop_name
            if crop.size > 0:
                cv2.imwrite(str(crop_path), crop)
                crops.append((crop_name, (x1c, y1c, x2c, y2c), conf))
                cv2.rectangle(annotated, (x1c, y1c), (x2c, y2c), (0, 255, 0), 2)
                cv2.putText(annotated, f"plate {conf:.2f}", (x1c, max(0, y1c - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        annotated_name = f"annotated_{Path(filename).stem}.jpg"
        annotated_path = RESULTS_DIR / annotated_name
        cv2.imwrite(str(annotated_path), annotated)

        # OCR helpers
        texts: List[str] = []
        try:
            import easyocr  # type: ignore
        except Exception:
            # If OCR not installed yet, skip gracefully
            return render_template(
                "result.html",
                image_url=url_for("result_file", filename=annotated_name),
                boxes=[{"bbox": bbox, "conf": conf, "crop": url_for("result_file", filename=cname)} for cname, bbox, conf in crops],
                texts=[],
                error="OCR dependencies not installed yet. Install easyocr.",
            )

        def preprocess_for_ocr(bgr_img):
            gray_local = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
            # Resize up for better OCR, keep aspect ratio, target height ~ 64-96
            h, w = gray_local.shape[:2]
            target_h = 96 if h < 96 else h
            scale = target_h / float(h)
            resized = cv2.resize(gray_local, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
            # Denoise and sharpen edges
            denoised = cv2.bilateralFilter(resized, d=7, sigmaColor=75, sigmaSpace=75)
            # Adaptive threshold with fallback to Otsu
            try:
                th = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
            except Exception:
                _, th = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Ensure text is darker on white background for OCR consistency
            if th.mean() < 127:
                th = cv2.bitwise_not(th)
            # Light morphology to connect characters
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
            return th

        def clean_plate_text(raw: str) -> str:
            # Normalize and restrict to common plate charset
            s = raw.strip().upper()
            allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            s = "".join(ch for ch in s if ch in allowed)
            # Common confusion fixes
            s = s.replace("O", "0") if s.count("O") and s.count("0") == 0 else s
            s = s.replace("I", "1") if s.count("I") and s.count("1") == 0 else s
            s = s.replace("S", "5") if s.count("S") and s.count("5") == 0 else s
            s = s.replace("B", "8") if s.count("B") and s.count("8") == 0 else s
            return s

        def normalize_india_plate(raw: str) -> str | None:
            """Try to coerce string into Indian plate format: LL DD L{1,3} DDDD.
            Returns normalized string or None if not possible.
            """
            import re

            def map_digit_like_to_letter(ch: str) -> str:
                return {
                    "0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B", "9": "G"
                }.get(ch, ch)

            def map_letter_like_to_digit(ch: str) -> str:
                return {
                    "O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2",
                    "S": "5", "G": "6", "B": "8", "T": "7"
                }.get(ch, ch)

            s = raw
            s = "".join(c for c in s if c.isalnum()).upper()
            if len(s) < 8 or len(s) > 12:
                return None

            best: str | None = None
            best_ok = False
            # Try middle letter group lengths 1..3
            for mid_len in (1, 2, 3):
                if len(s) < 2 + 2 + mid_len + 4:
                    continue
                # Assume layout indexes
                a = list(s[:2])
                b = list(s[2:4])
                c = list(s[4:4 + mid_len])
                d = list(s[4 + mid_len:4 + mid_len + 4])
                # Map types
                a = [map_digit_like_to_letter(x) if x.isdigit() else x for x in a]
                b = [map_letter_like_to_digit(x) if x.isalpha() else x for x in b]
                c = [map_digit_like_to_letter(x) if x.isdigit() else x for x in c]
                d = [map_letter_like_to_digit(x) if x.isalpha() else x for x in d]
                cand = "".join(a) + "".join(b) + "".join(c) + "".join(d)
                # Validate strictly
                if re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}", cand):
                    return cand
                # Keep the closest-looking candidate as fallback
                if best is None:
                    best = cand
            # Final strict check on fallback
            if best and re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}", best):
                best_ok = True
            return best if best_ok else None

        def score_plate_text(s: str) -> float:
            # Heuristic: prefer length between 6 and 10 and alnum mix
            length_score = 1.0 - abs(len(s) - 8) / 8.0
            has_letter = any(c.isalpha() for c in s)
            has_digit = any(c.isdigit() for c in s)
            mix_score = 0.5 if (has_letter and has_digit) else 0.0
            return max(0.0, length_score) + mix_score

        reader = easyocr.Reader(["en"], gpu=False)
        for cname, bbox, _ in crops:
            crop_path = RESULTS_DIR / cname
            crop_img = cv2.imread(str(crop_path))
            if crop_img is None or crop_img.size == 0:
                continue
            pre = preprocess_for_ocr(crop_img)
            # Use allowlist to restrict OCR character set
            ocr_lines = reader.readtext(pre, detail=1, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            candidates: List[Tuple[str, float]] = []
            for line in ocr_lines:
                # easyocr detail=1 returns list of [bbox, text, conf]
                if not isinstance(line, (list, tuple)) or len(line) < 3:
                    continue
                text = str(line[1])
                conf = float(line[2]) if line[2] is not None else 0.0
                cleaned = clean_plate_text(text)
                if cleaned:
                    # Combine OCR confidence and heuristic score
                    combined = conf + 0.3 * score_plate_text(cleaned)
                    candidates.append((cleaned, combined))
            if candidates:
                best_raw = max(candidates, key=lambda x: x[1])[0]
                normalized = normalize_india_plate(best_raw)
                texts.append(normalized or best_raw)

        # If no detections, try OCR on full image as a last resort
        if not crops:
            try:
                import easyocr  # type: ignore
                reader_fallback = easyocr.Reader(["en"], gpu=False)
                gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                lines = reader_fallback.readtext(gray_full, detail=1, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
                cand_full: List[str] = []
                for line in lines:
                    if isinstance(line, (list, tuple)) and len(line) >= 2:
                        cand_full.append(str(line[1]))
                if cand_full:
                    texts.extend(cand_full[:2])
            except Exception:
                pass

        return render_template(
            "result.html",
            image_url=url_for("result_file", filename=annotated_name),
            boxes=[{"bbox": bbox, "conf": conf, "crop": url_for("result_file", filename=cname)} for cname, bbox, conf in crops],
            texts=texts,
            error=None,
        )

    @app.route("/uploads/<path:filename>")
    def uploaded_file(filename: str):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    @app.route("/results/<path:filename>")
    def result_file(filename: str):
        return send_from_directory(app.config["RESULTS_FOLDER"], filename)

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)


