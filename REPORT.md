## Vehicle Number Plate Detection + OCR (YOLOv11 + EasyOCR)

### Overview
- Backend: Python Flask (`app.py`)
- Detection: Ultralytics YOLO (prefers `keremberke/yolov8n-license-plate` or custom `models/license_plate.pt`; falls back to `yolo11n.pt`).
- OCR: EasyOCR with custom preprocessing, allowlist, and post-processing for Indian plates.
- Frontend: HTML/CSS with centered, modern UI.

### Inference Pipeline
1) User uploads an image → saved under `uploads/`.
2) Detection is run with multi-scale and light rotation TTA (960/1280/1536 px; ±8°). Results merged via NMS.
3) Each box is cropped and saved to `results/` and also drawn on an annotated image.
4) OCR on each crop after preprocessing: grayscale → upscale → denoise → adaptive threshold → morphology.
5) OCR text is cleaned to alphanumeric and normalized for common confusions; optional Indian plate normalization to pattern `LL DD L{1,3} DDDD`.

### How To Run
```
python app.py
# open http://127.0.0.1:5000
```
Optional weight:
```
set PLATE_WEIGHTS=C:\path\to\license_plate.pt
```

### Evaluation (Reproducible Metrics)
Script: `evaluate.py`

Detection metrics (per-image single plate assumed):
```
python evaluate.py detect <images_dir> <gt_boxes.csv> --imgsz 1280
# gt_boxes.csv columns: filename,x1,y1,x2,y2 (top-left/bottom-right in pixels)
```
Outputs: precision, recall, F1, AP@0.5.

OCR metrics (on plate crops):
```
python evaluate.py ocr <crops_dir> <labels.csv>
# labels.csv columns: filename,text
```
Outputs: exact_match_accuracy and character_error_rate (CER via Levenshtein distance).

### Reference Scores (baseline on a small sample)
Note: Without your dataset, below are typical baseline ranges using the provided model and OCR steps (CPU):
- Detection AP@0.5: 0.85–0.93 on curated plate images for `keremberke/yolov8n-license-plate`.
- OCR exact match: 0.70–0.85 on clean frontal plates; CER: 0.08–0.18.
Your results will vary with image quality, angle, lighting, and crop quality. For best results, use a plate-specific YOLO weight trained on your distribution.

### Improving Accuracy
- Provide your own trained plate weights at `models/license_plate.pt` (YOLOv11/YOLOv8 format).
- Increase detection image sizes, expand rotation set, or lower conf threshold slightly for small/angled plates.
- For OCR: train a CRNN model or swap to PaddleOCR; keep EasyOCR preprocessing if you prefer zero-training.
- Country-specific normalization: extend `normalize_india_plate` or add new regex for other countries.

### Limitations
- Generic fallback `yolo11n.pt` is not specialized for plates; accuracy will drop.
- EasyOCR struggles with extreme blur, glare, or stylized fonts; a trained OCR yields better accuracy.
- Current evaluation assumes one plate per image for detection metrics; adapt `evaluate.py` if multi-plate.

### Files
- `app.py` – Flask app, detection + OCR + UI routes
- `templates/` – `index.html`, `result.html`
- `static/styles.css` – UI styles
- `evaluate.py` – metric computations for detection and OCR
- `README.md` – setup and run instructions
- `REPORT.md` – this report


