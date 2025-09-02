# Vehicle Number Plate Detection (YOLOv11 + OCR)

Python Flask backend with YOLOv11 for license plate detection and EasyOCR for text recognition.

## Setup

1) Create and activate venv (already created as `.venv`):

```powershell
cd "C:\Users\Prajwal D P\Desktop\New folder (3)\plates"
.\.venv\Scripts\activate
```

2) Install dependencies:

```powershell
pip install -r requirements.txt
```

3) Model weights

- Place your license plate detection weights at `models\license_plate.pt`
  or set an environment variable to a custom path:

```powershell
$env:PLATE_WEIGHTS = "C:\\path\\to\\weights.pt"
```

If no custom weights are provided, the app will fall back to `yolo11n.pt` which is not trained for plates and will not detect well.

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Notes

- Upload an image, the app will save uploads to `uploads/`, draw detections to `results/`, and OCR each detected plate crop.
- EasyOCR is CPU by default; GPU can be enabled if configured.

## Optional: Google Cloud Vision OCR

For best OCR on tough images you can enable Google Cloud Vision (GCV):

1) Create a GCP project and enable Vision API.
2) Create a service account and download JSON credentials.
3) Set environment variables before running:

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\service_account.json"
$env:USE_GCV="1"
python app.py
```

If `USE_GCV` is set and credentials are valid, the app will prefer GCV OCR and fall back to EasyOCR when unavailable.

