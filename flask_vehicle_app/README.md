# ITS Flask Web App

This Flask app wraps your YOLO model into two traffic workflows:

1. Vehicle Counter
- Input: image or video
- Output: annotated image/video with per-class counts

2. Vehicle Speed Estimator
- Input: video only
- Output: annotated video with per-track speed labels (km/h)

## Project Layout

- `app.py` - Flask routes and upload handling
- `its_engine.py` - YOLO inference pipelines for count and speed features
- `templates/index.html` - UI page
- `static/css/styles.css` - styling
- `static/uploads/` - uploaded files
- `static/outputs/` - generated result files

## Quick Start

1. Create/activate your Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

4. Open:

- `http://127.0.0.1:5000`

## Model Path

The app uses this model by default:

- `../models/best_copy.pt`

If needed, update `MODEL_PATH` in `app.py`.

## Notes

- Speed estimation quality depends on camera calibration and perspective assumptions.
- The default calibration points are generic and should be tuned for your specific road camera scene.
