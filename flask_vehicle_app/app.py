from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from its_engine import CLASS_NAMES, VehicleInferenceEngine, ensure_dir, timestamped_name


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
OUTPUT_DIR = STATIC_DIR / "outputs"
MODEL_PATH = BASE_DIR.parent / "models" / "best_copy.pt"

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "its-web-demo-secret")
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024

ensure_dir(UPLOAD_DIR)
ensure_dir(OUTPUT_DIR)

engine = VehicleInferenceEngine(model_path=MODEL_PATH, class_names=CLASS_NAMES)


def _suffix(filename: str) -> str:
    return Path(filename).suffix.lower()


def _is_image(filename: str) -> bool:
    return _suffix(filename) in ALLOWED_IMAGE_EXTENSIONS


def _is_video(filename: str) -> bool:
    return _suffix(filename) in ALLOWED_VIDEO_EXTENSIONS


def _save_upload(file_storage, prefix: str) -> Path:
    filename = secure_filename(file_storage.filename or "upload.bin")
    saved_name = timestamped_name(prefix, filename)
    save_path = UPLOAD_DIR / saved_name
    file_storage.save(save_path)
    return save_path


def _relative_static(path: Path) -> str:
    return f"{path.relative_to(STATIC_DIR).as_posix()}"


@app.get("/")
def index():
    return render_template("index.html", class_names=CLASS_NAMES)


@app.post("/vehicle-counter")
def vehicle_counter():
    upload = request.files.get("vehicle_counter_file")
    if upload is None or not upload.filename:
        flash("Upload an image or video for Vehicle Counter.", "error")
        return redirect(url_for("index"))

    saved_input = _save_upload(upload, prefix="counter_in")
    ext = _suffix(saved_input.name)

    try:
        if _is_image(saved_input.name):
            output_name = timestamped_name("counter_out", saved_input.name)
            output_path = OUTPUT_DIR / output_name
            result = engine.process_counter_image(saved_input, output_path)
            preview_type = "image"
        elif _is_video(saved_input.name):
            output_name = timestamped_name("counter_out", Path(saved_input.stem + ".mp4").name)
            output_path = OUTPUT_DIR / output_name
            result = engine.process_counter_video(saved_input, output_path)
            preview_type = "video"
        else:
            flash(f"Unsupported file type: {ext}", "error")
            return redirect(url_for("index"))
    except Exception as exc:
        flash(f"Vehicle Counter failed: {exc}", "error")
        return redirect(url_for("index"))

    return render_template(
        "index.html",
        class_names=CLASS_NAMES,
        counter_result={
            "preview_type": preview_type,
            "output_url": url_for("static", filename=_relative_static(Path(result.output_path))),
            "avg_fps": round(result.avg_fps, 2),
            "metadata": result.metadata,
        },
    )


@app.post("/speed-estimator")
def speed_estimator():
    upload = request.files.get("speed_estimator_file")
    if upload is None or not upload.filename:
        flash("Upload a video for Speed Estimator.", "error")
        return redirect(url_for("index"))

    if not _is_video(upload.filename):
        flash("Speed Estimator accepts video only (.mp4, .mov, .avi, .mkv, .m4v).", "error")
        return redirect(url_for("index"))

    saved_input = _save_upload(upload, prefix="speed_in")

    try:
        output_name = timestamped_name("speed_out", Path(saved_input.stem + ".mp4").name)
        output_path = OUTPUT_DIR / output_name
        result = engine.process_speed_video(saved_input, output_path)
    except Exception as exc:
        flash(f"Speed Estimator failed: {exc}", "error")
        return redirect(url_for("index"))

    return render_template(
        "index.html",
        class_names=CLASS_NAMES,
        speed_result={
            "preview_type": "video",
            "output_url": url_for("static", filename=_relative_static(Path(result.output_path))),
            "avg_fps": round(result.avg_fps, 2),
            "metadata": result.metadata,
        },
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
