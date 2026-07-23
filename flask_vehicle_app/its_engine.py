from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


CLASS_NAMES = ["truck", "car", "van", "bus"]
CLASS_COLORS = {
    0: (80, 80, 220),
    1: (220, 160, 80),
    2: (120, 200, 80),
    3: (50, 180, 240),
}


@dataclass
class ProcessingResult:
    output_path: str
    avg_fps: float
    metadata: Dict


class CameraCalibrator:
    def __init__(self, image_shape: Tuple[int, int]):
        self.image_shape = image_shape
        self.homography_matrix = None
        self.pixels_per_meter = 1.0

    def set_ground_plane_reference(self, ref_points_image, ref_points_world):
        if len(ref_points_image) != 4 or len(ref_points_world) != 4:
            raise ValueError("Require exactly 4 image and 4 world points")
        pts_src = np.array(ref_points_image, dtype=np.float32)
        pts_dst = np.array(ref_points_world, dtype=np.float32)
        self.homography_matrix, _ = cv2.findHomography(pts_src, pts_dst)

        d_pix = np.linalg.norm(np.array(ref_points_image[0]) - np.array(ref_points_image[1]))
        d_world = np.linalg.norm(np.array(ref_points_world[0]) - np.array(ref_points_world[1]))
        self.pixels_per_meter = d_pix / (d_world + 1e-6)

    def image_to_world(self, point_image):
        if self.homography_matrix is None:
            return np.array([point_image[0] / self.pixels_per_meter, point_image[1] / self.pixels_per_meter])

        pt = np.array([point_image[0], point_image[1], 1.0]).reshape(3, 1)
        pt_world = self.homography_matrix @ pt
        pt_world = pt_world / (pt_world[2] + 1e-6)
        return pt_world[:2].flatten()


class TrackSpeedEstimator:
    def __init__(self, calibrator: CameraCalibrator, fps: float = 30.0, smoothing_frames: int = 5):
        self.calibrator = calibrator
        self.fps = max(1.0, float(fps))
        self.smoothing_frames = max(2, smoothing_frames)
        self.track_history: Dict[int, List[Dict]] = {}
        self.track_speeds: Dict[int, List[float]] = {}

    def update_track(self, track_id: int, centroid_image: Tuple[float, float], frame_idx: int):
        centroid_world = self.calibrator.image_to_world(centroid_image)
        self.track_history.setdefault(track_id, []).append(
            {
                "frame": frame_idx,
                "centroid_world": centroid_world,
            }
        )
        if len(self.track_history[track_id]) > self.smoothing_frames * 2:
            self.track_history[track_id].pop(0)

    def estimate_speed(self, track_id: int, time_window_frames: int = 5) -> float:
        history = self.track_history.get(track_id, [])
        if len(history) < 2:
            return 0.0

        if len(history) >= time_window_frames:
            p0 = history[-time_window_frames]
            p1 = history[-1]
        else:
            p0 = history[0]
            p1 = history[-1]

        delta_frames = p1["frame"] - p0["frame"]
        if delta_frames <= 0:
            return 0.0

        d_world = np.linalg.norm(p1["centroid_world"] - p0["centroid_world"])
        dt_seconds = delta_frames / self.fps
        speed_ms = d_world / (dt_seconds + 1e-6)
        return speed_ms * 3.6

    def update_speed(self, track_id: int) -> float:
        speed = self.estimate_speed(track_id)
        self.track_speeds.setdefault(track_id, []).append(speed)
        if len(self.track_speeds[track_id]) > self.smoothing_frames * 3:
            self.track_speeds[track_id].pop(0)
        return speed

    def get_smoothed_speed(self, track_id: int) -> float:
        values = self.track_speeds.get(track_id, [])
        if not values:
            return 0.0
        return float(np.mean(values[-self.smoothing_frames :]))


class VehicleInferenceEngine:
    def __init__(self, model_path: str | Path, class_names: List[str] | None = None):
        self.model_path = str(model_path)
        self.class_names = class_names or CLASS_NAMES
        self._model = None

    @staticmethod
    def auto_device() -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @property
    def model(self):
        if self._model is None:
            self._model = YOLO(self.model_path)
        return self._model

    def _draw_counter_overlay(self, frame: np.ndarray, boxes, scores, classes, fps: float | None = None):
        out = frame.copy()
        overlay = out.copy()
        counts = {idx: 0 for idx in range(len(self.class_names))}
        h, _ = frame.shape[:2]

        for box, score, cls in zip(boxes, scores, classes):
            cls = int(cls)
            x1, y1, x2, y2 = [int(v) for v in box]
            counts[cls] = counts.get(cls, 0) + 1
            color = CLASS_COLORS.get(cls, (200, 200, 200))

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            label_name = self.class_names[cls] if cls < len(self.class_names) else str(cls)
            label = f"{label_name} {float(score):.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, max(0, y1 - 24)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(out, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        out = cv2.addWeighted(overlay, 0.15, out, 0.85, 0)

        counts_text = " ".join([f"{self.class_names[i]}:{counts.get(i, 0)}" for i in range(len(self.class_names))])
        cv2.putText(out, counts_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        if fps is not None:
            cv2.putText(out, f"FPS: {fps:.1f}", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        return out, counts

    def _convert_to_web_video(self, output_path: str | Path) -> str:
        """Convert to H.264/AAC MP4 for reliable browser playback when ffmpeg is available."""
        src = Path(output_path)
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None or src.suffix.lower() != ".mp4":
            return str(src)

        web_path = src.with_name(f"{src.stem}_web.mp4")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(web_path),
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return str(web_path)
        except Exception:
            return str(src)

    def process_counter_image(
        self,
        image_path: str | Path,
        output_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str | None = None,
    ) -> ProcessingResult:
        device = device or self.auto_device()
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError("Unable to read image file")

        t0 = time.time()
        result = self.model.predict(source=image, conf=conf, iou=iou, device=device, verbose=False)[0]
        t1 = time.time()

        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
        scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.empty((0,))
        classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else np.empty((0,), dtype=int)

        vis, counts = self._draw_counter_overlay(image, boxes, scores, classes, fps=1.0 / max(1e-6, t1 - t0))
        cv2.imwrite(str(output_path), vis)

        total = int(len(classes))
        metadata = {
            "mode": "image",
            "device": device,
            "total_vehicles": total,
            "class_counts": {self.class_names[i]: int(counts.get(i, 0)) for i in range(len(self.class_names))},
        }
        return ProcessingResult(str(output_path), avg_fps=1.0 / max(1e-6, t1 - t0), metadata=metadata)

    def process_counter_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str | None = None,
    ) -> ProcessingResult:
        device = device or self.auto_device()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file")

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps_in, (width, height))

        frame_count = 0
        running_counts = {idx: 0 for idx in range(len(self.class_names))}
        fps_values = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                t0 = time.time()
                result = self.model.predict(source=frame, conf=conf, iou=iou, device=device, verbose=False)[0]
                t1 = time.time()

                boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
                scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.empty((0,))
                classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else np.empty((0,), dtype=int)

                vis, frame_counts = self._draw_counter_overlay(
                    frame,
                    boxes,
                    scores,
                    classes,
                    fps=1.0 / max(1e-6, t1 - t0),
                )
                out.write(vis)

                for k, v in frame_counts.items():
                    running_counts[k] = running_counts.get(k, 0) + int(v)

                fps_values.append(1.0 / max(1e-6, t1 - t0))
                frame_count += 1
        finally:
            cap.release()
            out.release()

        avg_fps = float(np.mean(fps_values)) if fps_values else 0.0
        metadata = {
            "mode": "video",
            "device": device,
            "frames_processed": frame_count,
            "avg_count_per_frame": {
                self.class_names[i]: round((running_counts.get(i, 0) / max(1, frame_count)), 2)
                for i in range(len(self.class_names))
            },
        }
        web_output_path = self._convert_to_web_video(output_path)
        metadata["web_optimized"] = web_output_path != str(output_path)
        return ProcessingResult(web_output_path, avg_fps=avg_fps, metadata=metadata)

    def process_speed_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str | None = None,
    ) -> ProcessingResult:
        device = device or self.auto_device()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file")

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps_in, (width, height))

        calibrator = CameraCalibrator(image_shape=(height, width))
        ref_img = [(width // 4, height // 2), (3 * width // 4, height // 2), (width // 10, height), (9 * width // 10, height)]
        ref_world = [(0, 0), (10, 0), (0, 30), (10, 30)]
        calibrator.set_ground_plane_reference(ref_img, ref_world)
        speed_estimator = TrackSpeedEstimator(calibrator, fps=fps_in)

        frame_idx = 0
        fps_values = []
        max_speed = 0.0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                t0 = time.time()
                results = self.model.track(
                    source=frame,
                    persist=True,
                    conf=conf,
                    iou=iou,
                    device=device,
                    verbose=False,
                )
                t1 = time.time()
                fps_values.append(1.0 / max(1e-6, t1 - t0))

                vis = frame.copy()

                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.int().cpu().numpy().tolist()
                    classes = results[0].boxes.cls.int().cpu().numpy().tolist()

                    for box, track_id, cls in zip(boxes, track_ids, classes):
                        x1, y1, x2, y2 = box
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                        speed_estimator.update_track(int(track_id), (cx, cy), frame_idx)
                        speed_estimator.update_speed(int(track_id))
                        speed = speed_estimator.get_smoothed_speed(int(track_id))
                        max_speed = max(max_speed, speed)

                        x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
                        color = CLASS_COLORS.get(int(cls), (180, 180, 180))
                        cv2.rectangle(vis, (x1i, y1i), (x2i, y2i), color, 2)

                        class_name = self.class_names[int(cls)] if int(cls) < len(self.class_names) else str(cls)
                        label = f"ID:{track_id} {class_name} {speed:.1f} km/h"
                        cv2.putText(vis, label, (x1i, max(18, y1i - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.putText(vis, f"FPS: {fps_values[-1]:.1f}", (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                out.write(vis)
                frame_idx += 1
        finally:
            cap.release()
            out.release()

        avg_fps = float(np.mean(fps_values)) if fps_values else 0.0
        metadata = {
            "mode": "speed_video",
            "device": device,
            "frames_processed": frame_idx,
            "max_speed_kmh": round(float(max_speed), 2),
        }
        web_output_path = self._convert_to_web_video(output_path)
        metadata["web_optimized"] = web_output_path != str(output_path)
        return ProcessingResult(web_output_path, avg_fps=avg_fps, metadata=metadata)


def timestamped_name(prefix: str, original_name: str) -> str:
    stem = Path(original_name).stem
    suffix = Path(original_name).suffix.lower()
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem)
    return f"{prefix}_{safe_stem}_{int(time.time())}{suffix}"


def ensure_dir(path: str | Path):
    os.makedirs(path, exist_ok=True)
