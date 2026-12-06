#!/usr/bin/env python3
"""Detector re-benchmark (second evaluation round).

Protocol
- Footage: data/traffic_dense.mp4 (1280x720 highway, elevated oblique
  view) as the primary benchmark, plus the original data/traffic.mp4
  (768x432 overhead parking view) on the same 30 frames the first build
  used, for continuity.
- Threshold tuning: confidence is swept for yolov8s on a validation
  portion of the dense video (frames 0-140, every 10th frame) and the
  winning value is frozen for every benchmark run below. The tuning
  criterion is total vehicle detections on the validation frames; there
  is no labelled ground truth for these clips, so detections are a
  count, not an accuracy.
- Benchmark frames are disjoint from the validation frames: dense
  frames 150-440 (every 10th, 30 frames); original frames as in the
  first build (every 10th from the start, 30 frames).
- Every run records model, confidence, imgsz, frame count, FPS and
  detections. Output: results/detector_benchmark.json, including the
  first build's numbers verbatim as the earlier baseline.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"

FIRST_BUILD = {
    "yolov8n": {"frames": 30, "fps": 1.12, "mean_detections_per_frame": 0.17, "total_detections": 5},
    "yolo11n": {"frames": 30, "fps": 1.1, "mean_detections_per_frame": 0.0, "total_detections": 0},
    "rtdetr-l": {"frames": 30, "fps": 0.1, "mean_detections_per_frame": 1.1, "total_detections": 33},
    "settings": {"confidence": 0.35, "imgsz": 640, "video": "data/traffic.mp4"},
}


def frames_from_video(path, start=0, step=10, limit=30):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames, idx = [], 0
    while len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= start and (idx - start) % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def run_backend(backend, frames, confidence, imgsz):
    from parktraffic.detection import Detector
    det = Detector(backend, confidence=confidence)
    counts, t0 = [], time.time()
    for frame in frames:
        counts.append(len(det.detect(frame, imgsz=imgsz)))
    elapsed = time.time() - t0
    out = {"frames": len(frames), "confidence": confidence, "imgsz": imgsz,
           "fps": round(len(frames) / elapsed, 2),
           "mean_detections_per_frame": round(float(np.mean(counts)), 2),
           "total_detections": int(sum(counts))}
    print(backend, imgsz, out, flush=True)
    return out


def tune_threshold(validation_frames):
    results = {}
    for conf in (0.20, 0.25, 0.30, 0.35, 0.45):
        r = run_backend("yolov8s", validation_frames, conf, 640)
        results[str(conf)] = r["total_detections"]
    best = max(results, key=lambda k: results[k])
    return float(best), results


def main():
    dense = BASE / "data" / "traffic_dense.mp4"
    original = BASE / "data" / "traffic.mp4"
    validation = frames_from_video(dense, start=0, step=10, limit=15)
    frozen_conf, tuning = tune_threshold(validation)
    print("frozen confidence:", frozen_conf, tuning, flush=True)

    dense_frames = frames_from_video(dense, start=150, step=10, limit=30)
    dense_out = {}
    for backend in ("yolov8n", "yolov8s", "yolov8m",
                    "yolo11n", "yolo11s", "yolo11m", "rtdetr-l"):
        dense_out[backend] = run_backend(backend, dense_frames, frozen_conf, 640)
    for backend in ("yolov8n", "yolov8s", "yolov8m"):
        dense_out[f"{backend}@1280"] = run_backend(backend, dense_frames, frozen_conf, 1280)

    orig_frames = frames_from_video(original, start=0, step=10, limit=30)
    orig_out = {}
    for backend in ("yolov8n", "yolov8s", "yolov8m",
                    "yolo11n", "yolo11s", "yolo11m", "rtdetr-l"):
        orig_out[backend] = run_backend(backend, orig_frames, frozen_conf, 640)
    orig_out["yolov8s@1280"] = run_backend("yolov8s", orig_frames, frozen_conf, 1280)

    out = {
        "settings": {
            "frozen_confidence": frozen_conf,
            "threshold_tuning": {
                "model": "yolov8s", "imgsz": 640,
                "validation_frames": "data/traffic_dense.mp4 frames 0-140, every 10th (15 frames)",
                "criterion": "total vehicle detections on validation frames (no labelled ground truth available)",
                "detections_by_confidence": tuning,
            },
            "hardware": "shared CPU only (same machine as the first build)",
        },
        "dense_video": {
            "video": "data/traffic_dense.mp4 (1280x720, 471 frames, elevated oblique highway view)",
            "frames": "30 frames, every 10th from frame 150 (disjoint from validation)",
            "results": dense_out,
        },
        "original_video": {
            "video": "data/traffic.mp4 (768x432, 377 frames, overhead parking view)",
            "frames": "30 frames, every 10th from the start (same frames as the first build)",
            "results": orig_out,
        },
        "first_build_baseline": FIRST_BUILD,
    }
    (RESULTS / "detector_benchmark.json").write_text(json.dumps(out, indent=2))
    print("wrote results/detector_benchmark.json")


if __name__ == "__main__":
    main()
