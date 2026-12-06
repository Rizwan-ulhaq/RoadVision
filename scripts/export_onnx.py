#!/usr/bin/env python3
"""Export a detector backend to ONNX for edge deployment."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.detection import BACKENDS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="yolov8n", choices=sorted(BACKENDS))
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    if args.backend.startswith("rtdetr"):
        from ultralytics import RTDETR
        model = RTDETR(BACKENDS[args.backend])
    else:
        from ultralytics import YOLO
        model = YOLO(BACKENDS[args.backend])
    out = model.export(format="onnx", imgsz=args.imgsz)
    print(f"Exported: {out}")
