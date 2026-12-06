"""Interchangeable detector backends built on Ultralytics.

YOLOv8, YOLO11 and RT-DETR are all served through the same interface:
RT-DETR weights load through Ultralytics' RTDETR class, the YOLO
families through YOLO. Vehicle classes follow the COCO naming used by
the pretrained weights.
"""
from __future__ import annotations

BACKENDS = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolo11m": "yolo11m.pt",
    "rtdetr-l": "rtdetr-l.pt",
    "rtdetr-x": "rtdetr-x.pt",
}
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


class Detector:
    def __init__(self, backend="yolov8n", confidence=0.35):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend '{backend}'. Choose from {sorted(BACKENDS)}")
        self.backend = backend
        self.confidence = confidence
        weights = BACKENDS[backend]
        if backend.startswith("rtdetr"):
            from ultralytics import RTDETR
            self.model = RTDETR(weights)
        else:
            from ultralytics import YOLO
            self.model = YOLO(weights)
        self.names = self.model.names

    def detect(self, frame, imgsz=640):
        """Returns a list of detection dicts (vehicles only)."""
        results = self.model.predict(frame, conf=self.confidence, imgsz=imgsz,
                                     verbose=False)[0]
        out = []
        for box in results.boxes:
            cls = self.names[int(box.cls[0])]
            if cls not in VEHICLE_CLASSES:
                continue
            out.append({"box": [float(v) for v in box.xyxy[0]],
                        "class_name": cls,
                        "confidence": float(box.conf[0]),
                        "track_id": None})
        return out

    def track(self, frame, tracker="botsort.yaml", imgsz=640):
        """Detection + BoT-SORT tracking. Detections gain a track_id."""
        results = self.model.track(frame, conf=self.confidence, tracker=tracker,
                                   imgsz=imgsz, persist=True, verbose=False)[0]
        out = []
        if results.boxes is None or results.boxes.id is None:
            return out
        for box, tid in zip(results.boxes, results.boxes.id):
            cls = self.names[int(box.cls[0])]
            if cls not in VEHICLE_CLASSES:
                continue
            out.append({"box": [float(v) for v in box.xyxy[0]],
                        "class_name": cls,
                        "confidence": float(box.conf[0]),
                        "track_id": int(tid)})
        return out
