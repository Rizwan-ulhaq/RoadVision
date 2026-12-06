"""FastAPI dashboard and API for the Parking & Traffic Monitoring System."""
from __future__ import annotations
import base64
import csv
import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .events import EventDetector
from .storage import Store

BASE = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE / "configs" / "example.yaml"
DENSE_CONFIG_PATH = BASE / "configs" / "eval_dense.yaml"
SIGN_WEIGHTS = BASE / "models" / "sign_cnn.pt"
MAX_VIDEO_FRAMES = 300

# ---------------------------------------------------------------------------
# Lazy model singletons for the live-test endpoints. Heavy models load once
# per process, on first use, so the dashboard endpoints stay fast. They live
# at module level so tests can monkeypatch the getters.
# ---------------------------------------------------------------------------
_models_lock = threading.Lock()
_detector_singleton = None
_tracker_singleton = None
_sign_singleton = None
_ocr_singleton = "unset"  # -> (engine_name, reader) or (None, None)
_dense_cfg_singleton = None
_scene_size_singleton = "unset"


def _make_detector():
    from .detection import Detector
    cfg = Config.load(CONFIG_PATH)
    return Detector(cfg.detector, cfg.confidence)


def _detector():
    global _detector_singleton
    with _models_lock:
        if _detector_singleton is None:
            _detector_singleton = _make_detector()
    return _detector_singleton


def _tracker():
    """A separate Detector instance for tracking, so BoT-SORT's persistent
    state is never mixed with single-image detection."""
    global _tracker_singleton
    with _models_lock:
        if _tracker_singleton is None:
            _tracker_singleton = _make_detector()
    return _tracker_singleton


def _sign_classifier():
    global _sign_singleton
    with _models_lock:
        if _sign_singleton is None:
            from .signs import SignClassifier
            _sign_singleton = SignClassifier(str(SIGN_WEIGHTS))
    return _sign_singleton


def _ocr():
    """(engine, reader): PaddleOCR when installed, else EasyOCR, else
    (None, None). The result — including failure — is cached."""
    global _ocr_singleton
    with _models_lock:
        if _ocr_singleton == "unset":
            from .plates import PaddleOCRReader
            reader = PaddleOCRReader()
            if reader.available:
                _ocr_singleton = ("paddleocr", reader)
            else:
                try:
                    import easyocr
                    _ocr_singleton = ("easyocr",
                                      easyocr.Reader(["en"], gpu=False, verbose=False))
                except Exception:
                    _ocr_singleton = (None, None)
    return _ocr_singleton


def _dense_cfg():
    global _dense_cfg_singleton
    if _dense_cfg_singleton is None:
        _dense_cfg_singleton = Config.load(DENSE_CONFIG_PATH)
    return _dense_cfg_singleton


def _scene_size():
    """(width, height) of the configured parking scene — the slots in
    configs/example.yaml were labelled on data/parking.jpg, so that
    image's dimensions define the scene the slot map applies to."""
    global _scene_size_singleton
    if _scene_size_singleton == "unset":
        _scene_size_singleton = None
        try:
            import cv2
            img = cv2.imread(str(BASE / "data" / "parking.jpg"))
            if img is not None:
                _scene_size_singleton = (img.shape[1], img.shape[0])
        except Exception:
            _scene_size_singleton = None
    return _scene_size_singleton


def _jpeg_b64(img):
    import cv2
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _draw_detections(img, dets):
    import cv2
    for det in dets:
        x1, y1, x2, y2 = (int(v) for v in det["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (236, 122, 31), 2)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        if det.get("track_id") is not None:
            label = f"#{det['track_id']} {label}"
        cv2.putText(img, label, (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (236, 122, 31), 2)
    return img


def create_app(config_path=CONFIG_PATH, db_path=None) -> FastAPI:
    cfg = Config.load(config_path)
    store = Store(db_path or (BASE / cfg.db_path))
    app = FastAPI(title="RoadVision — Parking and Traffic Monitoring System")
    app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")
    results_dir = BASE / "results"
    results_dir.mkdir(exist_ok=True)
    app.mount("/results", StaticFiles(directory=str(results_dir)), name="results")
    app.state.cfg, app.state.store = cfg, store

    def overview():
        totals = store.count_totals()
        counted = sum(r["n"] for r in totals)
        flow = store.flow()
        latest = flow[-1]["vehicles"] if flow else 0
        sessions = store.sessions()
        open_sessions = [s for s in sessions if s["exit_ts"] is None]
        occupied_slots = {s["slot_id"] for s in open_sessions}
        total_slots = len(cfg.slots)
        events = store.recent_events(500)
        return {
            "free_slots": total_slots - len(occupied_slots),
            "total_slots": total_slots,
            "vehicles_counted": counted,
            "congestion_level": EventDetector.congestion_level(latest, cfg.congestion_vehicle_threshold),
            "vehicles_in_view": latest,
            "active_events": len(events),
            "counts": totals,
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (BASE / "templates" / "dashboard.html").read_text(encoding="utf-8")

    @app.get("/api/overview")
    def api_overview():
        return overview()

    @app.get("/api/slots")
    def api_slots():
        sessions = store.sessions()
        open_map = {s["slot_id"]: s for s in sessions if s["exit_ts"] is None}
        out = []
        for slot in cfg.slots:
            s = open_map.get(slot.slot_id)
            out.append({"slot_id": slot.slot_id, "polygon": slot.polygon,
                        "occupied": s is not None,
                        "track_id": s["track_id"] if s else None,
                        "plate": s["plate"] if s else None,
                        "entry_ts": s["entry_ts"] if s else None})
        return out

    @app.get("/api/counts")
    def api_counts(class_name: str = Query(""), direction: str = Query("")):
        rows = store.count_totals()
        if class_name:
            rows = [r for r in rows if r["class_name"] == class_name]
        if direction:
            rows = [r for r in rows if r["direction"] == direction]
        return rows

    @app.get("/api/flow")
    def api_flow():
        return store.flow()

    @app.get("/api/plates")
    def api_plates(q: str = Query("")):
        return store.search_plates(q)

    @app.get("/api/events")
    def api_events(severity: str = Query("")):
        rows = store.recent_events(200)
        if severity:
            rows = [r for r in rows if r["severity"] == severity]
        return rows

    @app.get("/api/forecast")
    def api_forecast():
        flow = [r["vehicles"] for r in store.flow()]
        fc_file = BASE / "results" / "forecast_eval.json"
        saved = json.loads(fc_file.read_text()) if fc_file.exists() else None
        if len(flow) >= 40:
            from .forecasting import FlowForecaster
            forecaster = FlowForecaster(epochs=30)
            metrics = forecaster.fit_evaluate(flow)
            return {"source": "recorded flow", **metrics}
        if saved:
            return {"source": "evaluation run on the recorded-pattern series",
                    "mae": saved["mae"], "rmse": saved["rmse"],
                    "baseline_mae": saved["baseline_mae"],
                    "baseline_rmse": saved["baseline_rmse"],
                    "actual": saved.get("actual", []),
                    "predicted": saved.get("predicted", [])}
        return {"source": None, "message": "Not enough flow data recorded yet."}

    @app.get("/api/intersection")
    def api_intersection():
        queues = store.latest_queues()
        from .signals import recommend_green_times
        recommendation = recommend_green_times(queues) if queues else {}
        violations = [e for e in store.recent_events(200)
                      if e["type"] == "red_light_violation"]
        return {"signal": store.latest_signal(),
                "queues": queues,
                "recommended_green_s": recommendation,
                "violations": violations,
                "note": "Timing values are recommendations from recorded queues. "
                        "RoadVision does not control real signals."}

    @app.get("/api/signs")
    def api_signs(q: str = Query("")):
        return store.signs(q)

    @app.get("/api/export/signs.csv")
    def export_signs():
        return csv_response(store.signs(""),
                            ["ts", "label", "class_id", "confidence", "uncertain", "scene"])

    def csv_response(rows, fields):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})
        return PlainTextResponse(buf.getvalue(), media_type="text/csv")

    @app.get("/api/export/counts.csv")
    def export_counts():
        return csv_response(store.count_totals(), ["class_name", "direction", "n"])

    @app.get("/api/export/plates.csv")
    def export_plates():
        return csv_response(store.search_plates(""),
                            ["track_id", "plate", "confidence", "uncertain", "ts"])

    @app.get("/api/export/events.csv")
    def export_events():
        return csv_response(store.recent_events(500),
                            ["ts", "type", "severity", "track_id", "detail"])

    # -- live-test endpoints: run the real modules on a user upload -------
    def read_image(file: UploadFile):
        import cv2
        import numpy as np
        data = file.file.read()
        if not data:
            raise HTTPException(400, "The uploaded file is empty.")
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "That file could not be read as an image. "
                                     "Please upload a JPG or PNG photo.")
        return img

    @app.post("/api/test/parking-image")
    def test_parking_image(file: UploadFile = File(...)):
        img = read_image(file)
        detector = _detector()
        with _models_lock:
            dets = detector.detect(img, imgsz=1280)
        annotated = _draw_detections(img.copy(), dets)
        h, w = img.shape[:2]
        scene = _scene_size()
        scene_match = scene is not None and (w, h) == scene
        slots_out, note = None, None
        if scene_match:
            import cv2
            from .parking import SlotOccupancy
            occupancy = SlotOccupancy(cfg.slots).evaluate(dets)
            slots_out = []
            for slot in cfg.slots:
                tid = occupancy[slot.slot_id]
                colour = (37, 51, 220) if tid is not None else (62, 163, 29)
                pts = [tuple(p) for p in slot.polygon]
                for i in range(len(pts)):
                    cv2.line(annotated, pts[i], pts[(i + 1) % len(pts)], colour, 2)
                cv2.putText(annotated, slot.slot_id, (pts[0][0] + 4, pts[0][1] + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                slots_out.append({"slot_id": slot.slot_id,
                                  "occupied": tid is not None,
                                  "track_id": tid})
            note = ("This image matches the configured parking scene, so slot "
                    "occupancy was evaluated against the configured slot map.")
        else:
            note = (f"This image is {w}x{h}; the configured slot map applies to "
                    f"the configured camera view"
                    + (f" ({scene[0]}x{scene[1]})." if scene else ".")
                    + " Detection results only — no slot occupancy for this image.")
        return {"vehicles_detected": len(dets),
                "detections": [{"class_name": d["class_name"],
                                "confidence": round(d["confidence"], 3),
                                "box": [round(v) for v in d["box"]]} for d in dets],
                "scene_match": scene_match,
                "slots": slots_out,
                "note": note,
                "image": _jpeg_b64(annotated)}

    @app.post("/api/test/traffic-image")
    def test_traffic_image(file: UploadFile = File(...)):
        img = read_image(file)
        detector = _detector()
        with _models_lock:
            dets = detector.detect(img, imgsz=1280)
        by_class = {}
        for d in dets:
            by_class[d["class_name"]] = by_class.get(d["class_name"], 0) + 1
        return {"vehicles_detected": len(dets),
                "by_class": by_class,
                "detections": [{"class_name": d["class_name"],
                                "confidence": round(d["confidence"], 3),
                                "box": [round(v) for v in d["box"]]} for d in dets],
                "image": _jpeg_b64(_draw_detections(img.copy(), dets))}

    @app.post("/api/test/traffic-video")
    def test_traffic_video(file: UploadFile = File(...)):
        import cv2
        from .counting import LineCounter
        from .geometry import bbox_center
        data = file.file.read()
        if not data:
            raise HTTPException(400, "The uploaded file is empty.")
        fd, path = tempfile.mkstemp(suffix=".mp4")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise HTTPException(400, "That file could not be opened as a video. "
                                         "Please upload an MP4 clip.")
            dense = _dense_cfg()
            tracker = _tracker()
            counter, line = None, None
            frames = total_dets = 0
            last_frame, last_dets = None, []
            while frames < MAX_VIDEO_FRAMES:
                ok, frame = cap.read()
                if not ok:
                    break
                fh_, fw = frame.shape[:2]
                if counter is None:
                    sx, sy = fw / 1280.0, fh_ / 720.0
                    line = [[int(dense.counting_line[0][0] * sx),
                             int(dense.counting_line[0][1] * sy)],
                            [int(dense.counting_line[1][0] * sx),
                             int(dense.counting_line[1][1] * sy)]]
                    counter = LineCounter(line, dense.direction_names)
                with _models_lock:
                    dets = tracker.track(frame, dense.tracker, imgsz=640)
                for det in dets:
                    if det["track_id"] is not None:
                        counter.update(det["track_id"], det["class_name"],
                                       bbox_center(det["box"]))
                total_dets += len(dets)
                last_frame, last_dets = frame, dets
                frames += 1
            cap.release()
            if frames == 0 or last_frame is None:
                raise HTTPException(400, "No frames could be read from that video.")
            annotated = _draw_detections(last_frame.copy(), last_dets)
            cv2.line(annotated, tuple(line[0]), tuple(line[1]), (37, 51, 220), 2)
            cv2.putText(annotated, "counting line", (line[0][0] + 6, line[0][1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (37, 51, 220), 2)
            return {"frames_processed": frames,
                    "frames_capped": frames >= MAX_VIDEO_FRAMES,
                    "detections": total_dets,
                    "counts": counter.totals(),
                    "counts_detail": [{"class_name": c, "direction": d, "n": n}
                                      for (c, d), n in sorted(counter.counts.items())],
                    "note": f"Processed at imgsz 640 with the dense-scene counting "
                            f"line scaled to this frame; at most {MAX_VIDEO_FRAMES} "
                            "frames are processed per upload.",
                    "image": _jpeg_b64(annotated)}
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    @app.post("/api/test/plate-image")
    def test_plate_image(file: UploadFile = File(...)):
        import cv2
        from .plates import PlateVoter, clean_plate_text
        img = read_image(file)
        engine, reader = _ocr()
        base = {"image": _jpeg_b64(img), "engine": engine}
        if engine is None:
            return {**base, "found": False,
                    "message": "No OCR engine is available on this server "
                               "(neither PaddleOCR nor EasyOCR is installed), so "
                               "the plate could not be read. Nothing was logged."}
        with _models_lock:
            if engine == "paddleocr":
                got = reader.read(img)
                reads = [got] if got else []
            else:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                reads = [(text, float(conf))
                         for _, text, conf in reader.readtext(rgb)]
        voter = PlateVoter(confidence_threshold=0.70, min_votes=1)
        for text, conf in reads:
            cleaned = clean_plate_text(text)
            if len(cleaned) >= 4 and any(ch.isdigit() for ch in cleaned):
                voter.add(-1, text, conf)
        result = voter.result(-1)
        if not result:
            return {**base, "found": False,
                    "message": "No plate-like text was read in this image "
                               "(a read needs at least 4 characters including a "
                               "digit). Nothing was logged."}
        store.add_plate(-1, result["plate"], result["confidence"],
                        result["uncertain"], time.time())
        return {**base, "found": True, "plate": result["plate"],
                "confidence": result["confidence"],
                "uncertain": result["uncertain"], "votes": result["votes"],
                "message": "Read logged to the plate list below."}

    @app.post("/api/test/sign-image")
    def test_sign_image(file: UploadFile = File(...)):
        import cv2
        from .signs import propose_sign_regions
        img = read_image(file)
        clf = _sign_classifier()
        if not clf.trained:
            return {"found": False,
                    "message": "The trained sign classifier weights "
                               "(models/sign_cnn.pt) are not available on this "
                               "server, so the image could not be classified.",
                    "image": _jpeg_b64(img)}
        proposals = propose_sign_regions(img)
        annotated = img.copy()
        if proposals:
            box = max(proposals, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            pad = int(0.15 * max(box[2] - box[0], box[3] - box[1]))
            x1 = max(0, box[0] - pad); y1 = max(0, box[1] - pad)
            x2 = min(img.shape[1], box[2] + pad); y2 = min(img.shape[0], box[3] + pad)
            crop = img[y1:y2, x1:x2]
            crop_used = "detected sign region (red-rim proposal)"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (236, 122, 31), 2)
        else:
            h, w = img.shape[:2]
            side = min(h, w)
            x1, y1 = (w - side) // 2, (h - side) // 2
            crop = img[y1:y1 + side, x1:x1 + side]
            crop_used = "centre crop (no sign-like region was detected)"
        with _models_lock:
            top3 = clf.predict_topk(crop, k=3)
        best = top3[0]
        store.add_sign(time.time(), best["label"], best["class_id"],
                       best["confidence"], best["uncertain"], scene="Live test")
        return {"found": True, "label": best["label"],
                "class_id": best["class_id"],
                "confidence": best["confidence"],
                "uncertain": best["uncertain"],
                "top3": top3, "crop_used": crop_used,
                "message": "Read logged to the sign list below.",
                "image": _jpeg_b64(annotated)}

    @app.post("/api/test/signal-image")
    def test_signal_image(file: UploadFile = File(...)):
        import cv2
        from .signals import classify_signal_crop, propose_signal_housing
        img = read_image(file)
        proposed = propose_signal_housing(img)
        annotated = img.copy()
        if proposed:
            crop, (x0, y0, x1, y1) = proposed
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (236, 122, 31), 2)
            housing_found = True
        else:
            crop, housing_found = img, False
        state, score = classify_signal_crop(crop)
        store.log_signal(time.time(), state, score)
        return {"state": state, "score": score,
                "housing_found": housing_found,
                "note": ("The lit lamp was located and the housing crop around "
                         "it was classified." if housing_found else
                         "No lamp-like region was found, so the whole image "
                         "was classified."),
                "message": "Result logged — the Intersection view now shows "
                           "this as the latest signal state.",
                "image": _jpeg_b64(annotated)}

    @app.websocket("/ws/stats")
    async def ws_stats(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await ws.send_json(overview())
                import asyncio
                await asyncio.sleep(2)
        except Exception:
            return

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
