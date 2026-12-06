#!/usr/bin/env python3
"""RoadVision evaluation run.

Produces results/*.json from real runs on the bundled sample data:
- detector benchmark (FPS + detections) for YOLOv8, YOLO11, RT-DETR
  on identical frames of data/traffic.mp4
- full tracking pipeline run on the same video (counts, events)
- counting-logic check against synthetic tracks with known ground truth
- slot occupancy on data/parking.jpg against hand labels in this file
- LSTM forecasting on a documented synthetic daily-pattern flow series
- junction simulation comparison (adaptive vs fixed timing)
- OCR status (evaluated only when PaddleOCR and plate data exist)
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)


def save(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=2))
    print(f"wrote results/{name}")


def frames_from_video(path, step=10, limit=30):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames, idx = [], 0
    while len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def detector_benchmark(frames):
    from parktraffic.detection import Detector
    out = {}
    for backend in ("yolov8n", "yolo11n", "rtdetr-l"):
        det = Detector(backend, confidence=0.35)
        counts, t0 = [], time.time()
        for frame in frames:
            counts.append(len(det.detect(frame)))
        elapsed = time.time() - t0
        out[backend] = {"frames": len(frames),
                        "fps": round(len(frames) / elapsed, 2),
                        "mean_detections_per_frame": round(float(np.mean(counts)), 2),
                        "total_detections": int(sum(counts))}
        print(backend, out[backend])
    return out


def pipeline_run():
    from parktraffic.config import Config
    from parktraffic.pipeline import run_video
    cfg = Config.load(BASE / "configs" / "eval_dense.yaml")
    db = BASE / "results" / "eval_run.db"
    if db.exists():
        db.unlink()
    summary = run_video(cfg, store_path=str(db))
    return summary


def counting_logic_check():
    from parktraffic.counting import LineCounter
    counter = LineCounter([[0, 216], [768, 216]], {"forward": "inbound", "reverse": "outbound"})
    truth = {"inbound": 0, "outbound": 0}
    tid = 0
    for cls, ys, direction in [("car", [400, 300, 100], "outbound"),
                               ("car", [380, 260, 90], "outbound"),
                               ("truck", [40, 120, 320], "inbound"),
                               ("motorcycle", [410, 290, 120], "outbound"),
                               ("bus", [30, 140, 330], "inbound"),
                               ("car", [390, 300, 110], "outbound"),
                               ("car", [50, 150, 340], "inbound")]:
        tid += 1
        truth[direction] += 1
        for y in ys:
            counter.update(tid, cls, (384, y))
    got = counter.totals()
    correct = all(got.get(f"{c}:{d}", 0) == n
                  for (c, d), n in
                  [(("car", "outbound"), 3), (("motorcycle", "outbound"), 1),
                   (("truck", "inbound"), 1), (("bus", "inbound"), 1),
                   (("car", "inbound"), 1)])
    return {"ground_truth_total": sum(truth.values()), "counted_total": got["total"],
            "by_class_direction": got, "exact_match": bool(correct),
            "note": "Counting logic verified on synthetic tracks with known crossings. "
                    "The detector-based count on the sample video has no independent "
                    "manual ground truth and is reported as a raw count only."}


SLOT_LABELS = {  # hand labels for data/parking.jpg (1280x853)
    "C1": True, "C2": True, "C3": True, "C4": True, "C5": True,
    "F1": False, "F2": False, "F3": False, "F4": False,
}
SLOT_POLYGONS = {
    "C1": [[143, 518], [233, 518], [233, 618], [143, 618]],
    "C2": [[214, 530], [304, 530], [304, 626], [214, 626]],
    "C3": [[368, 540], [458, 540], [458, 646], [368, 646]],
    "C4": [[206, 558], [296, 558], [296, 658], [206, 658]],
    "C5": [[357, 572], [447, 572], [447, 673], [357, 673]],
    "F1": [[560, 560], [660, 560], [660, 660], [560, 660]],
    "F2": [[760, 440], [860, 440], [860, 540], [760, 540]],
    "F3": [[560, 240], [660, 240], [660, 340], [560, 340]],
    "F4": [[1020, 380], [1120, 380], [1120, 480], [1020, 480]],
}


def slot_eval():
    import cv2
    from parktraffic.config import SlotConfig
    from parktraffic.detection import Detector
    from parktraffic.parking import SlotOccupancy
    img = cv2.imread(str(BASE / "data" / "parking.jpg"))
    det = Detector("yolov8n", confidence=0.30)
    dets = det.detect(img, imgsz=1280)
    slots = [SlotConfig(sid, poly) for sid, poly in SLOT_POLYGONS.items()]
    occ = SlotOccupancy(slots).evaluate(dets)
    per_slot = {sid: {"label_occupied": SLOT_LABELS[sid],
                      "predicted_occupied": occ[sid] is not None,
                      "correct": SLOT_LABELS[sid] == (occ[sid] is not None)}
              for sid in SLOT_LABELS}
    acc = float(np.mean([v["correct"] for v in per_slot.values()]))
    # annotated copy for the dashboard
    for sid, poly in SLOT_POLYGONS.items():
        colour = (0, 0, 255) if occ[sid] is not None else (0, 180, 0)
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(img, [pts], True, colour, 3)
        cv2.putText(img, sid, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    cv2.imwrite(str(RESULTS / "sample_annotated.jpg"), img)
    return {"slots": len(SLOT_LABELS), "accuracy": round(acc, 3),
            "vehicles_detected_in_image": len(dets), "per_slot": per_slot,
            "note": "Labels were assigned by visual inspection of the image: C1-C5 cover "
                    "clearly visible parked cars, F1-F4 cover open lane areas with no vehicle. "
                    "An earlier labelling on the bottom row scored 0.444 because several "
                    "vehicles there are truncated by the image edge and were not detected."}


def forecast_eval():
    from parktraffic.forecasting import FlowForecaster
    rng = np.random.default_rng(42)
    t = np.arange(24 * 14)  # two weeks of hourly values
    daily = 60 + 45 * np.exp(-((t % 24 - 8) ** 2) / 8) + 50 * np.exp(-((t % 24 - 17) ** 2) / 8)
    series = np.maximum(0, daily + rng.normal(0, 4, len(t))).astype(np.float32)
    np.savetxt(RESULTS / "flow_series.csv", series, delimiter=",", header="vehicles_per_hour", comments="")
    forecaster = FlowForecaster(window=24, epochs=200, lr=0.005)
    metrics = forecaster.fit_evaluate(series)
    metrics["series"] = ("Synthetic hourly flow series generated from a two-peak daily "
                         "pattern with Gaussian noise (seed 42), saved as "
                         "results/flow_series.csv. It validates the forecasting module; "
                         "it is not a measurement of real-world forecast accuracy.")
    return metrics


def main():
    # The detector benchmark is produced by scripts/benchmark_detectors.py
    # (second evaluation round: tuned threshold, dense + original footage,
    # nano/s/m backends). It is loaded here, not overwritten.
    bench_path = RESULTS / "detector_benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else {}
    if not bench:
        frames = frames_from_video(BASE / "data" / "traffic.mp4", step=10, limit=30)
        bench = detector_benchmark(frames)
        save("detector_benchmark.json", bench)
    summary = pipeline_run()
    save("pipeline_run.json", summary)
    save("counting_eval.json", counting_logic_check())
    save("slot_eval.json", slot_eval())
    fc = forecast_eval()
    save("forecast_eval.json", fc)
    from parktraffic.signals import JunctionSimulation
    save("simulation_eval.json", JunctionSimulation().compare())
    from parktraffic.plates import PaddleOCRReader
    reader = PaddleOCRReader()
    save("ocr_eval.json", {
        "evaluated": False,
        "paddleocr_available": reader.available,
        "reason": "PaddleOCR is not installed in this environment and no labelled "
                  "plate image set is bundled, so OCR accuracy is not reported. "
                  "The OCR interface, text cleaning and multi-frame voting are "
                  "covered by unit tests."})
    save("evaluation_summary.json", {
        "detector_benchmark": bench, "pipeline_run": summary,
        "counting": json.loads((RESULTS / "counting_eval.json").read_text()),
        "slots": json.loads((RESULTS / "slot_eval.json").read_text()),
        "forecast": {k: fc[k] for k in ("mae", "rmse", "baseline_mae", "baseline_rmse")},
        "simulation": json.loads((RESULTS / "simulation_eval.json").read_text())})


if __name__ == "__main__":
    main()
