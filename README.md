# RoadVision — Parking and Traffic Monitoring System

RoadVision processes a traffic or parking camera feed and turns it into records an operator can use: which parking slots are free, how many vehicles passed and in which direction, what number plates were read, which events need attention, and how traffic is likely to move in the next half hour. It also covers the intersection itself — signal state, queue lengths, red-light violations and traffic sign recognition.

## What it does

**Parking**
- Slot occupancy from polygons defined in the config file for the camera view
- Entry and exit sessions per vehicle, with duration and overstay flagging
- Utilisation view in the dashboard

**Traffic**
- Vehicle detection with three interchangeable backends — YOLOv8, YOLO11 and RT-DETR — behind one interface
- BoT-SORT tracking, then line-crossing counting by class (car, motorcycle, bus, truck) and direction
- Homography-based speed estimation when ground-plane calibration points are provided
- Congestion level from vehicles in view

**Plates and events**
- Plate crops are perspective-corrected and read with PaddleOCR; reads are combined by multi-frame voting per tracked vehicle, and low-confidence results are stored marked as uncertain
- Events from trajectories: wrong-way driving, vehicles stopped in a no-parking zone, congestion build-up

**Intersection**
- Signal state (red / yellow / green) from colour analysis of the signal crop, with temporal smoothing so a single frame cannot flip the state
- Red-light violation events when a tracked vehicle crosses the stop line on red, with the plate read attached where available
- Queue length per approach, and a recommended green split for the next cycle

RoadVision recommends signal timings only. It does not control real traffic signals.

**Traffic signs**
- A CNN classifier over the 43 GTSRB sign classes (speed limits, dangerous curves, stop, yield, pedestrian crossing and the rest), applied to sign crops proposed by red-rim segmentation
- Recognised signs are logged to an inventory in the dashboard, with low-confidence reads marked uncertain

**Forecasting**
- An LSTM trained on recorded flow counts predicts the flow 15–30 minutes ahead, reported against a persistence baseline

## Dashboard

The FastAPI dashboard has separate views for Overview, Parking, Traffic, Plates, Events, Forecast, Intersection and Signs, each with its own icon in the sidebar. The sidebar collapses to an icon rail on desktop and slides in as an off-canvas drawer on a phone, from the menu button in the top bar. The overview shows free slots, vehicles counted, congestion level and events as stat cards with animated counters, with the latest annotated frame and the slot map on the same page. Slots are colour-coded (green free, red occupied), traffic and forecast charts show recorded and predicted flow, and the plate and sign views support instant search. Counts, plates, events and signs export to CSV. Views animate in on switching, cards lift on hover, and the overview stats update live over a WebSocket (with the 5-second polling refresh kept as fallback). The layout is responsive and works on a phone as well as a desktop. HTML, CSS and JavaScript are kept in separate files under `templates/` and `static/`.

### Test it yourself — per-module test panels

Five views carry a **Test it yourself** panel at the top, so the system can be checked on your own inputs instead of only on recorded data. Each panel takes a file upload or a camera capture (the browser asks for camera permission; nothing is sent until you press Analyse), runs the real module in the server, and shows the annotated image and the structured result in the page:

- **Parking** — upload a parking photo: YOLOv8s detection with boxes drawn on the image and the vehicle count. If the photo matches the configured camera view (the scene the slot polygons were defined for), slot occupancy is evaluated and shown per slot; if it does not, the panel says so plainly and shows detections only.
- **Traffic** — upload a video (MP4, up to 300 frames per upload) for BoT-SORT tracking and line-crossing counts by class and direction, with the counting line drawn on the last annotated frame; or upload/capture a photo for detections by class.
- **Plates** — upload or capture a plate photo: the OCR path (PaddleOCR when installed, otherwise EasyOCR) reads it, and the read is shown with its confidence and uncertain flag exactly as the module returns them, then added to the plate list. If no plate-like text is read, the panel says so and nothing is logged.
- **Signs** — upload or capture a sign photo: the trained GTSRB classifier runs on a detected sign region when one is found, otherwise on the centre crop, and shows the prediction, its confidence and the top 3; the read is added to the sign inventory.
- **Intersection** — upload or capture a traffic-light photo: the lit lamp is located, the housing crop is classified red / yellow / green, and the result becomes the latest signal state in the view.

The test endpoints are `POST /api/test/parking-image`, `/api/test/traffic-image`, `/api/test/traffic-video`, `/api/test/plate-image`, `/api/test/sign-image` and `/api/test/signal-image`. Models load lazily on first use, so the dashboard itself stays fast; the first test on a cold server takes longer while the detector and OCR models load. Plate, sign and signal test results are logged to the same tables the dashboard lists read from, marked as live tests where the schema has a scene field.

## Results

All figures below come from runs in this environment (CPU only) and are stored in `results/`. Detections per frame is a detection-rate measure — how many vehicles the model reports per frame — not an accuracy figure: there is no labelled ground truth for these videos, so no mAP is claimed for any detector.

The detector benchmark was run twice. The first round used a 768×432 overhead parking clip and produced very low counts for every model; the diagnosis and the second round, on denser surveillance footage, are described below.

**Round 2 — dense highway footage** (`data/traffic_dense.mp4`, 1280×720, elevated oblique view; 30 frames disjoint from the tuning frames). The confidence threshold was tuned for YOLOv8s on a separate validation portion of the same video (sweep 0.20–0.45, criterion: total vehicle detections, as no ground truth exists) and frozen at 0.20 for every run in both tables.

| Backend | imgsz | FPS | Detections per frame | Total detections |
|---|---|---|---|---|
| YOLOv8n | 640 | 6.95 | 17.33 | 520 |
| YOLOv8s | 640 | 2.68 | 21.27 | 638 |
| YOLOv8m | 640 | 1.04 | 20.43 | 613 |
| YOLO11n | 640 | 5.02 | 17.03 | 511 |
| YOLO11s | 640 | 3.50 | 20.10 | 603 |
| YOLO11m | 640 | 1.16 | 21.33 | 640 |
| RT-DETR-l | 640 | 0.22 | 41.77 | 1253 |
| YOLOv8n | 1280 | 2.33 | 27.30 | 819 |
| YOLOv8s | 1280 | 0.81 | 28.53 | 856 |
| YOLOv8m | 1280 | 0.29 | 28.27 | 848 |

RT-DETR-l's count needs a caveat: on a checked frame it produced 41 vehicle boxes with 10 overlapping pairs (IoU > 0.5) on the same vehicles, against 21 boxes and 1 overlapping pair for YOLOv8s — its raw count overstates the number of distinct vehicles. The YOLOv8 family gave the best balance of detection rate and speed in this benchmark, so YOLOv8s is the default backend in the configs; YOLO11 and RT-DETR remain available through the same interface.

**Round 2 — the original overhead clip** (same 30 frames as round 1, confidence 0.20, imgsz 640 unless noted): YOLOv8n 10 detections, YOLOv8s 4, YOLOv8m 9, YOLO11n 1, YOLO11s 4, YOLO11m 8, RT-DETR-l 38, YOLOv8s at imgsz 1280: 6. In round 1 (confidence 0.35, imgsz 640) the same frames gave YOLOv8n 5, YOLO11n 0 and RT-DETR-l 33. Every model detects very little on this clip: it is a directly overhead view in which vehicles are present in only a minority of the sampled frames, several sampled frames are empty, and cars seen from directly above are far from the viewpoints the pretrained weights were trained on — YOLO11n labelled the overhead cars "cell phone" and "suitcase" in its raw output, which the vehicle filter then correctly discarded. On the oblique highway footage the same YOLO11n detects 17.0 vehicles per frame, so the round-1 zero was a property of the footage, not a defect in the model or the code.

A full pipeline run over all 471 frames of the dense footage with YOLOv8s (imgsz 1280, confidence 0.20) and BoT-SORT recorded 11,787 tracked detections and counted 48 line crossings (car 34, motorcycle 10, truck 4). The counting line in that configuration crosses the near carriageway, so all 48 crossings are in the toward-camera direction; the counter's two-direction logic is verified separately in the counting check below. No events fired during the 16-second clip. The earlier run over the original clip (377 frames, YOLOv8n) recorded 47 detections and 3 crossings.

### Testing on low-resolution video

Two presets from the benchmark, both at confidence 0.20:

- **Accuracy first:** YOLOv8s at imgsz 1280 — 28.5 detections per frame on the dense benchmark, 0.81 FPS on this CPU.
- **Fast:** YOLOv8n at imgsz 1280 — 27.3 detections per frame at 2.33 FPS, close to the s model at roughly three times the speed. YOLOv8n is the practical choice for testing on a low-resolution video when CPU time matters; its detection rate at imgsz 1280 is far above its own imgsz 640 result (17.3 per frame).

Raising imgsz is the main lever for low-resolution footage, because vehicles occupy few pixels: on the dense video, moving from 640 to 1280 raised every YOLOv8 variant's detection rate by roughly a third or more. It cannot compensate for viewpoint, though — on the 768×432 overhead clip all models detect very little at any setting, because the vehicles are small *and* seen from directly above.

Counting logic, checked against synthetic tracks with known crossings: 7 of 7 counted correctly, by class and direction.

Parking slot occupancy on a labelled aerial parking image (9 bays labelled by visual inspection, detection at 1280 px): 9 of 9 correct. On an earlier labelling along the bottom row of the same image the score was 0.444 — several vehicles there are cut off by the image edge and were not detected, and the occupancy rule depends on detection.

Traffic sign classifier, trained on 23,220 GTSRB training images (up to 900 per class, 6 epochs) and evaluated on the full held-out GTSRB test split:

| Metric | Value |
|---|---|
| Test images | 12,630 |
| Top-1 accuracy | 0.806 |

Weakest classes: Pedestrians (0.35), Beware of ice/snow (0.37), Slippery road (0.38), End of no passing (0.38), Speed limit 20 (0.45). Per-class figures are in `results/sign_eval.json`.

Forecasting, on a generated hourly flow series with a two-peak daily pattern (saved as `results/flow_series.csv`, used to validate the module — it is not a measurement on real traffic): LSTM MAE 8.50, RMSE 9.76; persistence baseline MAE 8.46, RMSE 10.47. The LSTM is level with the baseline on MAE and better on RMSE for this series.

Signal timing, in the built-in junction simulation only (two approaches, 120 s cycle, the busier approach oversaturated under fixed timing): mean delay 258.3 s per vehicle with fixed timing against 25.4 s with the queue-based recommendation, and the fixed-timing run ended with 184 vehicles still queued against none for the adaptive run. These are simulation results, not measurements from a real junction.

Plate OCR accuracy is not reported: PaddleOCR is not installed in this environment and no labelled plate set is bundled. The OCR interface, text cleaning and voting are covered by unit tests, and the pipeline runs unchanged without it.

## Limitations

- Detection and tracking quality depend on camera angle and resolution. Vehicles truncated by the frame edge are missed, as the bottom-row labelling showed. A directly overhead view is the hardest case measured here: every benchmarked model detected very little on the 768×432 overhead clip, whatever the settings.
- Pretrained detector weights are used as they come; no detector was fine-tuned for a specific camera, and no mAP figure is claimed for that reason.
- Speed estimates need a careful homography calibration for the specific camera and are estimates, not measurements.
- Plate OCR depends on plate size in the image, angle and light. Uncertain reads are marked rather than presented as fact.
- Tracking metrics such as MOTA and IDF1 are not reported because no labelled tracking ground truth was available in this environment.
- The forecasting and signal-timing figures come from a generated series and a simulation, as stated above, not from field data.

## Project layout

```
parktraffic/     package: detection, pipeline, parking, counting, events,
                 plates, signals, signs, forecasting, storage, app
configs/         example.yaml (worked example), eval_traffic.yaml,
                 eval_dense.yaml (dense-footage evaluation)
scripts/         run_pipeline.py, evaluate.py, benchmark_detectors.py,
                 run_pipeline_dense.py, train_signs.py, export_onnx.py,
                 seed_demo.py
templates/       dashboard page
static/          dashboard CSS and JavaScript
tests/           pytest suite
data/            sample traffic videos and parking image used in evaluation
                 (traffic.mp4 overhead clip, traffic_dense.mp4 highway clip)
results/         run outputs (JSON/CSV) behind every figure above
models/          trained sign classifier weights, ONNX export
```

## Running it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Detector weights are not stored in this repo: Ultralytics downloads
# the weights for the configured backend automatically on first run.
# The trained sign classifier (models/sign_cnn.pt) and the verified
# ONNX export (models/yolov8n.onnx) are included.

# pipeline on a video or camera
python scripts/run_pipeline.py --config configs/example.yaml

# dashboard
uvicorn parktraffic.app:app --port 8000     # http://127.0.0.1:8000

# seed the dashboard database with genuine module outputs for a demo:
# dense-run traffic, parking occupancy on the sample image, sign reads
# on held-out GTSRB images, OCR on public plate photos, signal states
# on public traffic-light photos, queues and events from the same runs
# (plate OCR needs an engine: pip install easyocr — without one the
# plate step is skipped and says why; re-running resets the demo data)
python scripts/seed_demo.py

# evaluation and sign classifier training
python scripts/evaluate.py
python scripts/train_signs.py --epochs 6

# ONNX export of a detector backend
python scripts/export_onnx.py --backend yolov8n

# tests
python -m pytest tests -q
```

Configuration is per camera: source, slot polygons, counting line, no-parking zones, homography points, signal crop, stop line and lane polygons all live in the YAML config, so a new camera does not need code changes.
