"""Video pipeline: detection + tracking -> counting, slots, events, logs."""
from __future__ import annotations
import time
from collections import defaultdict

from .counting import LineCounter
from .detection import Detector
from .events import EventDetector, TrackHistory
from .geometry import HomographySpeed, bbox_bottom_center, bbox_center
from .parking import SlotOccupancy
from .plates import PlateVoter
from .storage import Store


class Pipeline:
    def __init__(self, config, store=None):
        self.cfg = config
        self.detector = Detector(config.detector, config.confidence)
        self.counter = LineCounter(config.counting_line, config.direction_names)
        self.slots = SlotOccupancy(config.slots)
        self.events = EventDetector(tuple(config.expected_direction),
                                    config.no_parking_zones,
                                    stopped_seconds=config.stopped_seconds,
                                    congestion_threshold=config.congestion_vehicle_threshold)
        self.speed = None
        if config.homography_image_points and config.homography_world_points:
            self.speed = HomographySpeed(config.homography_image_points,
                                         config.homography_world_points)
        self.voter = PlateVoter()
        self.store = store
        self.histories = defaultdict(TrackHistory)
        self.slot_state = {}
        self._sessions = {}
        self.summary = {"frames": 0, "detections": 0, "events": []}

    def process_frame(self, frame, ts=None):
        ts = ts if ts is not None else time.time()
        dets = self.detector.track(frame, self.cfg.tracker, imgsz=self.cfg.imgsz)
        self.summary["frames"] += 1
        self.summary["detections"] += len(dets)
        for det in dets:
            tid = det["track_id"]
            if tid is None:
                continue
            centre, bottom = bbox_center(det["box"]), bbox_bottom_center(det["box"])
            self.histories[tid].add(ts, centre, bottom)
            ev = self.counter.update(tid, det["class_name"], centre)
            if ev and self.store:
                self.store.add_count(ts, ev["class_name"], ev["direction"])
                self.store.upsert_vehicle(tid, det["class_name"], ts)
            for event in self.events.check_track(tid, self.histories[tid], now=ts):
                self._log_event(ts, event)
        for event in self.events.check_congestion(len(dets), now=ts):
            self._log_event(ts, event)
        occupancy = self.slots.evaluate(dets)
        self._update_sessions(occupancy, ts)
        if self.store:
            self.store.add_flow(ts, len(dets))
        return {"detections": dets, "occupancy": occupancy,
                "counts": self.counter.totals(),
                "congestion": EventDetector.congestion_level(
                    len(dets), self.cfg.congestion_vehicle_threshold)}

    def _update_sessions(self, occupancy, ts):
        for slot_id, tid in occupancy.items():
            prev = self.slot_state.get(slot_id)
            if prev is None and tid is not None and self.store:
                self._sessions[slot_id] = self.store.open_session(slot_id, tid, None, ts)
            elif prev is not None and tid is None and self.store and slot_id in self._sessions:
                self.store.close_session(self._sessions.pop(slot_id), ts)
            self.slot_state[slot_id] = tid

    def _log_event(self, ts, event):
        self.summary["events"].append(event)
        if self.store:
            self.store.add_event(ts, event["type"], event["severity"],
                                 event.get("track_id"), event["detail"])

    def speed_of(self, track_id, fps):
        """Mean estimated speed (km/h) for a track, or None."""
        if self.speed is None:
            return None
        pts = self.histories[track_id].points
        if len(pts) < 2:
            return None
        (t0, _, b0), (t1, _, b1) = pts[0], pts[-1]
        if t1 <= t0:
            return None
        return round(self.speed.speed_kmh(b0, b1, t1 - t0), 2)


def run_video(config, max_frames=None, store_path=None):
    """Process a video file / camera index and return the run summary."""
    import cv2
    store = Store(store_path or config.db_path)
    pipe = Pipeline(config, store)
    source = int(config.source) if str(config.source).isdigit() else config.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {config.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        pipe.process_frame(frame, ts=idx / fps)
        idx += 1
    cap.release()
    summary = dict(pipe.summary)
    summary["counts"] = pipe.counter.totals()
    summary["events"] = len(pipe.summary["events"])
    store.close()
    return summary
