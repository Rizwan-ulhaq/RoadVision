"""Intersection module: signal state, red-light violations, queues,
adaptive timing recommendation and a junction simulation.

The system recommends signal timings only. It does not control any
real traffic signal.
"""
from __future__ import annotations
import math
from collections import Counter, deque

from .geometry import point_in_polygon, segment_crosses_segment


def classify_signal_crop(crop):
    """Classify a traffic-light crop as red / yellow / green / unknown.

    The crop is split into three horizontal bands (top, middle, bottom).
    Each band is scored for bright pixels of the corresponding colour in
    HSV space; the strongest band wins if it clears a minimum score.
    """
    if crop is None or crop.size == 0:
        return "unknown", 0.0
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv.shape[0]
    bands = {"red": hsv[: h // 3], "yellow": hsv[h // 3: 2 * h // 3], "green": hsv[2 * h // 3:]}
    ranges = {
        "red": [((0, 90, 90), (10, 255, 255)), ((160, 90, 90), (180, 255, 255))],
        "yellow": [((18, 90, 90), (35, 255, 255))],
        "green": [((40, 70, 90), (92, 255, 255))],
    }
    scores = {}
    for name, band in bands.items():
        mask = None
        for lo, hi in ranges[name]:
            m = cv2.inRange(band, np.array(lo), np.array(hi))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        scores[name] = float(np.count_nonzero(mask)) / mask.size
    best = max(scores, key=scores.get)
    if scores[best] < 0.04:
        return "unknown", round(scores[best], 3)
    return best, round(scores[best], 3)


def propose_signal_housing(image):
    """Locate the lit lamp by colour-blob segmentation and build the
    three-lamp housing crop around it (band position follows the lamp
    colour: red top, yellow middle, green bottom).

    Returns (crop, (x0, y0, x1, y1)) or None when no lamp-like blob is
    found. Used on still photos of a signal, where the housing is not
    given by a configured ROI."""
    if image is None or image.size == 0:
        return None
    import cv2
    import numpy as np
    ranges = {
        "red": [((0, 90, 90), (10, 255, 255)), ((160, 90, 90), (180, 255, 255))],
        "yellow": [((18, 90, 90), (35, 255, 255))],
        "green": [((40, 70, 90), (92, 255, 255))],
    }
    band = {"red": 0, "yellow": 1, "green": 2}
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    best = None
    for name, spans in ranges.items():
        mask = None
        for lo, hi in spans:
            m = cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if best is None or area > best[0]:
                best = (area, name, cv2.boundingRect(cnt))
    if best is None or best[0] < 60:
        return None
    _, name, (x, y, w, h) = best
    d = max(w, h)
    height, width = image.shape[:2]
    crop_h, crop_w = 3.6 * d, 1.9 * d
    top = y - band[name] * 1.2 * d - 0.1 * d
    left = (x + w / 2) - crop_w / 2
    x0, y0 = max(0, int(left)), max(0, int(top))
    x1, y1 = min(width, int(left + crop_w)), min(height, int(top + crop_h))
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1], (x0, y0, x1, y1)


class SignalStateSmoother:
    """Majority vote over a sliding window; a single flickering frame
    cannot change the reported state."""

    def __init__(self, window=5, min_agree=3):
        self.window, self.min_agree = window, min_agree
        self._buf = deque(maxlen=window)
        self.state = "unknown"

    def push(self, raw_state):
        if raw_state != "unknown":
            self._buf.append(raw_state)
        if self._buf:
            top, n = Counter(self._buf).most_common(1)[0]
            if n >= self.min_agree:
                self.state = top
        return self.state


class RedLightMonitor:
    """Flags a violation when a tracked vehicle crosses the stop line
    while the smoothed signal state is red. One event per vehicle."""

    def __init__(self, stop_line):
        self.a, self.b = stop_line[0], stop_line[1]
        self._prev = {}
        self._flagged = set()

    def check(self, track_id, point, signal_state, plate=None):
        prev = self._prev.get(track_id)
        self._prev[track_id] = point
        if prev is None or track_id in self._flagged or signal_state != "red":
            return None
        if segment_crosses_segment(prev, point, self.a, self.b):
            self._flagged.add(track_id)
            plate_txt = plate["plate"] if plate else "not read"
            unc = " (plate read uncertain)" if plate and plate.get("uncertain") else ""
            return {"type": "red_light_violation", "severity": "high",
                    "track_id": track_id,
                    "detail": f"Vehicle crossed the stop line on red. Plate: {plate_txt}{unc}."}
        return None


class QueueCounter:
    """Waiting vehicles per approach lane polygon. A vehicle counts as
    waiting when it sits inside the lane and has barely moved recently."""

    def __init__(self, lanes, stopped_max_move_px=15.0):
        self.lanes = lanes  # {approach: polygon}
        self.stopped_max_move_px = stopped_max_move_px

    def update(self, detections, histories, now=None):
        queues = {name: 0 for name in self.lanes}
        for det in detections:
            tid = det.get("track_id")
            if tid is None or tid not in histories:
                continue
            from .geometry import bbox_bottom_center
            bottom = bbox_bottom_center(det["box"])
            moved = histories[tid].recent_displacement_px(3.0, now)
            waiting = moved is not None and moved <= self.stopped_max_move_px
            for name, poly in self.lanes.items():
                if point_in_polygon(bottom, poly) and waiting:
                    queues[name] += 1
                    break
        return queues


def recommend_green_times(queues, min_green=10, max_green=60, cycle=120):
    """Split a cycle across approaches in proportion to queue length,
    bounded by min/max green. Approaches with no queue get min_green."""
    approaches = list(queues)
    if not approaches:
        return {}
    total_q = sum(max(q, 0) for q in queues.values())
    remaining = cycle
    out = {}
    for i, name in enumerate(approaches):
        if i == len(approaches) - 1:
            green = remaining
        elif total_q == 0:
            green = cycle // len(approaches)
        else:
            share = queues[name] / total_q if total_q else 0
            green = int(round(min_green + share * (cycle - min_green * len(approaches))))
        green = max(min_green, min(max_green, green))
        if i < len(approaches) - 1:
            green = min(green, remaining - min_green * (len(approaches) - i - 1))
        out[name] = green
        remaining -= green
    return out


class JunctionSimulation:
    """Two-approach junction simulation (north-south vs east-west).

    Vehicles arrive as Poisson processes, queue, and discharge at the
    saturation rate during their approach's green. Fixed timing splits
    the cycle equally; adaptive timing re-splits each cycle from the
    measured queues using recommend_green_times(). The metric is mean
    delay per vehicle. Simulation only — no real signal is controlled.
    """

    def __init__(self, duration_s=3600, cycle=120, arrival_rates=(0.30, 0.10),
                 saturation_rate=0.5, seed=42):
        self.duration, self.cycle = duration_s, cycle
        self.rates, self.sat, self.seed = arrival_rates, saturation_rate, seed

    def _run(self, adaptive):
        import numpy as np
        rng = np.random.default_rng(self.seed)
        queues = [0, 0]
        waiting_since = [[], []]
        delays = []
        t = 0
        while t < self.duration:
            if adaptive:
                greens = recommend_green_times({"ns": queues[0], "ew": queues[1]},
                                               min_green=15, max_green=80,
                                               cycle=self.cycle)
                split = [greens["ns"], greens["ew"]]
            else:
                split = [self.cycle // 2, self.cycle // 2]
            # arrivals over this cycle join both queues once
            for a in range(2):
                n = rng.poisson(self.rates[a] * self.cycle)
                for _ in range(n):
                    waiting_since[a].append(t + rng.uniform(0, self.cycle))
                    queues[a] += 1
            phase_start = t
            for approach in range(2):
                green = split[approach]
                served = min(queues[approach], int(self.sat * green))
                for k in range(served):
                    arrive_t = waiting_since[approach].pop(0)
                    depart_t = phase_start + (k + 1) / self.sat
                    delays.append(max(0.0, depart_t - arrive_t))
                    queues[approach] -= 1
                phase_start += green
            t += self.cycle
        return {"mean_delay_s": round(float(np.mean(delays)) if delays else 0.0, 2),
                "vehicles_served": len(delays),
                "remaining_queue": int(sum(queues))}

    def compare(self):
        fixed = self._run(adaptive=False)
        adaptive = self._run(adaptive=True)
        improvement = 0.0
        if fixed["mean_delay_s"] > 0:
            improvement = round(100.0 * (fixed["mean_delay_s"] - adaptive["mean_delay_s"])
                                / fixed["mean_delay_s"], 1)
        return {"fixed": fixed, "adaptive": adaptive,
                "delay_reduction_percent": improvement,
                "scenario": "Simulated two-approach junction, 120 s cycle, arrival "
                            "rates 0.30 vs 0.10 vehicles/s: the busier approach is "
                            "oversaturated under fixed timing, which is the case "
                            "adaptive splits are designed for.",
                "note": "Simulation result only. The system recommends timings; "
                        "it does not control real signals."}
