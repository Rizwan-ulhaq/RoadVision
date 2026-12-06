"""Trajectory-based event detection."""
from __future__ import annotations
import math
import time
from .geometry import point_in_polygon


class TrackHistory:
    def __init__(self):
        self.points = []  # (timestamp, (x, y), bottom_point)

    def add(self, ts, center, bottom):
        self.points.append((ts, center, bottom))

    def displacement(self):
        if len(self.points) < 2:
            return (0.0, 0.0)
        (_, p0, _), (_, p1, _) = self.points[0], self.points[-1]
        return (p1[0] - p0[0], p1[1] - p0[1])

    def duration(self):
        if len(self.points) < 2:
            return 0.0
        return self.points[-1][0] - self.points[0][0]

    def recent_displacement_px(self, window_seconds, now=None):
        now = now if now is not None else (self.points[-1][0] if self.points else 0.0)
        recent = [p for p in self.points if p[0] >= now - window_seconds]
        if len(recent) < 2:
            return None
        (_, p0, _), (_, p1, _) = recent[0], recent[-1]
        return math.hypot(p1[0] - p0[0], p1[1] - p0[1])


class EventDetector:
    def __init__(self, expected_direction=(0, 1), no_parking_zones=None,
                 stopped_seconds=20.0, stopped_max_move_px=15.0,
                 congestion_threshold=12, min_track_seconds=2.0,
                 wrong_way_min_move_px=60.0):
        self.expected = expected_direction
        self.zones = no_parking_zones or []
        self.stopped_seconds = stopped_seconds
        self.stopped_max_move_px = stopped_max_move_px
        self.congestion_threshold = congestion_threshold
        self.min_track_seconds = min_track_seconds
        self.wrong_way_min_move_px = wrong_way_min_move_px
        self._fired = set()          # (track_id, type) already reported
        self._last_congestion = 0.0

    def _once(self, track_id, kind):
        key = (track_id, kind)
        if key in self._fired:
            return False
        self._fired.add(key)
        return True

    def check_track(self, track_id, history, now=None):
        events = []
        now = now if now is not None else (history.points[-1][0] if history.points else time.time())
        if history.duration() >= self.min_track_seconds:
            dx, dy = history.displacement()
            dist = math.hypot(dx, dy)
            if dist >= self.wrong_way_min_move_px:
                dot = dx * self.expected[0] + dy * self.expected[1]
                if dot < -0.5 * dist and self._once(track_id, "wrong_way"):
                    events.append({"type": "wrong_way", "severity": "high",
                                   "track_id": track_id,
                                   "detail": "Vehicle moving against the expected direction of travel."})
            if history.points:
                bottom = history.points[-1][2]
                in_zone = any(point_in_polygon(bottom, z) for z in self.zones)
                moved = history.recent_displacement_px(self.stopped_seconds, now)
                if in_zone and moved is not None and moved <= self.stopped_max_move_px:
                    if self._once(track_id, "illegal_parking"):
                        events.append({"type": "illegal_parking", "severity": "medium",
                                       "track_id": track_id,
                                       "detail": "Vehicle stopped in a no-parking zone."})
        return events

    def check_congestion(self, vehicles_in_frame, now=None):
        now = now if now is not None else time.time()
        if vehicles_in_frame >= self.congestion_threshold and now - self._last_congestion >= 60.0:
            self._last_congestion = now
            return [{"type": "congestion", "severity": "medium", "track_id": None,
                     "detail": f"{vehicles_in_frame} vehicles in view; flow is congested."}]
        return []

    @staticmethod
    def congestion_level(vehicles_in_frame, threshold=12):
        if vehicles_in_frame >= threshold:
            return "heavy"
        if vehicles_in_frame >= max(3, threshold // 2):
            return "moderate"
        return "low"
