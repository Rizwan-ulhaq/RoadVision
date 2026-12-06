"""Line-crossing vehicle counting by class and direction."""
from __future__ import annotations
from .geometry import line_side, segment_crosses_segment


class LineCounter:
    """Counts each tracked vehicle once, when its centre crosses the
    counting line. Direction is 'forward' for a -1 -> +1 side change and
    'reverse' for the opposite."""

    def __init__(self, line, direction_names=None):
        self.a, self.b = line[0], line[1]
        self.direction_names = direction_names or {"forward": "forward", "reverse": "reverse"}
        self._prev = {}       # track_id -> (point, side)
        self._counted = set() # track_ids already counted
        self.counts = {}      # (class_name, direction) -> int

    def update(self, track_id, class_name, point):
        """Returns a count event dict on crossing, else None."""
        side = line_side(point, self.a, self.b)
        prev = self._prev.get(track_id)
        if side != 0:
            self._prev[track_id] = (point, side)
        if prev is None or side == 0 or track_id in self._counted:
            return None
        prev_point, prev_side = prev
        if prev_side == side:
            return None
        if not segment_crosses_segment(prev_point, point, self.a, self.b):
            return None
        direction = "forward" if (prev_side < 0 < side) else "reverse"
        direction = self.direction_names.get(direction, direction)
        self._counted.add(track_id)
        key = (class_name, direction)
        self.counts[key] = self.counts.get(key, 0) + 1
        return {"track_id": track_id, "class_name": class_name, "direction": direction}

    def totals(self):
        out = {}
        for (cls, direction), n in sorted(self.counts.items()):
            out[f"{cls}:{direction}"] = n
        out["total"] = sum(self.counts.values())
        return out
