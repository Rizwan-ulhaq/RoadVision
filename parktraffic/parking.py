"""Parking slot occupancy from configured polygons."""
from __future__ import annotations
from .geometry import point_in_polygon, bbox_bottom_center


class SlotOccupancy:
    """A slot is occupied when a vehicle's ground-contact point
    (bottom-centre of its box) falls inside the slot polygon."""

    def __init__(self, slots):
        self.slots = slots  # list of SlotConfig

    def evaluate(self, detections):
        """detections: list of dicts with 'box' and 'track_id'.
        Returns {slot_id: track_id or None}."""
        result = {s.slot_id: None for s in self.slots}
        for det in detections:
            pt = bbox_bottom_center(det["box"])
            for slot in self.slots:
                if result[slot.slot_id] is None and point_in_polygon(pt, slot.polygon):
                    tid = det.get("track_id")
                    result[slot.slot_id] = tid if tid is not None else -1
                    break
        return result

    @staticmethod
    def summary(occupancy):
        total = len(occupancy)
        occupied = sum(1 for v in occupancy.values() if v is not None)
        return {"total": total, "occupied": occupied, "free": total - occupied}
