"""Geometry helpers: polygons, line crossing, homography speed."""
from __future__ import annotations
import math
import numpy as np


def point_in_polygon(point, polygon) -> bool:
    """Ray-casting point-in-polygon test. Polygon is a list of [x, y]."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_at_y = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_at_y:
                inside = not inside
    return inside


def bbox_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_bottom_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, float(y2))


def line_side(point, a, b) -> int:
    """Sign of the cross product of AB with AP: -1, 0 or +1."""
    cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    if cross > 0:
        return 1
    if cross < 0:
        return -1
    return 0


def segment_crosses_segment(p1, p2, a, b) -> bool:
    """True if segment p1-p2 properly crosses segment a-b."""
    s1, s2 = line_side(p1, a, b), line_side(p2, a, b)
    s3, s4 = line_side(a, p1, p2), line_side(b, p1, p2)
    return s1 * s2 < 0 and s3 * s4 < 0


class HomographySpeed:
    """Speed estimation from an image-to-ground homography.

    image_points: 4 points in the image; world_points: the same 4 points on
    the ground plane in metres. Speeds are returned in km/h.
    """

    def __init__(self, image_points, world_points):
        import cv2
        src = np.array(image_points, dtype=np.float32)
        dst = np.array(world_points, dtype=np.float32)
        self.matrix, _ = cv2.findHomography(src, dst)

    def to_world(self, point):
        p = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        import cv2
        out = cv2.perspectiveTransform(p, self.matrix)
        return float(out[0][0][0]), float(out[0][0][1])

    def speed_kmh(self, point_a, point_b, dt_seconds) -> float:
        if dt_seconds <= 0:
            return 0.0
        wa, wb = self.to_world(point_a), self.to_world(point_b)
        dist_m = math.hypot(wb[0] - wa[0], wb[1] - wa[1])
        return dist_m / dt_seconds * 3.6
