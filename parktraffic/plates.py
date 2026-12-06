"""Number-plate OCR: text cleaning, perspective correction, voting.

The OCR engine is PaddleOCR when installed. When it is not available the
module still provides the full interface (cleaning, rectification, voting)
and read() returns None, so the rest of the system runs unchanged.
"""
from __future__ import annotations
import re
from collections import Counter, defaultdict

_CONFUSION = str.maketrans({"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2"})


def clean_plate_text(text: str) -> str:
    """Upper-case, strip separators/spaces, keep alphanumerics."""
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def normalise_digits(text: str) -> str:
    """Apply common OCR letter/digit confusions (used as a fallback form)."""
    return text.translate(_CONFUSION)


def rectify_plate(image, corners, out_size=(240, 80)):
    """Perspective-warp a plate crop defined by 4 corner points."""
    import cv2
    import numpy as np
    src = np.array(corners, dtype=np.float32)
    w, h = out_size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h))


class PlateVoter:
    """Collects OCR reads per track and returns the consensus plate.

    A read is marked uncertain when the winning text has low mean
    confidence or too few supporting reads.
    """

    def __init__(self, confidence_threshold=0.70, min_votes=2):
        self.confidence_threshold = confidence_threshold
        self.min_votes = min_votes
        self._reads = defaultdict(list)  # track_id -> [(text, conf)]

    def add(self, track_id, text, confidence):
        cleaned = clean_plate_text(text)
        if cleaned:
            self._reads[track_id].append((cleaned, float(confidence)))

    def result(self, track_id):
        reads = self._reads.get(track_id)
        if not reads:
            return None
        counts = Counter(t for t, _ in reads)
        best_text, votes = counts.most_common(1)[0]
        confs = [c for t, c in reads if t == best_text]
        mean_conf = sum(confs) / len(confs)
        uncertain = mean_conf < self.confidence_threshold or votes < self.min_votes
        return {"track_id": track_id, "plate": best_text, "confidence": round(mean_conf, 3),
                "votes": votes, "reads": len(reads), "uncertain": uncertain}

    def all_results(self):
        return [self.result(t) for t in self._reads]


class PaddleOCRReader:
    """Lazy PaddleOCR wrapper. available=False when PaddleOCR is absent."""

    def __init__(self, lang="en"):
        self._ocr = None
        self.available = False
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
            self.available = True
        except Exception:
            self._ocr = None

    def read(self, image):
        """Returns (text, confidence) or None."""
        if not self.available or image is None:
            return None
        try:
            result = self._ocr.ocr(image, cls=True)
        except Exception:
            return None
        best = None
        for page in result or []:
            for line in page or []:
                text, conf = line[1][0], float(line[1][1])
                if best is None or conf > best[1]:
                    best = (text, conf)
        return best
