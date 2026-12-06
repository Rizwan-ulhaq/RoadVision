"""Configuration loading (YAML or JSON)."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SlotConfig:
    slot_id: str
    polygon: list


@dataclass
class Config:
    source: str = "0"
    detector: str = "yolov8n"
    confidence: float = 0.35
    imgsz: int = 640
    tracker: str = "botsort.yaml"
    slots: list = field(default_factory=list)
    no_parking_zones: list = field(default_factory=list)
    counting_line: list = field(default_factory=lambda: [[100, 300], [900, 300]])
    direction_names: dict = field(default_factory=lambda: {"forward": "inbound", "reverse": "outbound"})
    expected_direction: list = field(default_factory=lambda: [0, 1])
    homography_image_points: list = field(default_factory=list)
    homography_world_points: list = field(default_factory=list)
    plate_model: str = ""
    db_path: str = "parktraffic.db"
    stopped_seconds: float = 20.0
    congestion_vehicle_threshold: int = 12
    overstay_seconds: float = 7200.0
    signal_roi: list = field(default_factory=list)
    stop_line: list = field(default_factory=list)
    lanes: dict = field(default_factory=dict)
    sign_weights: str = ""

    @classmethod
    def load(cls, path):
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix in (".yaml", ".yml"):
            import yaml
            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
        slots = [SlotConfig(s["slot_id"], s["polygon"]) for s in raw.pop("slots", [])]
        cfg = cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        cfg.slots = slots
        return cfg
