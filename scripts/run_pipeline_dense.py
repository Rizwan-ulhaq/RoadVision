#!/usr/bin/env python3
"""Full pipeline run on the dense highway footage (second round).

Uses configs/eval_dense.yaml, writes results/eval_run.db and
results/pipeline_run.json.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.config import Config
from parktraffic.pipeline import run_video

BASE = Path(__file__).resolve().parent.parent
cfg = Config.load(BASE / "configs" / "eval_dense.yaml")
db = BASE / "results" / "eval_run.db"
if db.exists():
    db.unlink()
summary = run_video(cfg, store_path=str(db))
summary["settings"] = {"detector": cfg.detector, "confidence": cfg.confidence,
                       "imgsz": cfg.imgsz, "tracker": cfg.tracker,
                       "source": cfg.source}
(BASE / "results" / "pipeline_run.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
