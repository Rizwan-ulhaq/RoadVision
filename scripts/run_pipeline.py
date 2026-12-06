#!/usr/bin/env python3
"""Run the pipeline on a configured video/camera source."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.config import Config
from parktraffic.pipeline import run_video

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/example.yaml")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    print(json.dumps(run_video(cfg, max_frames=args.max_frames), indent=2))
