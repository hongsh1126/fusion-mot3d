"""Track nuScenes detections (optionally fusing a camera and a LiDAR detector).

    python scripts/track_nuscenes.py --lidar-dets lidar_results_nusc.json \
        [--camera-dets camera_results_nusc.json] --scenes scenes.json --out tracking_results.json

Evaluate the output with the official devkit:
    python -m nuscenes.eval.tracking.evaluate tracking_results.json --eval_set mini_val \
        --dataroot <NUSCENES_ROOT> --version v1.0-mini --output_dir eval_out
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fusionmot import SensorNoiseModel, Tracker, TrackerConfig, fuse_frame  # noqa: E402
from fusionmot.fusion import attach_covariances  # noqa: E402
from fusionmot.nuscenes_io import load_detections, write_tracking  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lidar-dets")
    ap.add_argument("--camera-dets")
    ap.add_argument("--scenes", required=True, help="scene -> ordered samples (scripts/export_scene_order.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["range_aware", "fixed"], default="range_aware")
    ap.add_argument("--min-score", type=float, default=0.1)
    args = ap.parse_args()
    if not (args.lidar_dets or args.camera_dets):
        ap.error("give --lidar-dets and/or --camera-dets")

    lid = load_detections(args.lidar_dets, "lidar", args.min_score) if args.lidar_dets else {}
    cam = load_detections(args.camera_dets, "camera", args.min_score) if args.camera_dets else {}
    with open(args.scenes, encoding="utf-8") as f:
        scenes = json.load(f)

    noise, out = SensorNoiseModel(), {}
    for scene, samples in scenes.items():
        tracker, prev_ts = Tracker(TrackerConfig()), None
        for s in samples:
            ego = s.get("ego_translation", [0.0, 0.0, 0.0])[:2]
            dt = 0.5 if prev_ts is None else (s["timestamp"] - prev_ts) / 1e6
            prev_ts = s["timestamp"]
            c = attach_covariances(cam.get(s["token"], []), noise, ego, args.mode)
            l = attach_covariances(lid.get(s["token"], []), noise, ego, args.mode)
            dets = fuse_frame(c, l) if (c and l) else (c or l)
            tracks = tracker.step(dets, dt)
            for t in tracks:
                t["id"] = f"{scene}_{t['id']}"
            out[s["token"]] = tracks
    write_tracking(out, args.out, {"use_camera": bool(cam), "use_lidar": bool(lid)})
    print(f"wrote {sum(len(v) for v in out.values())} track boxes for {len(out)} samples to {args.out}")


if __name__ == "__main__":
    main()
