"""Read nuScenes detection results and write nuScenes tracking results.

Works on the official JSON submission formats, so any detector that exports
``results_nusc.json`` (e.g. MMDetection3D) can be tracked without the devkit. Frame order
comes from a small ``scenes.json`` (see ``scripts/export_scene_order.py``, which uses the
devkit) mapping scene name -> ordered list of {token, timestamp, ego_translation}.

Note the nuScenes size convention is [w, l, h]; this package uses [l, w, h].
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from .fusion import Detection

# The seven classes of the nuScenes tracking challenge.
TRACKING_CLASSES = ("bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck")


def quat_to_yaw(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def yaw_to_quat(yaw: float) -> List[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def load_detections(path: str, sensor: str = "lidar", min_score: float = 0.0) -> Dict[str, List[Detection]]:
    with open(path, encoding="utf-8") as f:
        results = json.load(f)["results"]
    out: Dict[str, List[Detection]] = {}
    for token, items in results.items():
        dets = []
        for it in items:
            if it["detection_name"] not in TRACKING_CLASSES or it["detection_score"] < min_score:
                continue
            w, l, h = it["size"]
            x, y, z = it["translation"]
            box = np.array([x, y, z, l, w, h, quat_to_yaw(it["rotation"])], dtype=float)
            dets.append(Detection(box=box, score=float(it["detection_score"]),
                                  cls=it["detection_name"], sensor=sensor))
        out[token] = dets
    return out


def write_tracking(tracks_by_token: Dict[str, List[Dict]], path: str, meta: Dict | None = None) -> None:
    results = {}
    for token, tracks in tracks_by_token.items():
        results[token] = [{
            "sample_token": token,
            "translation": [float(v) for v in t["box"][:3]],
            "size": [float(t["box"][4]), float(t["box"][3]), float(t["box"][5])],
            "rotation": yaw_to_quat(float(t["box"][6])),
            "velocity": [float(t["velocity"][0]), float(t["velocity"][1])],
            "tracking_id": str(t["id"]),
            "tracking_name": t["cls"],
            "tracking_score": float(t["score"]),
        } for t in tracks]
    m = {"use_camera": False, "use_lidar": True, "use_radar": False, "use_map": False, "use_external": False}
    m.update(meta or {})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": m, "results": results}, f)
