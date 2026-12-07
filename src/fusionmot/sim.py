"""Synthetic multi-agent scenes with simulated camera and LiDAR detectors.

This is a *pipeline check*, not a benchmark: it exercises association, fusion, track
management and metrics under controlled, seeded conditions where the ground truth is exact.
Sensor behaviour follows the qualitative pattern measured in the author's KITTI/nuScenes
range-gated studies (LiDAR recall falls with range; camera depth error grows with range),
but the numbers are illustrative parameters, not fitted values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .fusion import Detection

SIZES = {"car": (4.5, 1.9, 1.6), "pedestrian": (0.7, 0.7, 1.75)}
SPEEDS = {"car": (3.0, 15.0), "pedestrian": (0.5, 1.8)}


@dataclass
class SimConfig:
    n_agents: int = 25
    n_frames: int = 40
    dt: float = 0.5                  # nuScenes key-frame rate (2 Hz)
    max_range: float = 85.0
    ped_fraction: float = 0.3
    # LiDAR detector
    lidar_full_recall_range: float = 30.0
    lidar_recall_near: float = 0.97
    lidar_recall_far: float = 0.25   # at max_range
    lidar_fp_rate: float = 0.5       # false positives per frame
    # Camera detector
    cam_recall: float = 0.92
    cam_fp_rate: float = 1.0
    # Noise (kept consistent with SensorNoiseModel defaults)
    lidar_a: float = 0.05
    lidar_b: float = 0.004
    cam_depth_a: float = 0.10
    cam_depth_b: float = 0.03
    cam_bearing: float = 0.005


def _lidar_recall(r: float, cfg: SimConfig) -> float:
    if r <= cfg.lidar_full_recall_range:
        return cfg.lidar_recall_near
    t = min(1.0, (r - cfg.lidar_full_recall_range) / (cfg.max_range - cfg.lidar_full_recall_range))
    return cfg.lidar_recall_near + t * (cfg.lidar_recall_far - cfg.lidar_recall_near)


def make_scene(seed: int, cfg: SimConfig | None = None) -> List[List[Dict]]:
    """Return ground truth: a list of frames, each a list of {id, cls, box}."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(seed)
    agents = []
    for k in range(cfg.n_agents):
        cls = "pedestrian" if rng.random() < cfg.ped_fraction else "car"
        r = rng.uniform(5.0, cfg.max_range - 5.0)
        th = rng.uniform(-np.pi, np.pi)
        yaw = rng.uniform(-np.pi, np.pi)
        speed = rng.uniform(*SPEEDS[cls])
        yaw_rate = rng.normal(0.0, 0.05)
        l, w, h = SIZES[cls]
        agents.append(dict(id=k + 1, cls=cls, x=r * np.cos(th), y=r * np.sin(th), z=h / 2,
                           yaw=yaw, v=speed, yr=yaw_rate, lwh=(l, w, h)))
    frames = []
    for _ in range(cfg.n_frames):
        frame = []
        for a in agents:
            r = np.hypot(a["x"], a["y"])
            if r < cfg.max_range:
                l, w, h = a["lwh"]
                frame.append({"id": a["id"], "cls": a["cls"],
                              "box": np.array([a["x"], a["y"], a["z"], l, w, h, a["yaw"]])})
            a["x"] += a["v"] * np.cos(a["yaw"]) * cfg.dt
            a["y"] += a["v"] * np.sin(a["yaw"]) * cfg.dt
            a["yaw"] += a["yr"] * cfg.dt
        frames.append(frame)
    return frames


def _noisy(box: np.ndarray, s_rad: float, s_lat: float, s_z: float, s_yaw: float, rel: float,
           rng: np.random.Generator) -> np.ndarray:
    b = box.copy()
    th = np.arctan2(b[1], b[0])
    e_rad, e_lat = rng.normal(0, s_rad), rng.normal(0, s_lat)
    b[0] += e_rad * np.cos(th) - e_lat * np.sin(th)
    b[1] += e_rad * np.sin(th) + e_lat * np.cos(th)
    b[2] += rng.normal(0, s_z)
    b[3:6] *= 1.0 + rng.normal(0, rel, 3)
    b[6] += rng.normal(0, s_yaw)
    return b


def _false_positive(rng: np.random.Generator, cfg: SimConfig, sensor: str) -> Detection:
    cls = "pedestrian" if rng.random() < cfg.ped_fraction else "car"
    r, th = rng.uniform(5, cfg.max_range), rng.uniform(-np.pi, np.pi)
    l, w, h = SIZES[cls]
    box = np.array([r * np.cos(th), r * np.sin(th), h / 2, l, w, h, rng.uniform(-np.pi, np.pi)])
    return Detection(box=box, score=float(rng.uniform(0.3, 0.6)), cls=cls, sensor=sensor)


def simulate_detections(gt_frames: List[List[Dict]], seed: int, cfg: SimConfig | None = None
                        ) -> Tuple[List[List[Detection]], List[List[Detection]]]:
    """Return (camera_frames, lidar_frames) of noisy detections for a ground-truth scene."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(10_000 + seed)
    cam_frames, lid_frames = [], []
    for gts in gt_frames:
        cam, lid = [], []
        for g in gts:
            r = float(np.hypot(g["box"][0], g["box"][1]))
            if rng.random() < _lidar_recall(r, cfg):
                s = cfg.lidar_a + cfg.lidar_b * r
                lid.append(Detection(_noisy(g["box"], s, s, s, 0.05, 0.05, rng),
                                     score=float(np.clip(rng.normal(0.85 - 0.004 * r, 0.08), 0.05, 1)),
                                     cls=g["cls"], sensor="lidar"))
            if rng.random() < cfg.cam_recall:
                cam.append(Detection(_noisy(g["box"], cfg.cam_depth_a + cfg.cam_depth_b * r,
                                            max(r * cfg.cam_bearing, 0.05), 0.25, 0.15, 0.10, rng),
                                     score=float(np.clip(rng.normal(0.75, 0.1), 0.05, 1)),
                                     cls=g["cls"], sensor="camera"))
        lid += [_false_positive(rng, cfg, "lidar") for _ in range(rng.poisson(cfg.lidar_fp_rate))]
        cam += [_false_positive(rng, cfg, "camera") for _ in range(rng.poisson(cfg.cam_fp_rate))]
        cam_frames.append(cam)
        lid_frames.append(lid)
    return cam_frames, lid_frames
