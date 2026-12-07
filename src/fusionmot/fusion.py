"""Reliability-aware late fusion of camera and LiDAR 3D detections.

Each detection carries a 7x7 measurement covariance. In ``range_aware`` mode the
covariance follows how each sensor actually degrades with distance:

* LiDAR: accurate position whose error grows slowly with range, reliable size and heading.
* Monocular camera: good bearing, but depth (radial) error that grows quickly with range,
  plus noisier size and heading.

In ``fixed`` mode every detection of a sensor gets the same covariance regardless of range,
which is the common baseline in tracking-by-detection pipelines.

Matched camera/LiDAR pairs are combined by inverse-covariance (information) weighting.
Unmatched detections are kept, so camera detections beyond the reliable LiDAR range still
reach the tracker with an honest (large) depth uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import wrap_angle


@dataclass
class Detection:
    box: np.ndarray                 # [x, y, z, l, w, h, yaw]
    score: float
    cls: str
    sensor: str                     # "lidar" | "camera" | "fused"
    cov: Optional[np.ndarray] = None  # 7x7, ordered as the Kalman measurement [x,y,z,yaw,l,w,h]
    meta: dict = field(default_factory=dict)

    @property
    def z(self) -> np.ndarray:
        """Measurement vector in Kalman order [x, y, z, yaw, l, w, h]."""
        b = self.box
        return np.array([b[0], b[1], b[2], b[6], b[3], b[4], b[5]], dtype=float)


@dataclass
class SensorNoiseModel:
    # LiDAR position sigma = lidar_a + lidar_b * r   (metres)
    lidar_a: float = 0.05
    lidar_b: float = 0.004
    lidar_yaw: float = 0.05
    lidar_size: float = 0.05        # relative
    # Camera radial (depth) sigma = cam_depth_a + cam_depth_b * r ; lateral = r * cam_bearing
    cam_depth_a: float = 0.10
    cam_depth_b: float = 0.03
    cam_bearing: float = 0.005      # rad
    cam_yaw: float = 0.15
    cam_size: float = 0.10          # relative
    cam_height: float = 0.25        # metres, vertical sigma
    # Reference range used for the fixed-covariance baseline.
    fixed_range: float = 30.0

    def covariance(self, sensor: str, box: np.ndarray, ego_xy=(0.0, 0.0), mode: str = "range_aware") -> np.ndarray:
        dx, dy = box[0] - ego_xy[0], box[1] - ego_xy[1]
        r_true = float(np.hypot(dx, dy))
        r = r_true if mode == "range_aware" else self.fixed_range
        bearing = float(np.arctan2(dy, dx))
        l, w, h = box[3], box[4], box[5]
        if sensor == "lidar":
            s_rad = s_lat = self.lidar_a + self.lidar_b * r
            s_z, s_yaw, rel = s_rad, self.lidar_yaw, self.lidar_size
        elif sensor == "camera":
            s_rad = self.cam_depth_a + self.cam_depth_b * r
            s_lat = max(r * self.cam_bearing, 0.05)
            s_z, s_yaw, rel = self.cam_height, self.cam_yaw, self.cam_size
        else:
            raise ValueError(f"unknown sensor {sensor!r}")
        # Covariance in the radial/lateral frame, rotated into x/y.
        c, s = np.cos(bearing), np.sin(bearing)
        Rot = np.array([[c, -s], [s, c]])
        Cxy = Rot @ np.diag([s_rad ** 2, s_lat ** 2]) @ Rot.T
        C = np.zeros((7, 7))
        C[:2, :2] = Cxy
        C[2, 2] = s_z ** 2
        C[3, 3] = s_yaw ** 2
        C[4, 4], C[5, 5], C[6, 6] = (rel * l) ** 2, (rel * w) ** 2, (rel * h) ** 2
        return C


def attach_covariances(dets: Sequence[Detection], noise: SensorNoiseModel, ego_xy=(0.0, 0.0),
                       mode: str = "range_aware") -> List[Detection]:
    for d in dets:
        d.cov = noise.covariance(d.sensor, d.box, ego_xy, mode)
    return list(dets)


def _information_fuse(a: Detection, b: Detection) -> Detection:
    za, zb = a.z, b.z
    # Bring b's heading to the same branch as a (and resolve front/back flips) before averaging.
    d = wrap_angle(zb[3] - za[3])
    if abs(d) > np.pi / 2:
        d = wrap_angle(d + np.pi)
    zb[3] = za[3] + d
    Ia, Ib = np.linalg.inv(a.cov), np.linalg.inv(b.cov)
    C = np.linalg.inv(Ia + Ib)
    z = C @ (Ia @ za + Ib @ zb)
    z[3] = wrap_angle(z[3])
    box = np.array([z[0], z[1], z[2], z[4], z[5], z[6], z[3]])
    score = 1.0 - (1.0 - a.score) * (1.0 - b.score)
    return Detection(box=box, score=float(score), cls=a.cls, sensor="fused", cov=C,
                     meta={"sources": [a.sensor, b.sensor]})


def fuse_frame(camera: Sequence[Detection], lidar: Sequence[Detection], gate: float = 9.21) -> List[Detection]:
    """Fuse one frame of camera and LiDAR detections (covariances must be attached).

    Pairs are matched per class with the Hungarian algorithm on the squared Mahalanobis
    distance between BEV positions under the summed covariance; pairs above ``gate``
    (chi-square, 2 dof, 99% = 9.21) are not fused.
    """
    out: List[Detection] = []
    used_c, used_l = set(), set()
    classes = {d.cls for d in camera} | {d.cls for d in lidar}
    for cls in sorted(classes):
        ci = [i for i, d in enumerate(camera) if d.cls == cls]
        li = [j for j, d in enumerate(lidar) if d.cls == cls]
        if not ci or not li:
            continue
        cost = np.full((len(ci), len(li)), 1e6)
        for a, i in enumerate(ci):
            for b, j in enumerate(li):
                dxy = camera[i].box[:2] - lidar[j].box[:2]
                S = camera[i].cov[:2, :2] + lidar[j].cov[:2, :2]
                m = float(dxy @ np.linalg.solve(S, dxy))
                if m <= gate:
                    cost[a, b] = m
        rows, cols = linear_sum_assignment(cost)
        for a, b in zip(rows, cols):
            if cost[a, b] <= gate:
                i, j = ci[a], li[b]
                out.append(_information_fuse(lidar[j], camera[i]))
                used_c.add(i)
                used_l.add(j)
    out += [d for j, d in enumerate(lidar) if j not in used_l]
    out += [d for i, d in enumerate(camera) if i not in used_c]
    return out
