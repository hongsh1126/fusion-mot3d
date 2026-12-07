"""Tracking-by-detection 3D multi-object tracker.

Per frame: predict all tracks, associate detections to tracks per class with the
Hungarian algorithm on the BEV Mahalanobis distance (which uses each detection's own
covariance, so a far camera-only detection is gated loosely in depth and tightly in
bearing), update matched tracks, start tentative tracks from confident unmatched
detections, and delete tracks that have been missed for too long.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .fusion import Detection
from .kalman import BoxKalmanFilter


@dataclass
class TrackerConfig:
    gate: float = 9.21            # chi-square 2 dof, 99%
    min_hits: int = 2             # updates before a track is reported
    max_age: int = 3              # consecutive misses before deletion
    birth_score: float = 0.3      # minimum detection score to start a track
    q_vel: float = 1.0            # process noise (acceleration) intensity
    score_decay: float = 0.8      # track score multiplier per missed frame


class Track:
    _ids = itertools.count(1)

    def __init__(self, det: Detection, cfg: TrackerConfig):
        self.id = next(Track._ids)
        self.cls = det.cls
        self.kf = BoxKalmanFilter(det.z, det.cov, q_vel=cfg.q_vel)
        self.hits = 1
        self.misses = 0
        self.score = det.score
        self.last_sensor = det.sensor

    @classmethod
    def reset_ids(cls) -> None:
        cls._ids = itertools.count(1)


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: List[Track] = []
        Track.reset_ids()

    def step(self, dets: Sequence[Detection], dt: float) -> List[Dict]:
        cfg = self.cfg
        for t in self.tracks:
            t.kf.predict(dt)

        matched_t, matched_d = set(), set()
        for cls in sorted({t.cls for t in self.tracks} | {d.cls for d in dets}):
            ti = [i for i, t in enumerate(self.tracks) if t.cls == cls]
            di = [j for j, d in enumerate(dets) if d.cls == cls]
            if not ti or not di:
                continue
            cost = np.full((len(ti), len(di)), 1e6)
            for a, i in enumerate(ti):
                for b, j in enumerate(di):
                    m = self.tracks[i].kf.mahalanobis_xy(dets[j].z, dets[j].cov)
                    if m <= cfg.gate:
                        cost[a, b] = m
            rows, cols = linear_sum_assignment(cost)
            for a, b in zip(rows, cols):
                if cost[a, b] <= cfg.gate:
                    i, j = ti[a], di[b]
                    t, d = self.tracks[i], dets[j]
                    t.kf.update(d.z, d.cov)
                    t.hits += 1
                    t.misses = 0
                    t.score = max(d.score, t.score * cfg.score_decay)
                    t.last_sensor = d.sensor
                    matched_t.add(i)
                    matched_d.add(j)

        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.misses += 1
                t.score *= cfg.score_decay
        self.tracks = [t for t in self.tracks if t.misses <= cfg.max_age]

        for j, d in enumerate(dets):
            if j not in matched_d and d.score >= cfg.birth_score:
                self.tracks.append(Track(d, cfg))

        out = []
        for t in self.tracks:
            if t.misses == 0 and t.hits >= cfg.min_hits:
                out.append({"id": t.id, "cls": t.cls, "box": t.kf.box, "velocity": t.kf.velocity,
                            "score": float(t.score), "sensor": t.last_sensor})
        return out
