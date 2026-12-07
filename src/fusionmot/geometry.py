"""Box geometry. A box is [x, y, z, l, w, h, yaw] with (x, y, z) the box center,
l along the heading, w across it, and yaw measured in the x-y (bird's-eye) plane."""

from __future__ import annotations

import numpy as np


def wrap_angle(a):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def bev_corners(box) -> np.ndarray:
    """Return the 4 bird's-eye-view corners of a box, counter-clockwise, shape (4, 2)."""
    x, y, _, l, w, _, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([l, -l, -l, l]) / 2.0
    dy = np.array([w, w, -w, -w]) / 2.0
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy], axis=1)


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip(subject: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Keep the part of `subject` on the left of the directed edge a->b."""
    def side(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    out = []
    n = len(subject)
    for i in range(n):
        p, q = subject[i], subject[(i + 1) % n]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append(p + t * (q - p))
    return np.array(out) if out else np.zeros((0, 2))


def convex_intersection(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clipping of convex polygon p1 by convex CCW polygon p2."""
    out = p1
    for i in range(len(p2)):
        if len(out) == 0:
            break
        out = _clip(out, p2[i], p2[(i + 1) % len(p2)])
    return out


def bev_iou(a, b) -> float:
    """Rotated bird's-eye-view IoU of two boxes."""
    inter = polygon_area(convex_intersection(bev_corners(a), bev_corners(b)))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return float(inter / union) if union > 0 else 0.0


def iou_3d(a, b) -> float:
    """3D IoU of two yaw-rotated boxes (rotation about the vertical axis only)."""
    inter_bev = polygon_area(convex_intersection(bev_corners(a), bev_corners(b)))
    za0, za1 = a[2] - a[5] / 2, a[2] + a[5] / 2
    zb0, zb1 = b[2] - b[5] / 2, b[2] + b[5] / 2
    dz = max(0.0, min(za1, zb1) - max(za0, zb0))
    inter = inter_bev * dz
    union = a[3] * a[4] * a[5] + b[3] * b[4] * b[5] - inter
    return float(inter / union) if union > 0 else 0.0


def center_distance_bev(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
