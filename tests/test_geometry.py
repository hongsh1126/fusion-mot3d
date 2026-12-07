import numpy as np
import pytest

from fusionmot.geometry import bev_iou, iou_3d, wrap_angle


def box(x=0, y=0, z=0, l=4, w=2, h=1.5, yaw=0.0):
    return np.array([x, y, z, l, w, h, yaw], dtype=float)


def test_identical_boxes():
    assert bev_iou(box(), box()) == pytest.approx(1.0)
    assert iou_3d(box(), box()) == pytest.approx(1.0)


def test_disjoint_boxes():
    assert bev_iou(box(), box(x=10)) == 0.0


def test_half_shift_square():
    a, b = box(l=2, w=2), box(x=1, l=2, w=2)
    assert bev_iou(a, b) == pytest.approx(1 / 3)


def test_square_rotated_90_is_same_box():
    assert bev_iou(box(l=2, w=2), box(l=2, w=2, yaw=np.pi / 2)) == pytest.approx(1.0)


def test_rotated_45_square_overlap():
    # Unit-area squares rotated by 45 deg: intersection is a regular octagon of area 2(sqrt2-1).
    a, b = box(l=1, w=1), box(l=1, w=1, yaw=np.pi / 4)
    inter = 2 * (np.sqrt(2) - 1)
    assert bev_iou(a, b) == pytest.approx(inter / (2 - inter), rel=1e-6)


def test_height_offset_reduces_3d_iou():
    assert iou_3d(box(h=2), box(z=1, h=2)) == pytest.approx(1 / 3)


def test_wrap_angle():
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)
    assert wrap_angle(0.5) == pytest.approx(0.5)
