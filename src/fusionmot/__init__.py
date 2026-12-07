"""fusionmot: reliability-aware camera-LiDAR fusion and 3D multi-object tracking."""

from .geometry import bev_iou, iou_3d, wrap_angle
from .fusion import Detection, SensorNoiseModel, fuse_frame
from .kalman import BoxKalmanFilter
from .tracker import Tracker, TrackerConfig
from .metrics import clear_mot

__all__ = [
    "bev_iou", "iou_3d", "wrap_angle",
    "Detection", "SensorNoiseModel", "fuse_frame",
    "BoxKalmanFilter", "Tracker", "TrackerConfig", "clear_mot",
]
__version__ = "0.1.0"
