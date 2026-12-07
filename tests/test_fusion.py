import numpy as np

from fusionmot.fusion import Detection, SensorNoiseModel, attach_covariances, fuse_frame


def det(x, y, sensor, cls="car", score=0.8, yaw=0.0):
    return Detection(np.array([x, y, 0.8, 4.5, 1.9, 1.6, yaw]), score, cls, sensor)


def test_camera_depth_uncertainty_grows_faster_than_lidar():
    n = SensorNoiseModel()
    near_c = n.covariance("camera", det(10, 0, "camera").box)[0, 0]
    far_c = n.covariance("camera", det(60, 0, "camera").box)[0, 0]
    near_l = n.covariance("lidar", det(10, 0, "lidar").box)[0, 0]
    far_l = n.covariance("lidar", det(60, 0, "lidar").box)[0, 0]
    assert far_c / near_c > far_l / near_l
    assert far_c > far_l


def test_camera_covariance_is_elongated_along_the_ray():
    n = SensorNoiseModel()
    C = n.covariance("camera", det(30, 30, "camera").box)[:2, :2]
    w, V = np.linalg.eigh(C)
    major = V[:, np.argmax(w)]
    assert abs(abs(major @ np.array([1, 1]) / np.sqrt(2)) - 1) < 1e-6


def test_fixed_mode_ignores_range():
    n = SensorNoiseModel()
    a = n.covariance("camera", det(10, 0, "camera").box, mode="fixed")
    b = n.covariance("camera", det(70, 0, "camera").box, mode="fixed")
    assert np.allclose(a, b)


def test_matched_pair_is_fused_and_more_certain():
    n = SensorNoiseModel()
    cam = attach_covariances([det(40.8, 0.1, "camera")], n)
    lid = attach_covariances([det(40.0, 0.0, "lidar")], n)
    out = fuse_frame(cam, lid)
    assert len(out) == 1 and out[0].sensor == "fused"
    assert out[0].cov[0, 0] < min(cam[0].cov[0, 0], lid[0].cov[0, 0])
    # The fused position should sit much closer to the (more precise) LiDAR estimate.
    assert abs(out[0].box[0] - 40.0) < abs(out[0].box[0] - 40.8)


def test_unmatched_and_cross_class_are_kept_separately():
    n = SensorNoiseModel()
    cam = attach_covariances([det(70, 5, "camera"), det(20, 0, "camera", cls="pedestrian")], n)
    lid = attach_covariances([det(20, 0, "lidar", cls="car")], n)
    out = fuse_frame(cam, lid)
    assert len(out) == 3
    assert not any(d.sensor == "fused" for d in out)
