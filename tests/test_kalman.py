import numpy as np

from fusionmot.kalman import BoxKalmanFilter


def test_velocity_converges_for_constant_motion():
    R = np.eye(7) * 0.01
    v = np.array([5.0, -2.0])
    kf = BoxKalmanFilter(np.array([0, 0, 0, 0, 4, 2, 1.5]), R)
    for k in range(1, 30):
        kf.predict(0.5)
        kf.update(np.array([v[0] * 0.5 * k, v[1] * 0.5 * k, 0, 0, 4, 2, 1.5]), R)
    assert np.allclose(kf.velocity[:2], v, atol=0.05)


def test_heading_flip_is_not_treated_as_large_innovation():
    R = np.eye(7) * 0.01
    kf = BoxKalmanFilter(np.array([0, 0, 0, 0.1, 4, 2, 1.5]), R)
    kf.predict(0.1)
    kf.update(np.array([0, 0, 0, 0.1 + np.pi, 4, 2, 1.5]), R)
    assert abs(kf.box[3] - 0.1) < 0.05


def test_covariance_stays_symmetric_psd():
    R = np.eye(7) * 0.1
    kf = BoxKalmanFilter(np.zeros(7) + [0, 0, 0, 0, 4, 2, 1.5], R)
    for _ in range(50):
        kf.predict(0.5)
        kf.update(np.array([0, 0, 0, 0, 4, 2, 1.5]), R)
    assert np.allclose(kf.P, kf.P.T)
    assert np.all(np.linalg.eigvalsh(kf.P) > 0)
