import numpy as np

from fusionmot import SensorNoiseModel, Tracker, TrackerConfig, clear_mot, fuse_frame
from fusionmot.fusion import Detection, attach_covariances
from fusionmot.sim import SimConfig, make_scene, simulate_detections


def g(i, x, y, cls="car"):
    return {"id": i, "cls": cls, "box": np.array([x, y, 0.8, 4.5, 1.9, 1.6, 0.0])}


def test_perfect_tracking_scores_one():
    frames = [[g(1, t, 0), g(2, 0, t)] for t in range(10)]
    m = clear_mot(frames, frames)
    assert m["MOTA"] == 1.0 and m["IDSW"] == 0 and m["MOTP_m"] == 0.0


def test_identity_switch_is_counted():
    gt = [[g(1, 0, 0)], [g(1, 1, 0)], [g(1, 2, 0)]]
    hyp = [[g(7, 0, 0)], [g(7, 1, 0)], [g(9, 2, 0)]]
    m = clear_mot(gt, hyp)
    assert m["IDSW"] == 1 and m["FP"] == 0 and m["FN"] == 0


def test_class_mismatch_is_not_a_match():
    m = clear_mot([[g(1, 0, 0, "car")]], [[g(1, 0, 0, "pedestrian")]])
    assert m["FN"] == 1 and m["FP"] == 1


def test_crossing_targets_keep_identities():
    n = SensorNoiseModel()
    trk = Tracker(TrackerConfig(min_hits=1))
    rng = np.random.default_rng(0)
    for k in range(20):
        a = np.array([20 + k, -5 + 0.5 * k])        # two cars crossing
        b = np.array([20 + k, 5 - 0.5 * k])
        dets = [Detection(np.array([*p + rng.normal(0, 0.05, 2), 0.8, 4.5, 1.9, 1.6, 0.0]), 0.9, "car", "lidar")
                for p in (a, b)]
        out = trk.step(attach_covariances(dets, n), 1.0)
        if k == 5:
            ids_a = {t["id"] for t in out if t["box"][1] < 0}
            ids_b = {t["id"] for t in out if t["box"][1] > 0}
    final = {t["id"]: t["velocity"][1] for t in out}
    assert len(final) == 2
    (ia,), (ib,) = ids_a, ids_b
    assert final[ia] > 0 and final[ib] < 0   # each track kept its own motion through the crossing


def test_tracks_die_after_max_age():
    n = SensorNoiseModel()
    trk = Tracker(TrackerConfig(min_hits=1, max_age=2))
    d = attach_covariances([Detection(np.array([10, 0, 0.8, 4.5, 1.9, 1.6, 0.0]), 0.9, "car", "lidar")], n)
    trk.step(d, 0.5)
    for _ in range(3):
        trk.step([], 0.5)
    assert trk.tracks == []


def test_synthetic_scene_fusion_beats_single_sensors():
    cfg = SimConfig(n_frames=30)
    n = SensorNoiseModel()
    scores = {}
    for name in ("lidar", "camera", "fusion"):
        motas = []
        for seed in range(3):
            gt = make_scene(seed, cfg)
            cam, lid = simulate_detections(gt, seed, cfg)
            trk, hyps = Tracker(), []
            for c, l in zip(cam, lid):
                c = attach_covariances(c, n) if name != "lidar" else []
                l = attach_covariances(l, n) if name != "camera" else []
                hyps.append(trk.step(fuse_frame(c, l) if (c and l) else (c or l), cfg.dt))
            motas.append(clear_mot(gt, hyps)["MOTA"])
        scores[name] = np.mean(motas)
    assert scores["fusion"] > scores["lidar"] and scores["fusion"] > scores["camera"]
