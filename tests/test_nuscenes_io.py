import json

import numpy as np
import pytest

from fusionmot.nuscenes_io import load_detections, quat_to_yaw, write_tracking, yaw_to_quat


@pytest.mark.parametrize("yaw", [-3.0, -1.0, 0.0, 0.7, 3.1])
def test_quaternion_round_trip(yaw):
    assert quat_to_yaw(yaw_to_quat(yaw)) == pytest.approx(yaw)


def test_load_and_write_round_trip(tmp_path):
    src = {"meta": {}, "results": {"tok1": [
        {"sample_token": "tok1", "translation": [1, 2, 3], "size": [1.9, 4.5, 1.6],
         "rotation": yaw_to_quat(0.5), "velocity": [0, 0], "detection_name": "car",
         "detection_score": 0.9, "attribute_name": ""},
        {"sample_token": "tok1", "translation": [0, 0, 0], "size": [1, 1, 1],
         "rotation": [1, 0, 0, 0], "velocity": [0, 0], "detection_name": "barrier",
         "detection_score": 0.9, "attribute_name": ""}]}}
    p = tmp_path / "dets.json"
    p.write_text(json.dumps(src))
    dets = load_detections(str(p))
    assert len(dets["tok1"]) == 1                     # barrier is not a tracking class
    d = dets["tok1"][0]
    assert np.allclose(d.box, [1, 2, 3, 4.5, 1.9, 1.6, 0.5])  # [w,l,h] -> [l,w,h]

    out = tmp_path / "trk.json"
    write_tracking({"tok1": [{"id": "s_1", "cls": "car", "box": d.box, "velocity": np.array([1.0, 0, 0]),
                              "score": 0.9}]}, str(out))
    r = json.loads(out.read_text())["results"]["tok1"][0]
    assert r["size"] == [1.9, 4.5, 1.6] and r["tracking_id"] == "s_1"
    assert quat_to_yaw(r["rotation"]) == pytest.approx(0.5)
