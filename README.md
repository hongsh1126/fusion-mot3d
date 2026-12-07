# fusion-mot3d: reliability-aware camera-LiDAR fusion for 3D multi-object tracking

[![tests](https://github.com/hongsh1126/fusion-mot3d/actions/workflows/tests.yml/badge.svg)](https://github.com/hongsh1126/fusion-mot3d/actions/workflows/tests.yml)

A compact, tested tracking-by-detection stack for 3D traffic agents. It takes camera and LiDAR
3D detections, fuses them with **range-dependent measurement uncertainty**, and tracks them with a
Kalman filter and Hungarian association. It reads and writes the official nuScenes detection and
tracking formats.

This repository extends my earlier perception studies from detection to tracking:

| Repository | What it covers |
|---|---|
| [TR-C](https://github.com/hongsh1126/TR-C) | Locked KITTI benchmark of camera-first, range-gated camera-LiDAR **detection** (recall, geometry, response time by range) |
| [nuScenes](https://github.com/hongsh1126/nuScenes) | End-to-end validation of the range-gated pipeline on nuScenes mini |
| [DriveReliability](https://github.com/hongsh1126/DriveReliability) | Reproducible camera detection baseline for reliability-aware perception (BDD100K) |
| **fusion-mot3d** (this repo) | Fusion of the two sensor arms and **3D multi-object tracking** with range-aware uncertainty |

The idea carried over from those studies: a LiDAR detector loses recall with distance while
a camera keeps detecting but its depth error grows fast. Instead of trusting each sensor
equally at every range, each detection gets a covariance that reflects how reliable that sensor
is *at that distance and along that viewing ray*. Fusion and data association both use it.

## Scope (please read)

* The numbers below come from **seeded synthetic scenes with simulated detectors**. They check that
  fusion, association, track management and metrics work and interact as intended. They are
  **not** benchmark results, and no claim about real-world tracking accuracy should be drawn from them.
* In the simulation the tracker's noise model has the same form as the simulated sensors. The
  robustness rows show what happens when that model is wrong by a factor of two.
* On real data, the noise parameters should be fitted on a calibration split and frozen before
  testing, as in the TR-C protocol. `scripts/track_nuscenes.py` runs the tracker on nuScenes
  detection files; no nuScenes tracking result is reported here yet.

## What is implemented

| Module | Contents |
|---|---|
| `geometry.py` | Rotated BEV IoU and 3D IoU (Sutherland-Hodgman clipping, no external geometry library), angle wrapping |
| `fusion.py` | `SensorNoiseModel` (LiDAR: error grows slowly with range; camera: depth error grows with range, covariance elongated along the viewing ray), per-class Hungarian camera-LiDAR matching with a chi-square gate, information-form fusion |
| `kalman.py` | 10-state constant-velocity box filter, heading front/back-flip handling, Joseph-form update |
| `tracker.py` | Per-class Mahalanobis association that uses each detection's own covariance, track birth/confirmation/deletion |
| `metrics.py` | CLEAR-MOT (MOTA, MOTP, IDSW, FP, FN) with nuScenes-style 2 m center-distance matching, recall by range bin |
| `sim.py` | Seeded multi-agent scenes (cars, pedestrians) and simulated camera/LiDAR detectors with range-dependent recall, noise and false positives |
| `nuscenes_io.py` | nuScenes `results_nusc.json` reader and tracking-submission writer (size-order and quaternion conversion handled) |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                                # 27 tests
python scripts/run_synthetic.py --scenes 30 --out results
```

The run takes about 20 seconds on one CPU core and writes `results/synthetic_ablation.{json,md}`
and `results/recall_by_range.png`.

## Synthetic pipeline check (30 seeded scenes, 2 Hz, 40 frames each)

| Variant | MOTA | Recall | MOTP (m) | IDSW | Recall 0-20 m | 20-40 m | 40-60 m | 60-80 m |
|---|---|---|---|---|---|---|---|---|
| LiDAR only | 0.648 | 0.666 | 0.229 | 309 | 0.910 | 0.883 | 0.672 | 0.390 |
| Camera only | 0.729 | 0.817 | 0.680 | 387 | 0.858 | 0.860 | 0.820 | 0.755 |
| Fusion, fixed covariance | 0.642 | 0.865 | 0.325 | 2558 | 0.940 | 0.944 | 0.896 | 0.750 |
| **Fusion, range-aware covariance** | **0.864** | **0.924** | 0.286 | 687 | 0.939 | 0.945 | 0.930 | 0.891 |
| Range-aware, camera depth model x0.5 | 0.676 | 0.886 | 0.325 | 2430 | 0.937 | 0.939 | 0.899 | 0.811 |
| Range-aware, camera depth model x2 | 0.875 | 0.926 | 0.280 | 530 | 0.940 | 0.948 | 0.932 | 0.890 |

![Tracking recall by range](results/recall_by_range.png)

What the check shows:

1. **Fusion with a fixed covariance can be worse than one sensor alone.** Adding far camera
   detections with an over-confident depth produces many identity switches and false tracks.
   It has the highest recall of the single-covariance variants but the lowest MOTA.
2. **Range-aware covariance turns the same detections into a gain**: higher MOTA, and recall at
   60-80 m goes from 0.39 (LiDAR only) to 0.89. Long-range recall is exactly where a camera-first,
   range-gated design is meant to help.
3. **The failure mode is asymmetric.** Underestimating camera depth noise by 2x brings most of the
   fixed-covariance problems back. Overestimating it by 2x is harmless here. In practice the
   uncertainty model should be calibrated conservatively.

## Tracking nuScenes detections

```bash
pip install nuscenes-devkit
python scripts/export_scene_order.py --dataroot data/nuscenes --version v1.0-mini --split mini_val --out scenes.json
python scripts/track_nuscenes.py --lidar-dets lidar_results_nusc.json \
    --camera-dets camera_results_nusc.json --scenes scenes.json --out tracking_results.json
python -m nuscenes.eval.tracking.evaluate tracking_results.json --eval_set mini_val \
    --dataroot data/nuscenes --version v1.0-mini --output_dir eval_out
```

Any detector that exports the nuScenes detection format can be used for either arm (for example,
a PointPillars or CenterPoint checkpoint run through MMDetection3D as in the
[nuScenes](https://github.com/hongsh1126/nuScenes) repository). nuScenes data are not included;
download them from [nuscenes.org](https://www.nuscenes.org) under its terms of use.

## Limitations and next steps

* Constant-velocity motion model; a CTRV or learned motion model would help turning vehicles.
* Association uses BEV position only; adding appearance or IoU terms would reduce identity switches in dense scenes.
* Noise parameters are illustrative; fitting them per class and per range bin on a calibration split is the next step, followed by a locked nuScenes evaluation.

## License

MIT (see `LICENSE`). nuScenes and any detector checkpoints have their own licenses.
