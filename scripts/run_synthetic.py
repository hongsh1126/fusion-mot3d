"""Seeded ablation on synthetic scenes: LiDAR-only, camera-only, and two fusion variants.

    python scripts/run_synthetic.py --scenes 30 --out results

Writes results/synthetic_ablation.json, results/synthetic_ablation.md and
results/recall_by_range.png. These are pipeline checks on simulated sensors, not benchmark results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fusionmot import SensorNoiseModel, Tracker, TrackerConfig, clear_mot, fuse_frame  # noqa: E402
from fusionmot.fusion import attach_covariances  # noqa: E402
from fusionmot.sim import SimConfig, make_scene, simulate_detections  # noqa: E402

VARIANTS = {
    "lidar_only": dict(use_cam=False, use_lidar=True, mode="range_aware"),
    "camera_only": dict(use_cam=True, use_lidar=False, mode="range_aware"),
    "fusion_fixed_cov": dict(use_cam=True, use_lidar=True, mode="fixed"),
    "fusion_range_aware": dict(use_cam=True, use_lidar=True, mode="range_aware"),
    # Robustness: the tracker's camera depth model is wrong by a factor of 2 in either direction.
    "fusion_range_aware_depth_x0.5": dict(use_cam=True, use_lidar=True, mode="range_aware", cam_depth_scale=0.5),
    "fusion_range_aware_depth_x2": dict(use_cam=True, use_lidar=True, mode="range_aware", cam_depth_scale=2.0),
}


def run_variant(name: str, seeds, sim_cfg: SimConfig, noise: SensorNoiseModel, trk_cfg: TrackerConfig):
    v = VARIANTS[name]
    scale = v.get("cam_depth_scale", 1.0)
    if scale != 1.0:
        noise = replace(noise, cam_depth_a=noise.cam_depth_a * scale, cam_depth_b=noise.cam_depth_b * scale)
    per_scene = []
    for seed in seeds:
        gt = make_scene(seed, sim_cfg)
        cam, lid = simulate_detections(gt, seed, sim_cfg)
        tracker = Tracker(trk_cfg)
        hyps = []
        for c, l in zip(cam, lid):
            c = attach_covariances(c, noise, mode=v["mode"]) if v["use_cam"] else []
            l = attach_covariances(l, noise, mode=v["mode"]) if v["use_lidar"] else []
            dets = fuse_frame(c, l) if (c and l) else (c or l)
            hyps.append(tracker.step(dets, sim_cfg.dt))
        per_scene.append(clear_mot(gt, hyps, threshold=2.0))
    return aggregate(per_scene)


def aggregate(rows):
    tot = {k: sum(r[k] for r in rows) for k in ("FP", "FN", "IDSW", "num_gt")}
    tot["MOTA"] = 1.0 - (tot["FN"] + tot["FP"] + tot["IDSW"]) / tot["num_gt"]
    tot["recall"] = 1.0 - tot["FN"] / tot["num_gt"]
    tot["MOTP_m"] = float(np.nanmean([r["MOTP_m"] for r in rows]))
    mota = np.array([r["MOTA"] for r in rows])
    tot["MOTA_scene_mean"] = float(mota.mean())
    tot["MOTA_scene_std"] = float(mota.std(ddof=1)) if len(mota) > 1 else 0.0
    bins = rows[0]["recall_by_range"].keys()
    tot["recall_by_range"] = {b: float(np.nanmean([r["recall_by_range"][b] for r in rows
                                                   if r["recall_by_range"][b] is not None])) for b in bins}
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    seeds = list(range(args.seed0, args.seed0 + args.scenes))
    sim_cfg, noise, trk_cfg = SimConfig(), SensorNoiseModel(), TrackerConfig()
    results = {name: run_variant(name, seeds, sim_cfg, noise, trk_cfg) for name in VARIANTS}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "synthetic_ablation.json"), "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "sim_config": sim_cfg.__dict__, "tracker_config": trk_cfg.__dict__,
                   "noise_model": noise.__dict__, "results": results}, f, indent=2)

    bins = list(next(iter(results.values()))["recall_by_range"].keys())
    lines = ["| Variant | MOTA | MOTA per scene (mean +/- sd) | Recall | MOTP (m) | IDSW | FP | FN | "
             + " | ".join(f"Recall {b}" for b in bins) + " |",
             "|---" * (8 + len(bins)) + "|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['MOTA']:.3f} | {r['MOTA_scene_mean']:.3f} +/- {r['MOTA_scene_std']:.3f} | "
                     f"{r['recall']:.3f} | {r['MOTP_m']:.3f} | {r['IDSW']} | {r['FP']} | {r['FN']} | "
                     + " | ".join(f"{r['recall_by_range'][b]:.3f}" for b in bins) + " |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "synthetic_ablation.md"), "w", encoding="utf-8") as f:
        f.write(f"Synthetic pipeline check, {len(seeds)} seeded scenes (seeds {seeds[0]}-{seeds[-1]}).\n\n{table}\n")
    print(table)

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        x = np.arange(len(bins))
        shown = [n for n in results if "depth_x" not in n]
        wbar = 0.8 / len(shown)
        for k, name in enumerate(shown):
            ax.bar(x + (k - (len(shown) - 1) / 2) * wbar, [results[name]["recall_by_range"][b] for b in bins],
                   wbar, label=name)
        ax.set_xticks(x, bins)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Tracking recall")
        ax.set_xlabel("Ground-truth range")
        ax.set_title("Synthetic pipeline check: tracking recall by range")
        ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "recall_by_range.png"), dpi=150)


if __name__ == "__main__":
    main()
