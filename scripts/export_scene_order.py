"""Export scene -> ordered samples (token, timestamp, ego translation) with the nuScenes devkit.

    pip install nuscenes-devkit
    python scripts/export_scene_order.py --dataroot data/nuscenes --version v1.0-mini --split mini_val --out scenes.json
"""

import argparse
import json


def main():
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--split", default="mini_val")
    ap.add_argument("--out", default="scenes.json")
    args = ap.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    wanted = set(create_splits_scenes()[args.split])
    scenes = {}
    for sc in nusc.scene:
        if sc["name"] not in wanted:
            continue
        samples, tok = [], sc["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
            pose = nusc.get("ego_pose", sd["ego_pose_token"])
            samples.append({"token": tok, "timestamp": s["timestamp"], "ego_translation": pose["translation"]})
            tok = s["next"]
        scenes[sc["name"]] = samples
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(scenes, f)
    print(f"{len(scenes)} scenes -> {args.out}")


if __name__ == "__main__":
    main()
