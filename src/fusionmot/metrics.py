"""CLEAR-MOT metrics with BEV center-distance matching (the nuScenes tracking convention).

Matching follows the standard CLEAR procedure: a ground-truth/hypothesis correspondence from
the previous frame is kept if it is still within the distance threshold; remaining objects are
matched with the Hungarian algorithm. An identity switch is counted when a ground-truth object
is matched to a different hypothesis id than the last time it was matched.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_BINS = ((0, 20), (20, 40), (40, 60), (60, 80))


def clear_mot(gt_frames: Sequence[Sequence[Dict]], hyp_frames: Sequence[Sequence[Dict]],
              threshold: float = 2.0, ego_xy=(0.0, 0.0), bins=DEFAULT_BINS) -> Dict:
    """gt/hyp frames: lists (one per frame) of dicts with keys ``id``, ``cls``, ``box``."""
    assert len(gt_frames) == len(hyp_frames)
    n_gt = fp = fn = idsw = 0
    dists: List[float] = []
    last_match: Dict = {}           # gt id -> hyp id (last time matched)
    prev: Dict = {}                 # gt id -> hyp id (previous frame)
    bin_tot = np.zeros(len(bins))
    bin_hit = np.zeros(len(bins))

    for gts, hyps in zip(gt_frames, hyp_frames):
        n_gt += len(gts)
        g_pos = np.array([g["box"][:2] for g in gts]).reshape(-1, 2)
        h_pos = np.array([h["box"][:2] for h in hyps]).reshape(-1, 2)
        D = np.linalg.norm(g_pos[:, None, :] - h_pos[None, :, :], axis=2) if len(gts) and len(hyps) \
            else np.zeros((len(gts), len(hyps)))
        for gi, g in enumerate(gts):  # class must agree
            for hi, h in enumerate(hyps):
                if g["cls"] != h["cls"]:
                    D[gi, hi] = np.inf

        matches = {}
        h_index = {h["id"]: hi for hi, h in enumerate(hyps)}
        for gi, g in enumerate(gts):  # keep continuing correspondences
            hid = prev.get(g["id"])
            if hid is not None and hid in h_index and D[gi, h_index[hid]] <= threshold:
                matches[gi] = h_index[hid]
        free_g = [gi for gi in range(len(gts)) if gi not in matches]
        free_h = [hi for hi in range(len(hyps)) if hi not in matches.values()]
        if free_g and free_h:
            sub = D[np.ix_(free_g, free_h)]
            sub = np.where(sub <= threshold, sub, 1e6)
            rows, cols = linear_sum_assignment(sub)
            for r, c in zip(rows, cols):
                if sub[r, c] <= threshold:
                    matches[free_g[r]] = free_h[c]

        cur = {}
        for gi, hi in matches.items():
            gid, hid = gts[gi]["id"], hyps[hi]["id"]
            if gid in last_match and last_match[gid] != hid:
                idsw += 1
            last_match[gid] = hid
            cur[gid] = hid
            dists.append(float(D[gi, hi]))
        prev = cur
        fn += len(gts) - len(matches)
        fp += len(hyps) - len(matches)

        for gi, g in enumerate(gts):
            r = float(np.hypot(g["box"][0] - ego_xy[0], g["box"][1] - ego_xy[1]))
            for k, (lo, hi_) in enumerate(bins):
                if lo <= r < hi_:
                    bin_tot[k] += 1
                    bin_hit[k] += gi in matches

    mota = 1.0 - (fn + fp + idsw) / n_gt if n_gt else float("nan")
    return {
        "MOTA": mota,
        "MOTP_m": float(np.mean(dists)) if dists else float("nan"),
        "recall": 1.0 - fn / n_gt if n_gt else float("nan"),
        "FP": fp, "FN": fn, "IDSW": idsw, "num_gt": n_gt,
        "recall_by_range": {f"{lo}-{hi_}m": (float(bin_hit[k] / bin_tot[k]) if bin_tot[k] else None)
                            for k, (lo, hi_) in enumerate(bins)},
    }
