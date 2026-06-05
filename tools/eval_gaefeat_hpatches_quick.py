import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.gaefeat_wrapper import GAEFeat
from tools.eval_gaefeat_common import extract_limited, load_bgr, match_outputs, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Quick HPatches evaluation for GAEFeat.")
    parser.add_argument("--hpatches-root", type=Path, default=Path("./data/HPatch"))
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top-k", type=int, default=2048)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--min-cossim", type=float, default=-1.0)
    parser.add_argument("--max-sequences", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("./outputs/eval/hpatches_quick.json"))
    return parser.parse_args()


def warp_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 2)
    points_h = np.concatenate([points, np.ones((len(points), 1), dtype=np.float32)], axis=1)
    warped_h = (homography @ points_h.T).T
    return warped_h[:, :2] / np.maximum(warped_h[:, 2:3], 1e-6)


def homography_corner_error(homography_gt, homography_pred, shape_hw):
    height, width = shape_hw
    corners = np.array(
        [[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]],
        dtype=np.float32,
    )
    gt = warp_points(corners, homography_gt)
    pred = warp_points(corners, homography_pred)
    return float(np.mean(np.linalg.norm(gt - pred, axis=1)))


def sequence_bucket(name: str):
    return "illumination" if name.startswith("i_") else "viewpoint"


def set_model_device(model: GAEFeat, device_name: str):
    if not device_name:
        return
    device = torch.device(device_name)
    model.device = device
    model.net.to(device).eval()
    model.detector.to(device)
    model.sampler.to(device)


@torch.inference_mode()
def main():
    args = parse_args()
    if not args.hpatches_root.exists():
        raise FileNotFoundError(args.hpatches_root)
    model = GAEFeat(weight=str(args.weight), top_k=args.top_k, detect_threshold=args.threshold, device_name=args.device)
    set_model_device(model, args.device)

    sequence_dirs = sorted(path for path in args.hpatches_root.iterdir() if path.is_dir())
    if args.max_sequences > 0:
        sequence_dirs = sequence_dirs[: args.max_sequences]

    buckets = {
        "overall": {"pairs": 0, "matches": 0, "matched_pairs": 0, "mma": {thr: 0.0 for thr in range(1, 10)}, "mha": {thr: 0.0 for thr in (3, 5, 7)}},
        "illumination": {"pairs": 0, "matches": 0, "matched_pairs": 0, "mma": {thr: 0.0 for thr in range(1, 10)}, "mha": {thr: 0.0 for thr in (3, 5, 7)}},
        "viewpoint": {"pairs": 0, "matches": 0, "matched_pairs": 0, "mma": {thr: 0.0 for thr in range(1, 10)}, "mha": {thr: 0.0 for thr in (3, 5, 7)}},
    }
    iterator = tqdm(sequence_dirs, desc="hpatches") if tqdm is not None else sequence_dirs
    for sequence_dir in iterator:
        image0 = load_bgr(sequence_dir / "1.ppm")
        output0 = extract_limited(model, image0, args.top_k)
        shape0 = image0.shape[:2]
        for image_index in range(2, 7):
            image1 = load_bgr(sequence_dir / f"{image_index}.ppm")
            output1 = extract_limited(model, image1, args.top_k)
            points0, points1, _ = match_outputs(output0, output1, args.min_cossim)
            homography_gt = np.loadtxt(sequence_dir / f"H_1_{image_index}").astype(np.float32)
            if len(points0):
                warped = warp_points(points0, homography_gt)
                errors = np.linalg.norm(warped - points1, axis=1)
            else:
                errors = np.array([float("inf")], dtype=np.float32)

            homography_error = float("inf")
            if len(points0) >= 4:
                method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
                homography_pred, _ = cv2.findHomography(points0, points1, method)
                if homography_pred is not None:
                    homography_error = homography_corner_error(homography_gt, homography_pred.astype(np.float32), shape0)

            for bucket_name in ("overall", sequence_bucket(sequence_dir.name)):
                bucket = buckets[bucket_name]
                bucket["pairs"] += 1
                bucket["matches"] += int(len(points0))
                bucket["matched_pairs"] += int(len(points0) > 0)
                for thr in range(1, 10):
                    bucket["mma"][thr] += float(np.mean(errors <= thr))
                for thr in (3, 5, 7):
                    bucket["mha"][thr] += float(homography_error <= thr)

    results = {}
    for bucket_name, bucket in buckets.items():
        pair_count = max(bucket["pairs"], 1)
        results[bucket_name] = {
            "pairs": int(bucket["pairs"]),
            "pairs_with_matches": int(bucket["matched_pairs"]),
            "avg_matches": float(bucket["matches"] / pair_count),
            "MMA@1px": float(bucket["mma"][1] / pair_count),
            "MMA@3px": float(bucket["mma"][3] / pair_count),
            "MMA@5px": float(bucket["mma"][5] / pair_count),
            "MHA@3px": float(bucket["mha"][3] / pair_count),
            "MHA@5px": float(bucket["mha"][5] / pair_count),
            "MHA@7px": float(bucket["mha"][7] / pair_count),
        }
    payload = {
        "weight": str(args.weight),
        "hpatches_root": str(args.hpatches_root),
        "sequences": len(sequence_dirs),
        "top_k": args.top_k,
        "threshold": args.threshold,
        "min_cossim": args.min_cossim,
        "results": results,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
