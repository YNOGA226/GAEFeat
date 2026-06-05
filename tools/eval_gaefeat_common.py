import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, rows, fieldnames) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return image


def resize_long_side(image: np.ndarray, max_side: int):
    if max_side <= 0:
        return image, 1.0
    height, width = image.shape[:2]
    long_side = max(height, width)
    if long_side <= max_side:
        return image, 1.0
    scale = float(max_side) / float(long_side)
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def limit_output(output: dict, top_k: int | None):
    if top_k is None or top_k <= 0 or output["scores"].numel() <= top_k:
        return output
    order = torch.argsort(output["scores"], descending=True)[:top_k]
    return {
        "keypoints": output["keypoints"][order],
        "scores": output["scores"][order],
        "descriptors": output["descriptors"][order],
    }


@torch.inference_mode()
def extract_limited(model, image_bgr: np.ndarray, top_k: int | None):
    return limit_output(model.extract(image_bgr), top_k)


def mutual_match(desc0: torch.Tensor, desc1: torch.Tensor, min_cossim: float):
    if desc0.numel() == 0 or desc1.numel() == 0:
        empty = torch.empty((0,), dtype=torch.long, device=desc0.device)
        return empty, empty.clone(), torch.empty((0,), dtype=desc0.dtype, device=desc0.device)
    sim = desc0 @ desc1.t()
    score01, idx01 = sim.max(dim=1)
    idx10 = sim.max(dim=0)[1]
    idx0 = torch.arange(idx01.shape[0], device=desc0.device)
    mutual = idx10[idx01] == idx0
    if min_cossim > -1.0:
        mutual = mutual & (score01 >= min_cossim)
    idx0 = idx0[mutual]
    idx1 = idx01[mutual]
    return idx0, idx1, score01[mutual]


def match_outputs(output0: dict, output1: dict, min_cossim: float):
    idx0, idx1, scores = mutual_match(output0["descriptors"], output1["descriptors"], min_cossim)
    points0 = output0["keypoints"][idx0].detach().cpu().numpy().astype(np.float32)
    points1 = output1["keypoints"][idx1].detach().cpu().numpy().astype(np.float32)
    return points0, points1, scores.detach().cpu().numpy().astype(np.float32)


def homography_inliers(points0: np.ndarray, points1: np.ndarray, threshold: float):
    if threshold <= 0 or len(points0) < 4:
        return None, 0
    try:
        _, mask = cv2.findHomography(points0, points1, cv2.RANSAC, threshold)
    except cv2.error:
        mask = None
    if mask is None:
        return np.zeros((len(points0),), dtype=bool), 0
    inlier_mask = mask.reshape(-1).astype(bool)
    return inlier_mask, int(inlier_mask.sum())


def draw_match_canvas(
    image0: np.ndarray,
    image1: np.ndarray,
    points0: np.ndarray,
    points1: np.ndarray,
    inlier_mask: np.ndarray | None,
    label: str,
    max_draw: int,
    inliers_only: bool,
) -> np.ndarray:
    height = max(image0.shape[0], image1.shape[0])
    width = image0.shape[1] + image1.shape[1]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[: image0.shape[0], : image0.shape[1]] = image0
    canvas[: image1.shape[0], image0.shape[1] :] = image1

    draw0 = points0
    draw1 = points1
    draw_mask = inlier_mask
    if inliers_only:
        if inlier_mask is None:
            draw0 = draw0[:0]
            draw1 = draw1[:0]
            draw_mask = None
        else:
            draw0 = draw0[inlier_mask]
            draw1 = draw1[inlier_mask]
            draw_mask = np.ones((len(draw0),), dtype=bool)
    if max_draw > 0 and len(draw0) > max_draw:
        chosen = np.linspace(0, len(draw0) - 1, max_draw).round().astype(np.int64)
        draw0 = draw0[chosen]
        draw1 = draw1[chosen]
        if draw_mask is not None:
            draw_mask = draw_mask[chosen]

    offset_x = image0.shape[1]
    for index, (point0, point1) in enumerate(zip(draw0, draw1)):
        if draw_mask is None or draw_mask[index]:
            color = (40, 230, 80)
        else:
            color = (60, 60, 230)
        p0 = tuple(np.round(point0).astype(int))
        p1 = tuple(np.round(point1 + np.array([offset_x, 0], dtype=np.float32)).astype(int))
        cv2.circle(canvas, p0, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, p0, p1, color, 1, lineType=cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (min(width, 980), 34), (0, 0, 0), -1)
    cv2.putText(canvas, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
