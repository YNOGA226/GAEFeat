"""
Robot RGB-D self-supervised training for GAEFeat.

The network input remains RGB-only. Depth maps, calibrated camera poses and
depth-derived normals are used only to build training supervision.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def parse_training_resolution(text: str):
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if len(values) != 2:
        raise argparse.ArgumentTypeError("--training-res expects width,height")
    return values[0], values[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Train GAEFeat with robot RGB-D reprojection supervision.")
    parser.add_argument("--name", type=str, default="GAEFeat_robot_stage1")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("./data/robot_dataset"),
    )
    parser.add_argument("--pairs", type=str, default="robot_pairs_handeye.json")
    parser.add_argument("--ckpt-save-path", type=Path, default=Path("./trained_weights/gaefeat_robot"))
    parser.add_argument("--init-weight", type=Path, default=Path(""))
    parser.add_argument("--n-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma-steplr", type=float, default=0.5)
    parser.add_argument("--step-size", type=int, default=1000)
    parser.add_argument("--training-res", type=parse_training_resolution, default=(800, 608))
    parser.add_argument("--device-num", type=str, default="0")
    parser.add_argument("--save-ckpt-every", type=int, default=100)
    parser.add_argument("--min-corrs", type=int, default=30)
    parser.add_argument("--max-corrs", type=int, default=2048)
    parser.add_argument("--desc-temperature", type=float, default=10.0)
    parser.add_argument("--lambda-desc", type=float, default=1.0)
    parser.add_argument("--lambda-boost-desc", type=float, default=1.0)
    parser.add_argument("--lambda-keypoint", type=float, default=0.5)
    parser.add_argument("--lambda-normal", type=float, default=0.2)
    parser.add_argument("--lambda-geometry-consistency", type=float, default=0.05)
    parser.add_argument("--keypoint-neg-ratio", type=int, default=32)
    parser.add_argument("--depth-pad-size", type=int, default=2000)
    parser.add_argument("--freeze-backbone", action="store_true", default=True)
    parser.add_argument("--freeze-feature-booster", action="store_true")
    parser.add_argument("--train-backbone", action="store_true", help="Override --freeze-backbone and train all layers.")
    parser.add_argument("--dry-run", action="store_true", help="Run one optimization step for a quick sanity check.")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_num
    if args.train_backbone:
        args.freeze_backbone = False
    if args.dry_run:
        args.n_steps = 1
        args.save_ckpt_every = 1
    return args


ARGS = parse_args()

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch import optim
from torch.utils.data import DataLoader, Dataset

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

try:
    import setproctitle
except Exception:
    setproctitle = None

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from models.gaefeat_model import GAEFeatModel
from utils.config import featureboost_config


def resolve_path(root: Path, relative_or_abs: str) -> Path:
    path = Path(relative_or_abs)
    return path if path.is_absolute() else root / path


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_color_tensor(path: Path, size_wh):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    orig_h, orig_w = image.shape[:2]
    image = cv2.resize(image, size_wh, interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0
    scale = torch.tensor([orig_w / size_wh[0], orig_h / size_wh[1]], dtype=torch.float32)
    return tensor, scale


def read_depth_padded(path: Path, scale: float, pad_size: int):
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Unable to read depth: {path}")
    depth = depth.astype(np.float32) * float(scale)
    height, width = depth.shape
    canvas_size = max(int(pad_size), height, width)
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    canvas[:height, :width] = depth
    return torch.from_numpy(canvas)


def read_normal_and_mask(normal_path: Path, mask_path: Path, size_wh):
    normal = np.load(normal_path).astype(np.float32)
    if normal.ndim != 3:
        raise ValueError(f"Normal map must be 3D, got {normal.shape}: {normal_path}")
    if normal.shape[0] == 3:
        normal = np.transpose(normal, (1, 2, 0))
    normal = cv2.resize(normal, size_wh, interpolation=cv2.INTER_LINEAR)
    norm = np.linalg.norm(normal, axis=2, keepdims=True)
    normal = np.divide(normal, np.maximum(norm, 1e-6), out=np.zeros_like(normal), where=norm > 1e-6)
    normal_t = torch.from_numpy(normal).float().permute(2, 0, 1)

    mask = np.load(mask_path).astype(np.float32)
    if mask.ndim == 3:
        mask = mask[0] if mask.shape[0] == 1 else mask[..., 0]
    mask = cv2.resize(mask, size_wh, interpolation=cv2.INTER_NEAREST)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0)
    return normal_t, mask_t


class RobotRGBDPairDataset(Dataset):
    def __init__(self, dataset_root: Path, pairs: str, training_res, depth_pad_size: int):
        self.root = dataset_root
        pair_path = resolve_path(dataset_root, pairs)
        payload = read_json(pair_path)
        self.records = payload["records"]
        self.training_res = training_res
        self.depth_pad_size = depth_pad_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index % len(self.records)]
        size_wh = self.training_res
        depth_scale = float(record.get("depth_scale", record.get("teacher_depth_scale", 0.001)))

        image0, scale0 = read_color_tensor(resolve_path(self.root, record["image0"]), size_wh)
        image1, scale1 = read_color_tensor(resolve_path(self.root, record["image1"]), size_wh)
        depth0 = read_depth_padded(resolve_path(self.root, record["depth0"]), depth_scale, self.depth_pad_size)
        depth1 = read_depth_padded(resolve_path(self.root, record["depth1"]), depth_scale, self.depth_pad_size)
        normal0, mask0 = read_normal_and_mask(
            resolve_path(self.root, record["normal_teacher0"]),
            resolve_path(self.root, record["mask_teacher0"]),
            size_wh,
        )
        normal1, mask1 = read_normal_and_mask(
            resolve_path(self.root, record["normal_teacher1"]),
            resolve_path(self.root, record["mask_teacher1"]),
            size_wh,
        )

        return {
            "image0": image0,
            "image1": image1,
            "depth0": depth0,
            "depth1": depth1,
            "T_0to1": torch.tensor(record["T_0to1"], dtype=torch.float32),
            "T_1to0": torch.tensor(record["T_1to0"], dtype=torch.float32),
            "K0": torch.tensor(record["intrinsics0"], dtype=torch.float32),
            "K1": torch.tensor(record["intrinsics1"], dtype=torch.float32),
            "scale0": scale0,
            "scale1": scale1,
            "normal0": normal0,
            "normal1": normal1,
            "normal_mask0": mask0,
            "normal_mask1": mask1,
            "pair_id": torch.tensor(index, dtype=torch.long),
        }


def freeze_gaefeat_backbone(model) -> None:
    trainable_prefixes = (
        "keypoint_head",
        "descriptor_head",
        "geometry_enhance",
        "depth_head",
        "feature_boost",
        "fine_matcher",
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(trainable_prefixes)


def freeze_feature_booster(model) -> None:
    for name, parameter in model.named_parameters():
        if name.startswith("feature_boost"):
            parameter.requires_grad = False


def dual_softmax_loss(desc0, desc1, temperature: float):
    logits = (desc0 @ desc1.t()) * temperature
    target = torch.arange(desc0.shape[0], device=desc0.device)
    loss = F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target)
    with torch.no_grad():
        acc0 = (logits.argmax(dim=1) == target).float().mean()
        acc1 = (logits.argmax(dim=0) == target).float().mean()
        acc = ((acc0 + acc1) * 0.5).item()
    return loss, acc


def filter_and_subsample_points(points, height: int, width: int, max_corrs: int):
    valid = (
        (points[:, 0] >= 0)
        & (points[:, 0] < width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < height)
        & (points[:, 2] >= 0)
        & (points[:, 2] < width)
        & (points[:, 3] >= 0)
        & (points[:, 3] < height)
    )
    points = points[valid]
    if max_corrs > 0 and points.shape[0] > max_corrs:
        indices = torch.randperm(points.shape[0], device=points.device)[:max_corrs]
        points = points[indices]
    return points


def descriptor_loss_from_correspondences(descs0, descs1, positives, min_corrs: int, max_corrs: int, temperature: float):
    batch_size, _, height, width = descs0.shape
    losses = []
    accuracies = []
    valid_counts = []
    descs0 = F.normalize(descs0, p=2, dim=1, eps=1e-6)
    descs1 = F.normalize(descs1, p=2, dim=1, eps=1e-6)
    for batch_index in range(batch_size):
        points = filter_and_subsample_points(positives[batch_index].to(descs0.device), height, width, max_corrs)
        valid_counts.append(int(points.shape[0]))
        if points.shape[0] < min_corrs:
            continue
        pts0 = points[:, :2].long()
        pts1 = points[:, 2:].long()
        sampled0 = descs0[batch_index, :, pts0[:, 1], pts0[:, 0]].t()
        sampled1 = descs1[batch_index, :, pts1[:, 1], pts1[:, 0]].t()
        loss, acc = dual_softmax_loss(sampled0, sampled1, temperature)
        losses.append(loss)
        accuracies.append(acc)
    if not losses:
        return descs0.sum() * 0.0, 0.0, valid_counts
    return torch.stack(losses).mean(), float(np.mean(accuracies)), valid_counts


def keypoint_loss_one_side(kpt_logits, positives_side, min_corrs: int, neg_ratio: int):
    batch_size, channels, height, width = kpt_logits.shape
    if channels != 65:
        raise ValueError(f"Expected 65 keypoint channels, got {channels}")
    losses = []
    accuracies = []
    for batch_index in range(batch_size):
        points = positives_side[batch_index].to(kpt_logits.device)
        valid = (
            (points[:, 0] >= 0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0)
            & (points[:, 1] < height)
        )
        points = points[valid]
        if points.shape[0] < min_corrs:
            continue

        labels = torch.full((height, width), 64, dtype=torch.long, device=kpt_logits.device)
        cell_x = points[:, 0].floor().long().clamp(0, width - 1)
        cell_y = points[:, 1].floor().long().clamp(0, height - 1)
        offset_x = ((points[:, 0] - cell_x.float()) * 8.0).long().clamp(0, 7)
        offset_y = ((points[:, 1] - cell_y.float()) * 8.0).long().clamp(0, 7)
        labels[cell_y, cell_x] = offset_x + 8 * offset_y

        flat_labels = labels.reshape(-1)
        positive = torch.nonzero(flat_labels < 64, as_tuple=False).flatten()
        negative = torch.nonzero(flat_labels == 64, as_tuple=False).flatten()
        if positive.numel() == 0:
            continue
        negative_count = min(negative.numel(), max(positive.numel() * neg_ratio, positive.numel()))
        negative = negative[torch.randperm(negative.numel(), device=kpt_logits.device)[:negative_count]]
        selected = torch.cat([positive, negative], dim=0)

        logits = kpt_logits[batch_index].permute(1, 2, 0).reshape(-1, 65)[selected]
        target = flat_labels[selected]
        loss = F.cross_entropy(logits, target)
        with torch.no_grad():
            acc = (logits.argmax(dim=1) == target).float().mean().item()
        losses.append(loss)
        accuracies.append(acc)
    if not losses:
        return kpt_logits.sum() * 0.0, 0.0
    return torch.stack(losses).mean(), float(np.mean(accuracies))


def normal_loss(predicted, target, mask):
    if target.shape[-2:] != predicted.shape[-2:]:
        target = F.interpolate(target, size=predicted.shape[-2:], mode="bilinear", align_corners=False)
        mask = F.interpolate(mask, size=predicted.shape[-2:], mode="nearest")
    predicted = F.normalize(predicted, p=2, dim=1, eps=1e-6)
    target = F.normalize(target, p=2, dim=1, eps=1e-6)
    dot = (predicted * target).sum(dim=1, keepdim=True).clamp(-0.999, 0.999)
    valid = (mask > 0.5) & torch.isfinite(dot) & (target.abs().sum(dim=1, keepdim=True) > 1e-4)
    if valid.sum() == 0:
        return predicted.sum() * 0.0
    return torch.acos(dot[valid]).mean()


def geometry_consistency_loss(*geometry_aux_items):
    losses = []
    for aux in geometry_aux_items:
        base = F.normalize(aux["base_descriptor"], p=2, dim=1, eps=1e-6)
        enhanced = F.normalize(aux["enhanced_descriptor"], p=2, dim=1, eps=1e-6)
        cosine = (base * enhanced).sum(dim=1).clamp(-1.0, 1.0)
        losses.append((1.0 - cosine).mean())
    if not losses:
        raise ValueError("geometry_consistency_loss expects at least one geometry aux item")
    return torch.stack(losses).mean()


@torch.no_grad()
def create_meshgrid_xy(height: int, width: int, device):
    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x, grid_y], dim=-1)


@torch.no_grad()
def warp_kpts_robot(kpts0, depth0, depth1, T_0to1, K0, K1, depth_threshold: float = 0.03):
    batch_size, num_points, _ = kpts0.shape
    height0, width0 = depth0.shape[1:3]
    height1, width1 = depth1.shape[1:3]

    kpts0_long = kpts0.round().long()
    kpts0_x = kpts0_long[..., 0].clamp(0, width0 - 1)
    kpts0_y = kpts0_long[..., 1].clamp(0, height0 - 1)
    kpts0_depth = torch.stack(
        [depth0[i, kpts0_y[i], kpts0_x[i]] for i in range(batch_size)],
        dim=0,
    )
    nonzero_mask = kpts0_depth > 0

    kpts0_h = torch.cat([kpts0, torch.ones_like(kpts0[:, :, :1])], dim=-1) * kpts0_depth[..., None]
    kpts0_cam = torch.linalg.inv(K0) @ kpts0_h.transpose(2, 1)
    warped_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]
    warped_depth = warped_cam[:, 2, :]
    warped_h = (K1 @ warped_cam).transpose(2, 1)
    warped = warped_h[:, :, :2] / (warped_h[:, :, [2]] + 1e-6)

    covisible = (
        (warped_depth > 0)
        & (warped[:, :, 0] >= 0)
        & (warped[:, :, 0] < width1)
        & (warped[:, :, 1] >= 0)
        & (warped[:, :, 1] < height1)
    )
    warped_long = warped.round().long()
    warped_x = warped_long[..., 0].clamp(0, width1 - 1)
    warped_y = warped_long[..., 1].clamp(0, height1 - 1)
    sampled_depth1 = torch.stack(
        [depth1[i, warped_y[i], warped_x[i]] for i in range(batch_size)],
        dim=0,
    )
    target_valid = sampled_depth1 > 0
    depth_consistent = (sampled_depth1 - warped_depth).abs() < depth_threshold
    valid_mask = nonzero_mask & covisible & target_valid & depth_consistent
    return valid_mask, warped


@torch.no_grad()
def spvs_coarse_robot(data, coarse_scale: int = 8):
    device = data["image0"].device
    batch_size, _, height0, width0 = data["image0"].shape
    _, _, height1, width1 = data["image1"].shape
    coarse_h0, coarse_w0 = height0 // coarse_scale, width0 // coarse_scale
    coarse_h1, coarse_w1 = height1 // coarse_scale, width1 // coarse_scale

    scale0 = coarse_scale * data["scale0"][:, None, :]
    scale1 = coarse_scale * data["scale1"][:, None, :]
    grid1_c = create_meshgrid_xy(coarse_h1, coarse_w1, device).reshape(1, coarse_h1 * coarse_w1, 2)
    grid1_c = grid1_c.repeat(batch_size, 1, 1)
    grid1_i = scale1 * grid1_c

    valid_1to0, warped_1to0 = warp_kpts_robot(
        grid1_i, data["depth1"], data["depth0"], data["T_1to0"], data["K1"], data["K0"]
    )
    valid_0to1, warped_cycle = warp_kpts_robot(
        warped_1to0, data["depth0"], data["depth1"], data["T_0to1"], data["K0"], data["K1"]
    )
    cycle_error = torch.linalg.norm(grid1_i - warped_cycle, dim=-1)
    mutual = (cycle_error < 3.0) & valid_1to0 & valid_0to1

    batched_corrs = [
        torch.cat(
            [
                warped_1to0[i, mutual[i]] / data["scale0"][i],
                grid1_i[i, mutual[i]] / data["scale1"][i],
            ],
            dim=-1,
        )
        for i in range(batch_size)
    ]

    correspondences = []
    for pts in batched_corrs:
        if pts.numel() == 0:
            correspondences.append(torch.empty((0, 4), device=device, dtype=torch.float32))
            continue
        src_pts = pts[:, :2] / coarse_scale
        tgt_pts = pts[:, 2:] / coarse_scale
        valid = (
            (src_pts[:, 0] >= 0)
            & (src_pts[:, 0] < coarse_w0)
            & (src_pts[:, 1] >= 0)
            & (src_pts[:, 1] < coarse_h0)
            & (tgt_pts[:, 0] >= 0)
            & (tgt_pts[:, 0] < coarse_w1)
            & (tgt_pts[:, 1] >= 0)
            & (tgt_pts[:, 1] < coarse_h1)
        )
        src_pts = src_pts[valid]
        tgt_pts = tgt_pts[valid]
        if src_pts.numel() == 0:
            correspondences.append(torch.empty((0, 4), device=device, dtype=torch.float32))
            continue

        lut12 = torch.ones((coarse_h0, coarse_w0, 4), device=device, dtype=torch.float32) * -1
        lut21 = torch.ones((coarse_h1, coarse_w1, 4), device=device, dtype=torch.float32) * -1
        packed = torch.cat([src_pts, tgt_pts], dim=1)
        lut12[src_pts[:, 1].long(), src_pts[:, 0].long()] = packed
        points = lut12[torch.all(lut12 >= 0, dim=-1)]
        if points.numel() == 0:
            correspondences.append(torch.empty((0, 4), device=device, dtype=torch.float32))
            continue
        lut21[points[:, 3].long(), points[:, 2].long()] = points
        points = lut21[torch.all(lut21 >= 0, dim=-1)]
        correspondences.append(points)
    return correspondences


def build_boosted_map(model, descs, kpts, normals):
    boosted = []
    _, channels, height, width = descs.shape
    for batch_index in range(descs.shape[0]):
        boosted_tokens = model.forward2(
            descs[batch_index : batch_index + 1],
            kpts[batch_index : batch_index + 1],
            normals[batch_index : batch_index + 1],
        )
        boosted_map = boosted_tokens.reshape(height, width, channels).permute(2, 0, 1)
        boosted.append(boosted_map)
    return F.normalize(torch.stack(boosted, dim=0), p=2, dim=1, eps=1e-6)


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def make_correspondence_batch(batch):
    keys = ["image0", "image1", "depth0", "depth1", "T_0to1", "T_1to0", "K0", "K1", "scale0", "scale1"]
    return {key: batch[key] for key in keys}


def load_initial_weights(model, weight_path: Path) -> None:
    if not weight_path:
        return
    if not weight_path.exists():
        print(f"Init weight not found, training from scratch: {weight_path}")
        return
    state_dict = torch.load(weight_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Initialized GAEFeat from {weight_path}")
    print(f"Missing keys: {len(missing)} Unexpected keys: {len(unexpected)}")


def train(args):
    if setproctitle is not None:
        setproctitle.setproctitle(args.name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset_root} / {args.pairs}")
    print(f"Training resolution: {args.training_res[0]}x{args.training_res[1]}")
    print(f"Freeze GAEFeat backbone: {args.freeze_backbone}")
    print(f"Freeze FeatureBooster: {args.freeze_feature_booster}")

    dataset = RobotRGBDPairDataset(args.dataset_root, args.pairs, args.training_res, args.depth_pad_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    data_iter = iter(dataloader)

    model = GAEFeatModel(featureboost_config, use_kenc=False, use_normal=True, use_cross=True).to(device)
    load_initial_weights(model, args.init_weight)
    if args.freeze_backbone:
        freeze_gaefeat_backbone(model)
    if args.freeze_feature_booster:
        freeze_feature_booster(model)
    model.train()

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters: {trainable}/{total}")

    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma_steplr)
    args.ckpt_save_path.mkdir(parents=True, exist_ok=True)
    writer = None
    if SummaryWriter is not None:
        logdir = args.ckpt_save_path / "logdir" / f"{args.name}_{time.strftime('%Y_%m_%d-%H_%M_%S')}"
        writer = SummaryWriter(str(logdir))

    step = 0
    skipped = 0
    progress = tqdm.tqdm(total=args.n_steps)
    while step < args.n_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)
        batch = move_batch_to_device(batch, device)

        with torch.no_grad():
            positives = spvs_coarse_robot(make_correspondence_batch(batch), coarse_scale=8)
        if any(len(points) < args.min_corrs for points in positives):
            skipped += 1
            continue

        desc0, kpts0, normals0, geom_aux0 = model.forward1(batch["image0"], return_geometry=True)
        desc1, kpts1, normals1, geom_aux1 = model.forward1(batch["image1"], return_geometry=True)
        boosted0 = build_boosted_map(model, desc0, kpts0, normals0)
        boosted1 = build_boosted_map(model, desc1, kpts1, normals1)

        loss_desc, acc_desc, corr_counts = descriptor_loss_from_correspondences(
            desc0, desc1, positives, args.min_corrs, args.max_corrs, args.desc_temperature
        )
        loss_boost, acc_boost, _ = descriptor_loss_from_correspondences(
            boosted0, boosted1, positives, args.min_corrs, args.max_corrs, args.desc_temperature
        )
        positives0 = [points[:, :2] for points in positives]
        positives1 = [points[:, 2:] for points in positives]
        loss_kpt0, acc_kpt0 = keypoint_loss_one_side(kpts0, positives0, args.min_corrs, args.keypoint_neg_ratio)
        loss_kpt1, acc_kpt1 = keypoint_loss_one_side(kpts1, positives1, args.min_corrs, args.keypoint_neg_ratio)
        loss_kpt = loss_kpt0 + loss_kpt1
        acc_kpt = (acc_kpt0 + acc_kpt1) * 0.5
        loss_norm = normal_loss(normals0, batch["normal0"], batch["normal_mask0"]) + normal_loss(
            normals1, batch["normal1"], batch["normal_mask1"]
        )
        loss_geom_cons = geometry_consistency_loss(geom_aux0, geom_aux1)

        loss = (
            args.lambda_desc * loss_desc
            + args.lambda_boost_desc * loss_boost
            + args.lambda_keypoint * loss_kpt
            + args.lambda_normal * loss_norm
            + args.lambda_geometry_consistency * loss_geom_cons
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        step += 1
        progress.update(1)
        progress.set_description(
            "loss %.3f desc %.3f/%.2f boost %.3f/%.2f kpt %.3f/%.2f norm %.3f gcons %.4f corr %s skip %d"
            % (
                loss.item(),
                loss_desc.item(),
                acc_desc,
                loss_boost.item(),
                acc_boost,
                loss_kpt.item(),
                acc_kpt,
                loss_norm.item(),
                loss_geom_cons.item(),
                ",".join(str(count) for count in corr_counts),
                skipped,
            )
        )

        if writer is not None:
            writer.add_scalar("Loss/total", loss.item(), step)
            writer.add_scalar("Loss/desc", loss_desc.item(), step)
            writer.add_scalar("Loss/boost_desc", loss_boost.item(), step)
            writer.add_scalar("Loss/keypoint", loss_kpt.item(), step)
            writer.add_scalar("Loss/normal", loss_norm.item(), step)
            writer.add_scalar("Loss/geometry_consistency", loss_geom_cons.item(), step)
            writer.add_scalar("Accuracy/desc", acc_desc, step)
            writer.add_scalar("Accuracy/boost_desc", acc_boost, step)
            writer.add_scalar("Accuracy/keypoint", acc_kpt, step)
            writer.add_scalar("Data/skipped_batches", skipped, step)
            writer.add_scalar("Data/min_corrs", min(corr_counts), step)

        if step % args.save_ckpt_every == 0 or step == args.n_steps:
            ckpt_path = args.ckpt_save_path / f"{args.name}_{step}.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"\nsaved checkpoint: {ckpt_path}")

    progress.close()
    if writer is not None:
        writer.close()
    print(f"Training finished. steps={step} skipped={skipped}")


if __name__ == "__main__":
    train(ARGS)
