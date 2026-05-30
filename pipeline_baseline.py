"""
Baseline pipeline for doScenes Lang+History track.

Steps:
  1. Load nuScenes + doScenes annotations
  2. Convert world-frame XY to ego-centric (anchor at origin, x=forward)
  3. Run a constant-velocity baseline prediction
  4. Save submission.csv

Usage:
  python pipeline_baseline.py --split test --out submission_baseline.csv
"""

import argparse
import csv
import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, "/workspace/Doscenes")
from dataloader import DoScenesNuScenesDataset, doscenes_collate

NUSCENES_ROOT       = "/mnt/hps/dataset/nuscenes"
DOSCENES_ANNOTATIONS = "/workspace/Doscenes/Annotations"

HISTORY_LEN = 4
FUTURE_LEN  = 12
DT          = 0.5   # seconds per step (2 Hz)


# ── Coordinate transform ──────────────────────────────────────────────────────

def world_to_ego(world_xy: np.ndarray, anchor_xy: np.ndarray, anchor_yaw: float) -> np.ndarray:
    """
    Convert [T, 2] world-frame positions to ego-centric frame.

    Anchor becomes origin; x-axis points forward (anchor heading).

    Args:
        world_xy   : [T, 2] positions in world frame (metres)
        anchor_xy  : [2]    world position of the anchor frame
        anchor_yaw : float  yaw of the anchor frame in world coords (rad)

    Returns:
        [T, 2] positions in ego-centric frame
    """
    translated = world_xy - anchor_xy                          # [T, 2]
    cos_y = math.cos(-anchor_yaw)
    sin_y = math.sin(-anchor_yaw)
    R = np.array([[cos_y, -sin_y],
                  [sin_y,  cos_y]])                            # rotate by -yaw
    return (R @ translated.T).T                                # [T, 2]


def ego_to_world(ego_xy: np.ndarray, anchor_xy: np.ndarray, anchor_yaw: float) -> np.ndarray:
    """
    Convert [T, 2] ego-centric positions back to world frame.
    """
    cos_y = math.cos(anchor_yaw)
    sin_y = math.sin(anchor_yaw)
    R = np.array([[cos_y, -sin_y],
                  [sin_y,  cos_y]])
    return (R @ ego_xy.T).T + anchor_xy


# ── Baselines ─────────────────────────────────────────────────────────────────

def predict_constant_velocity(history_ego: np.ndarray) -> np.ndarray:
    """
    Constant-velocity baseline: extrapolate using last observed velocity.

    Args:
        history_ego : [HISTORY_LEN, 2] ego-centric history (metres)

    Returns:
        [FUTURE_LEN, 2] predicted waypoints in ego-centric frame
    """
    # velocity from last two history frames
    vel = history_ego[-1] - history_ego[-2]          # [2]  metres per step
    last = history_ego[-1]                           # [2]
    preds = []
    for t in range(1, FUTURE_LEN + 1):
        preds.append(last + vel * t)
    return np.stack(preds, axis=0)                   # [12, 2]


def predict_stationary(history_ego: np.ndarray) -> np.ndarray:
    """Stay at the last history position — lower bound baseline."""
    last = history_ego[-1]
    return np.tile(last, (FUTURE_LEN, 1))


# ── Per-sample processing ─────────────────────────────────────────────────────

def process_sample(sample: dict, predictor=predict_constant_velocity):
    """
    Transform one dataloader sample to an ego-centric prediction.

    Returns:
        sample_token : str
        instruction  : str
        pred_ego     : [12, 2] predicted waypoints in ego-centric frame
        gt_ego       : [12, 2] ground-truth future in ego-centric frame (for eval)
    """
    anchor_xy  = sample["anchor_xy"].numpy()           # [2] world
    anchor_yaw = float(sample["anchor_yaw"].item())    # scalar rad
    history_xy = sample["history_xy"].numpy()          # [4, 2] world
    future_xy  = sample["future_xy"].numpy()           # [12, 2] world

    # ── convert to ego-centric ──
    history_ego = world_to_ego(history_xy,  anchor_xy, anchor_yaw)   # [4, 2]
    gt_ego      = world_to_ego(future_xy,   anchor_xy, anchor_yaw)   # [12, 2]

    # ── predict ──
    pred_ego = predictor(history_ego)                                  # [12, 2]

    return (
        sample["anchor_sample_token"],
        sample["instruction"],
        pred_ego,
        gt_ego,
    )


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_ade_fde(pred: np.ndarray, gt: np.ndarray):
    """ADE and FDE in metres."""
    l2 = np.linalg.norm(pred - gt, axis=1)   # [T]
    return float(l2.mean()), float(l2[-1])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",    default="test",
                        choices=["trainval", "test", "mini"])
    parser.add_argument("--out",      default="submission_baseline.csv")
    parser.add_argument("--baseline", default="const_vel",
                        choices=["const_vel", "stationary"])
    args = parser.parse_args()

    version = f"v1.0-{args.split}"
    print(f"Loading nuScenes {version} ...")
    nusc = NuScenes(version=version, dataroot=NUSCENES_ROOT, verbose=False)

    dataset = DoScenesNuScenesDataset(
        nusc=nusc,
        annotations=DOSCENES_ANNOTATIONS,
        camera_channels=("CAM_FRONT",),
        include_blank_instructions=False,
    )
    print(f"Dataset: {len(dataset)} instruction-scene pairs")

    predictor = (predict_constant_velocity
                 if args.baseline == "const_vel"
                 else predict_stationary)

    rows = []
    ades, fdes = [], []

    for idx in range(len(dataset)):
        sample = dataset[idx]
        token, instruction, pred_ego, gt_ego = process_sample(sample, predictor)

        ade, fde = compute_ade_fde(pred_ego, gt_ego)
        ades.append(ade)
        fdes.append(fde)

        # flatten pred to x1,y1,...,x12,y12
        flat = pred_ego.flatten().tolist()
        rows.append([token, instruction] + flat)

        if (idx + 1) % 50 == 0:
            print(f"  [{idx+1}/{len(dataset)}]  running ADE={np.mean(ades):.4f}")

    mean_ade = float(np.mean(ades))
    mean_fde = float(np.mean(fdes))
    print(f"\n{'='*50}")
    print(f"  Baseline : {args.baseline}")
    print(f"  Split    : {args.split}  ({len(dataset)} samples)")
    print(f"  ADE      : {mean_ade:.4f} m")
    print(f"  FDE      : {mean_fde:.4f} m")
    print(f"{'='*50}\n")

    # ── write submission CSV ──
    header = ["sample_token", "instruction"]
    for t in range(1, FUTURE_LEN + 1):
        header += [f"x{t}", f"y{t}"]

    out_path = os.path.join("/mnt/hps/workspace/j0986861/Doscenes", args.out)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Saved → {out_path}")
    print(f"First 3 rows preview:")
    for r in rows[:3]:
        print(f"  token={r[0][:16]}...  instr='{r[1][:40]}'")
        print(f"  x1={r[2]:.3f}, y1={r[3]:.3f} ... x12={r[-2]:.3f}, y12={r[-1]:.3f}")
        print()


if __name__ == "__main__":
    main()
