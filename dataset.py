"""
Datasets for doScenes Lang+History track.

SlidingWindowDataset  — all valid windows from nuScenes trainval (no language)
ExpandedAnnotatedDataset — each (scene, instruction) × all valid anchors + mirror aug
AnnotatedDataset      — original 1 anchor per pair, for fair val/test evaluation
"""

import math
import re
import sys
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, "/workspace/Doscenes")
from dataloader import DoScenesNuScenesDataset

HISTORY_LEN = 4
FUTURE_LEN  = 12
WINDOW      = HISTORY_LEN + 1 + FUTURE_LEN   # 17 frames


# ── coordinate helpers ────────────────────────────────────────────────────────

def world_to_ego(world_xy: np.ndarray, anchor_xy: np.ndarray, anchor_yaw: float) -> np.ndarray:
    translated = world_xy - anchor_xy
    c, s = math.cos(-anchor_yaw), math.sin(-anchor_yaw)
    R = np.array([[c, -s], [s, c]])
    return (R @ translated.T).T


def _get_pose(nusc, sample_token: str):
    """Return (xy [2], yaw float) for a sample token."""
    sample   = nusc.get("sample", sample_token)
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    pose     = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    xy  = np.array(pose["translation"][:2], dtype=np.float64)
    q   = pose["rotation"]   # [w, x, y, z]
    yaw = math.atan2(2*(q[0]*q[3] + q[1]*q[2]), 1 - 2*(q[2]**2 + q[3]**2))
    return xy, yaw


def _scene_sample_tokens(nusc, scene_token: str):
    scene  = nusc.get("scene", scene_token)
    tokens = []
    tok    = scene["first_sample_token"]
    while tok:
        sample = nusc.get("sample", tok)
        tokens.append(tok)
        tok = sample["next"]
    return tokens


# ── mirror augmentation ───────────────────────────────────────────────────────

_MIRROR_PAIRS = [
    (r'\bleft\b',  '__RIGHT__'),
    (r'\bright\b', '__LEFT__'),
]

def mirror_instruction(text: str) -> str:
    """Swap left↔right in instruction text."""
    t = text
    t = re.sub(r'\bleft\b',  '__RIGHT__', t, flags=re.IGNORECASE)
    t = re.sub(r'\bright\b', '__LEFT__',  t, flags=re.IGNORECASE)
    t = re.sub(r'__RIGHT__', 'right', t)
    t = re.sub(r'__LEFT__',  'left',  t)
    return t

def mirror_trajectory(traj: np.ndarray) -> np.ndarray:
    """Negate Y axis (left↔right flip in ego-centric frame)."""
    out = traj.copy()
    out[:, 1] = -out[:, 1]
    return out


# ── Sliding-window pretrain dataset ──────────────────────────────────────────

class SlidingWindowDataset(Dataset):
    """
    All valid [4 history + anchor + 12 future] windows from nuScenes.
    No language. Used for backbone pretraining.
    """

    def __init__(self, nusc, allowed_scene_names=None):
        self.nusc    = nusc
        self.windows = []
        self._build_index(allowed_scene_names)

    def _build_index(self, allowed_scene_names):
        for scene in self.nusc.scene:
            if allowed_scene_names and scene["name"] not in allowed_scene_names:
                continue
            tokens = _scene_sample_tokens(self.nusc, scene["token"])
            n = len(tokens)
            if n < WINDOW:
                continue
            for anchor_idx in range(HISTORY_LEN, n - FUTURE_LEN):
                self.windows.append((tokens, anchor_idx))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        tokens, anchor_idx = self.windows[idx]
        anchor_xy, anchor_yaw = _get_pose(self.nusc, tokens[anchor_idx])

        hist_xy = np.stack([_get_pose(self.nusc, tokens[anchor_idx - HISTORY_LEN + i])[0]
                            for i in range(HISTORY_LEN)])
        fut_xy  = np.stack([_get_pose(self.nusc, tokens[anchor_idx + 1 + i])[0]
                            for i in range(FUTURE_LEN)])

        hist_ego = world_to_ego(hist_xy, anchor_xy, anchor_yaw).astype(np.float32)
        fut_ego  = world_to_ego(fut_xy,  anchor_xy, anchor_yaw).astype(np.float32)

        return {
            "history_ego": torch.from_numpy(hist_ego),
            "future_ego":  torch.from_numpy(fut_ego),
            "instruction": "",
        }


# ── Expanded annotated dataset (train) ────────────────────────────────────────

class ExpandedAnnotatedDataset(Dataset):
    """
    For each (scene, instruction) annotation, expose ALL valid anchor positions
    within that scene — not just the first one.

    Each scene has ~25 valid anchors → ~25x more training pairs vs. original.
    With mirror augmentation enabled → ~50x more pairs.

    Returns same keys as AnnotatedDataset.
    """

    def __init__(self, nusc, annotations_dir, allowed_scene_names=None, mirror_aug=True):
        self.nusc       = nusc
        self.mirror_aug = mirror_aug
        self.items      = []   # list of (tokens, anchor_idx, instruction, scene_token, do_mirror)
        self._build(annotations_dir, allowed_scene_names)

    def _build(self, annotations_dir, allowed_scene_names):
        inner = DoScenesNuScenesDataset(
            nusc=self.nusc,
            annotations=annotations_dir,
            camera_channels=(),
            include_blank_instructions=False,
            allowed_scene_names=allowed_scene_names,
        )

        # group records by scene_token to avoid re-loading tokens per record
        from collections import defaultdict
        scene_tokens_cache = {}

        for record in inner.records:
            st = record.scene_token
            if st not in scene_tokens_cache:
                scene_tokens_cache[st] = _scene_sample_tokens(self.nusc, st)

            tokens     = scene_tokens_cache[st]
            n          = len(tokens)
            if n < WINDOW:
                continue

            # find the original anchor index used by the dataloader (frame HISTORY_LEN)
            # only expand ±2 frames around it to keep instruction-trajectory aligned
            orig_anchor = HISTORY_LEN
            for delta in range(-2, 3):   # -2, -1, 0, +1, +2
                anchor_idx = orig_anchor + delta
                if anchor_idx < HISTORY_LEN or anchor_idx > n - FUTURE_LEN - 1:
                    continue
                self.items.append((tokens, anchor_idx, record.instruction, st, False))
                if self.mirror_aug:
                    self.items.append((tokens, anchor_idx, record.instruction, st, True))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tokens, anchor_idx, instruction, scene_token, do_mirror = self.items[idx]

        anchor_xy, anchor_yaw = _get_pose(self.nusc, tokens[anchor_idx])
        hist_xy = np.stack([_get_pose(self.nusc, tokens[anchor_idx - HISTORY_LEN + i])[0]
                            for i in range(HISTORY_LEN)])
        fut_xy  = np.stack([_get_pose(self.nusc, tokens[anchor_idx + 1 + i])[0]
                            for i in range(FUTURE_LEN)])

        hist_ego = world_to_ego(hist_xy, anchor_xy, anchor_yaw).astype(np.float32)
        fut_ego  = world_to_ego(fut_xy,  anchor_xy, anchor_yaw).astype(np.float32)

        if do_mirror:
            hist_ego    = mirror_trajectory(hist_ego)
            fut_ego     = mirror_trajectory(fut_ego)
            instruction = mirror_instruction(instruction)

        return {
            "history_ego":  torch.from_numpy(hist_ego),
            "future_ego":   torch.from_numpy(fut_ego),
            "instruction":  instruction,
            "sample_token": tokens[anchor_idx],
        }


# ── Original annotated dataset (val / test) ───────────────────────────────────

class AnnotatedDataset(Dataset):
    """
    One anchor per (scene, instruction) — faithful to the challenge's
    evaluation setup. Use for val and test only.
    """

    def __init__(self, nusc, annotations_dir, allowed_scene_names=None):
        self.inner = DoScenesNuScenesDataset(
            nusc=nusc,
            annotations=annotations_dir,
            camera_channels=(),
            include_blank_instructions=False,
            allowed_scene_names=allowed_scene_names,
        )

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        s = self.inner[idx]
        anchor_xy  = s["anchor_xy"].numpy()
        anchor_yaw = float(s["anchor_yaw"].item())
        hist_ego   = world_to_ego(s["history_xy"].numpy(), anchor_xy, anchor_yaw).astype(np.float32)
        fut_ego    = world_to_ego(s["future_xy"].numpy(),  anchor_xy, anchor_yaw).astype(np.float32)

        return {
            "history_ego":  torch.from_numpy(hist_ego),
            "future_ego":   torch.from_numpy(fut_ego),
            "instruction":  s["instruction"],
            "sample_token": s["anchor_sample_token"],
        }
