"""
Training for doScenes Lang+History track.

Phase 1 — pretrain on all sliding windows (no language):
    python train.py --phase pretrain --epochs 50 --batch_size 512 --arch mlp

Phase 2 — finetune with aligned annotated dataset + language:
    python train.py --phase finetune --epochs 80 --batch_size 128 \
                    --ckpt checkpoints/pretrain_best.pt --arch mlp
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

sys.path.insert(0, "/workspace/Doscenes")
sys.path.insert(0, "/mnt/hps/workspace/j0986861/Doscenes")

from dataset import SlidingWindowDataset, ExpandedAnnotatedDataset, AnnotatedDataset

NUSCENES_ROOT   = "/mnt/hps/dataset/nuscenes"
ANNOTATIONS_DIR = "/workspace/Doscenes/Annotations"
CKPT_DIR        = "/mnt/hps/workspace/j0986861/Doscenes/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)


def get_model(arch, hidden_dim, use_language):
    if arch == "mlp":
        from model_mlp import TrajectoryMLP
        return TrajectoryMLP(hidden_dim=hidden_dim, use_language=use_language)
    elif arch == "transformer":
        from model import TrajectoryTransformer
        return TrajectoryTransformer(hidden_dim=hidden_dim, use_language=use_language)
    else:
        raise ValueError(f"Unknown arch: {arch}")


def ade_loss(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean()


def train_one_epoch(model, loader, optimiser, device, use_language):
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in loader:
        hist = batch["history_ego"].to(device)
        fut  = batch["future_ego"].to(device)
        B    = hist.shape[0]
        if use_language:
            text_emb = model.encode_text(batch["instruction"], device)
        else:
            text_emb = torch.zeros(B, model.text_emb_dim, device=device)
        optimiser.zero_grad()
        pred = model(hist, text_emb)
        loss = ade_loss(pred, fut)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item() * B
        total_n    += B
    return total_loss / total_n


@torch.no_grad()
def evaluate(model, loader, device, use_language):
    model.eval()
    ades, fdes = [], []
    for batch in loader:
        hist = batch["history_ego"].to(device)
        fut  = batch["future_ego"].to(device)
        B    = hist.shape[0]
        if use_language:
            text_emb = model.encode_text(batch["instruction"], device)
        else:
            text_emb = torch.zeros(B, model.text_emb_dim, device=device)
        pred = model(hist, text_emb)
        l2   = torch.norm(pred - fut, dim=-1)
        ades.append(l2.mean(dim=1).cpu().numpy())
        fdes.append(l2[:, -1].cpu().numpy())
    return float(np.concatenate(ades).mean()), float(np.concatenate(fdes).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase",      default="pretrain", choices=["pretrain", "finetune"])
    parser.add_argument("--arch",       default="mlp", choices=["mlp", "transformer"])
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--ckpt",       default=None)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--no_mirror",  action="store_true")
    parser.add_argument("--tag",        default="", help="suffix for checkpoint name")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Phase: {args.phase}  |  Arch: {args.arch}")

    print("Loading nuScenes v1.0-trainval ...")
    nusc   = NuScenes(version="v1.0-trainval", dataroot=NUSCENES_ROOT, verbose=False)
    splits = create_splits_scenes()
    train_scenes = set(splits["train"])
    val_scenes   = set(splits["val"])

    if args.phase == "pretrain":
        print("Building sliding-window dataset ...")
        full_ds    = SlidingWindowDataset(nusc, allowed_scene_names=train_scenes)
        val_size   = int(0.1 * len(full_ds))
        train_size = len(full_ds) - val_size
        train_ds, val_ds = random_split(full_ds, [train_size, val_size],
                                        generator=torch.Generator().manual_seed(42))
        use_language = False
        print(f"  Pretrain  train={train_size}  val={val_size}")
    else:
        mirror = not args.no_mirror
        print(f"Building annotated datasets (mirror={mirror}) ...")
        train_ds = ExpandedAnnotatedDataset(nusc, ANNOTATIONS_DIR,
                                            allowed_scene_names=train_scenes,
                                            mirror_aug=mirror)
        val_ds   = AnnotatedDataset(nusc, ANNOTATIONS_DIR,
                                    allowed_scene_names=val_scenes)
        use_language = True
        print(f"  Finetune  train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=8, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    model = get_model(args.arch, args.hidden_dim, use_language).to(device)

    if args.ckpt and os.path.exists(args.ckpt):
        state       = torch.load(args.ckpt, map_location=device)
        model_state = model.state_dict()
        filtered    = {k: v for k, v in state.items()
                       if k in model_state and v.shape == model_state[k].shape}
        model_state.update(filtered)
        model.load_state_dict(model_state)
        print(f"Loaded {len(filtered)}/{len(model_state)} keys from {args.ckpt}")

    if args.phase == "finetune":
        model.use_language = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,}")

    # differential LR for finetune
    if args.phase == "finetune" and args.ckpt:
        lang_params = list(model.text_proj.parameters())
        lang_ids    = {id(p) for p in lang_params}
        back_params = [p for p in trainable if id(p) not in lang_ids]
        optimiser   = torch.optim.AdamW([
            {"params": back_params, "lr": args.lr * 0.1},
            {"params": lang_params, "lr": args.lr},
        ], weight_decay=1e-4)
    else:
        optimiser = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-6)

    tag       = f"_{args.tag}" if args.tag else ""
    best_ckpt = os.path.join(CKPT_DIR, f"{args.phase}_{args.arch}{tag}_best.pt")
    best_ade  = float("inf")

    print(f"\n{'Epoch':>6}  {'TrainLoss':>10}  {'ValADE':>8}  {'ValFDE':>8}")
    print("-" * 45)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimiser, device, use_language)
        val_ade, val_fde = evaluate(model, val_loader, device, use_language)
        scheduler.step()
        print(f"{epoch:>6}  {train_loss:>10.4f}  {val_ade:>8.4f}  {val_fde:>8.4f}")
        if val_ade < best_ade:
            best_ade = val_ade
            torch.save(model.state_dict(), best_ckpt)
            print(f"         ✓ best → {best_ckpt}  (ADE={best_ade:.4f})")

    print(f"\nDone. Best val ADE: {best_ade:.4f} m")


if __name__ == "__main__":
    main()
