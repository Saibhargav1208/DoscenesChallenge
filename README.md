# doScenes Lang+History Challenge

Submission for the **doScenes Instructed Driving Challenge** — Language + History track.  
Workshop: **DriveX @ ECCV 2026**, Malmö, Sweden (September 8, 2026).

## Approach

Two-phase training on nuScenes trajectories:

1. **Pretrain** — MLP backbone trained on all valid sliding windows from nuScenes v1.0-trainval (~15k windows, no language)
2. **Finetune** — Language conditioning via concat fusion with frozen SentenceTransformer embeddings

### Architecture

```
history XY [4×2] → MLP encoder (512d) ──────────────┐
                                                      concat → MLP decoder → [12×2]
instruction → SentenceTransformer (frozen, 384d)     │
                      → text projection (128d) ───────┘
```

- Text encoder: `sentence-transformers/all-MiniLM-L6-v2` (frozen)
- Hidden dim: 512
- Future horizon: 12 steps × 0.5s = 6 seconds at 2 Hz
- Coordinate frame: ego-centric (x=forward, y=left, metres)

## Results

| Model | Test ADE (m) | Test FDE (m) |
|---|---|---|
| History-only baseline (paper) | 7.1086 | 13.8567 |
| Constant-velocity baseline | 5.20 | 9.84 |
| **Ours (MLP-512, history-only pretrain)** | **2.7571** | **6.6071** |

## Setup

### Requirements
```bash
pip install torch==2.3.0 nuscenes-devkit pandas pyquaternion \
            sentence-transformers numpy scipy tqdm
```

### Data
- Download [nuScenes](https://www.nuscenes.org/) v1.0-trainval and v1.0-test
- Clone [doScenes annotations](https://github.com/rossgreer/doScenes)
- Update `NUSCENES_ROOT` and `ANNOTATIONS_DIR` paths in `train.py`

### Training

**Phase 1 — Pretrain (history-only):**
```bash
python train.py --phase pretrain --arch mlp --epochs 60 \
                --batch_size 512 --lr 1e-3 --hidden_dim 512 --tag mlp512
```

**Phase 2 — Finetune (with language):**
```bash
python train.py --phase finetune --arch mlp --epochs 80 \
                --batch_size 128 --lr 5e-4 --hidden_dim 512 --tag mlp512 \
                --ckpt checkpoints/pretrain_mlp_mlp512_best.pt
```

### Generate Submission CSV
```bash
python pipeline_baseline.py --split test --out submission.csv
```

## Citation

If you use this work, please cite the doScenes dataset:
```
@inproceedings{roy2025doscenes,
  title={doScenes: An Autonomous Driving Dataset with Natural Language Instruction},
  author={Roy, P. et al.},
  booktitle={IEEE ITSC},
  year={2025}
}
```
