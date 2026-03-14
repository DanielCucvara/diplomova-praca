# scripts_v2/eval_implant_baselines.py

import torch
from pathlib import Path
import sys
from torch.utils.data import ConcatDataset, random_split

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset

def _subsample_points(points, n_samples):
    B, N, _ = points.shape
    if N <= n_samples:
        return points
    idx = torch.randperm(N, device=points.device)[:n_samples]
    return points[:, idx, :]

def chamfer_distance(pred, target, n_samples=4000):
    pred_s = _subsample_points(pred, n_samples)
    target_s = _subsample_points(target, n_samples)
    dist = torch.cdist(pred_s, target_s)
    min_pred_to_target = dist.min(dim=2)[0]
    min_target_to_pred = dist.min(dim=1)[0]
    loss_batch = min_pred_to_target.mean(dim=1) + min_target_to_pred.mean(dim=1)
    return loss_batch.mean().item()

def main():
    device = torch.device("cpu")

    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading datasets for baseline eval...")

    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True, stats=training_set.stats)

    combined_dataset = ConcatDataset([training_set, skullbreak_set])

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(combined_dataset))
    val_size = len(combined_dataset) - train_size
    _, val_dataset = random_split(combined_dataset, [train_size, val_size], generator=generator)

    print(f"📊 Val size: {len(val_dataset)}")

    # Take one random implant as "mean shape" baseline
    ref_sample = val_dataset[0]
    ref_implant = ref_sample["implant"].pos.to(device)  # [M_ref, 3]

    chamfer_empty = 0.0
    chamfer_ref   = 0.0
    count = 0

    for i in range(len(val_dataset)):
        sample = val_dataset[i]
        gt_implant = sample["implant"].pos.to(device)  # [M, 3]

        # Baseline 1: "empty" implant → single point at origin
        empty_pred = torch.zeros(1, 1, 3, device=device)  # [B=1, N=1, 3]
        gt_pc = gt_implant.unsqueeze(0)                   # [1, M, 3]
        ch_empty = chamfer_distance(empty_pred, gt_pc, n_samples=4000)
        chamfer_empty += ch_empty

        # Baseline 2: always predict same reference implant
        ref_pred = ref_implant.unsqueeze(0)   # [1, M_ref, 3]
        ch_ref = chamfer_distance(ref_pred, gt_pc, n_samples=4000)
        chamfer_ref += ch_ref

        count += 1

    print("\n=== Implant baselines (normalized space) ===")
    print(f"Empty-pred Chamfer:      {chamfer_empty / count:.6f}")
    print(f"Fixed-ref implant Chamfer: {chamfer_ref / count:.6f}")
    print("Compare with model best Val Chamfer ≈ 0.672")

if __name__ == "__main__":
    main()