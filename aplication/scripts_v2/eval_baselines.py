# scripts_v2/eval_baselines.py

import torch
from pathlib import Path
import sys
from torch.utils.data import ConcatDataset, random_split

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset

def mse(a, b):
    return ((a - b) ** 2).mean().item()

def main():
    device = torch.device("cpu")  # evaluation only

    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading datasets for baseline evaluation...")

    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True, stats=training_set.stats)

    combined_dataset = ConcatDataset([training_set, skullbreak_set])

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(combined_dataset))
    test_size = len(combined_dataset) - train_size
    _, test_dataset = random_split(combined_dataset, [train_size, test_size], generator=generator)

    print(f"📊 Test dataset size: {len(test_dataset)} samples")

    mse_zero = 0.0
    mse_identity = 0.0
    count_zero = 0
    count_identity = 0

    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        complete = sample["complete"]
        defective = sample["defective"]

        complete_pos = complete.pos.to(device)
        defective_pos = defective.pos.to(device)

        # Baseline 1: always predict zero (mean in normalized space)
        zero_pred = torch.zeros_like(complete_pos)
        mse_zero += mse(zero_pred, complete_pos)
        count_zero += 1

        # Baseline 2: "just copy defective"
        if defective_pos.shape == complete_pos.shape:
            mse_identity += mse(defective_pos, complete_pos)
            count_identity += 1
        else:
            print(f"⚠️ Shape mismatch in sample {i}: defective {defective_pos.shape}, complete {complete_pos.shape}")

    print("\n=== Baseline Results (on normalized coordinates) ===")
    if count_zero > 0:
        print(f"Zero-mean predictor MSE:     {mse_zero / count_zero:.6f} (samples: {count_zero})")
    if count_identity > 0:
        print(f"Identity (defective->output) MSE: {mse_identity / count_identity:.6f} (samples: {count_identity})")

if __name__ == "__main__":
    main()
