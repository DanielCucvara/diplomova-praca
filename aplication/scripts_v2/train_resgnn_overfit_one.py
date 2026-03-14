import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset
from models.simple_gnn import SimpleResGNN

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_path = project_root / "processed" / "downsampled"

    # Use same normalization settings as main training
    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True, stats=training_set.stats)

    # Just take ONE sample from combined dataset
    combined = torch.utils.data.ConcatDataset([training_set, skullbreak_set])
    sample = combined[0]  # you can change index if you want

    complete = sample["complete"].to(device)
    defective = sample["defective"].to(device)

    print(f"Sample 0 - complete verts: {complete.pos.shape[0]}, defective verts: {defective.pos.shape[0]}")

    target_vertices = complete.pos.size(0)

    model = SimpleResGNN(max_vertices=51000).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    num_steps = 2000

    for step in range(1, num_steps + 1):
        model.train()
        optimizer.zero_grad()

        defective.batch = torch.zeros(defective.pos.size(0), dtype=torch.long, device=device)

        if target_vertices > model.max_vertices:
            print(f"❌ Target vertices {target_vertices} > max_vertices {model.max_vertices}")
            return

        pred = model(defective, target_vertices=target_vertices)  # [1, N, 3]
        pred = pred.squeeze(0)  # [N, 3]

        if pred.shape != complete.pos.shape:
            print(f"❌ Shape mismatch: pred {pred.shape}, target {complete.pos.shape}")
            return

        loss = criterion(pred, complete.pos)
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == 1:
            print(f"Step {step:04d} | Train MSE: {loss.item():.6f}")

    print("✅ Finished overfitting single sample")

if __name__ == "__main__":
    main()
