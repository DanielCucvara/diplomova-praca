# scripts_v2/export_implant_predictions.py

import torch
from pathlib import Path
import sys
from torch.utils.data import ConcatDataset, random_split

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset
from models.simple_gnn import ImplantResGNN

import vedo

def _subsample_points(points, n_samples):
    N, _ = points.shape
    if N <= n_samples:
        return points
    idx = torch.randperm(N, device=points.device)[:n_samples]
    return points[idx, :]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_path = project_root / "processed" / "downsampled"
    out_dir = project_root / "outputs" / "viz_implants"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Datasets
    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True, stats=training_set.stats)
    combined = ConcatDataset([training_set, skullbreak_set])

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(combined))
    val_size = len(combined) - train_size
    _, val_dataset = random_split(combined, [train_size, val_size], generator=generator)

    # Load best checkpoint
    ckpt_path = project_root / "outputs" / "checkpoints" / "best_implant_resgnn.pt"
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    out_points = ckpt.get("out_points", 15000)
    model = ImplantResGNN(out_points=out_points).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Export a few samples
    num_samples_to_export = 5

    for i in range(num_samples_to_export):
        sample = val_dataset[i]
        defective = sample["defective"].to(device)
        implant   = sample["implant"].to(device)

        defective.batch = torch.zeros(defective.pos.size(0), dtype=torch.long, device=device)

        target_points = implant.pos.size(0)
        with torch.no_grad():
            pred = model(defective, target_points=target_points)  # [1, P or M, 3]
        pred_points = pred.squeeze(0).cpu()   # [N, 3]
        gt_points   = implant.pos.cpu()       # [M, 3]

        # Optionally subsample for lighter PLYs
        pred_points_vis = _subsample_points(pred_points, 8000)
        gt_points_vis   = _subsample_points(gt_points, 8000)

        # Convert back from normalized space to original coordinates if you want:
        # Here we assume you saved stats in TrainingSet as training_set.stats
        mean = training_set.stats["mean"]
        std  = training_set.stats["std"]

        pred_world = pred_points_vis * std + mean
        gt_world   = gt_points_vis * std + mean

        # Save with vedo
        pred_cloud = vedo.Points(pred_world.numpy())
        gt_cloud   = vedo.Points(gt_world.numpy())

        pred_path = out_dir / f"sample_{i:03d}_pred_implant.ply"
        gt_path   = out_dir / f"sample_{i:03d}_gt_implant.ply"

        vedo.write(pred_cloud, str(pred_path))
        vedo.write(gt_cloud, str(gt_path))

        print(f"Saved sample {i}:")
        print(f"  Predicted implant -> {pred_path}")
        print(f"  GT implant        -> {gt_path}")

if __name__ == "__main__":
    main()
