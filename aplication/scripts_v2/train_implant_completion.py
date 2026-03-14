# scripts_v2/train_implant_completion_gnn.py
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, random_split
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Project root
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.implant_completion_gnn import ImplantCompletionGNN
from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset


######################################
# Chamfer distance
######################################
def _subsample_points(points, n_samples):
    """
    points: [B, N, 3]
    returns: [B, n_samples, 3] (or original if N <= n_samples)
    """
    B, N, _ = points.shape
    if N <= n_samples:
        return points
    idx = torch.randperm(N, device=points.device)[:n_samples]
    return points[:, idx, :]


def chamfer_distance(pred, target, n_samples=4000):
    """
    pred:   [B, N, 3]
    target: [B, M, 3]
    returns: scalar Chamfer distance
    """
    pred_s = _subsample_points(pred, n_samples)
    target_s = _subsample_points(target, n_samples)

    dist = torch.cdist(pred_s, target_s)  # [B, N_s, M_s]

    min_pred_to_target = dist.min(dim=2)[0]  # [B, N_s]
    min_target_to_pred = dist.min(dim=1)[0]  # [B, M_s]

    loss_batch = min_pred_to_target.mean(dim=1) + min_target_to_pred.mean(dim=1)
    return loss_batch.mean()


######################################
# Training
######################################
def train_implant_completion_gnn():
    print("=== TRAINING ImplantCompletionGNN: defective -> implant (Chamfer loss, skull fixed) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA not available, using CPU")

    ########################
    # Datasets & loaders
    ########################
    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading datasets...")
    print(f"🔍 Loading data from: {data_path}")

    # TrainingSet computes global normalization stats
    print("📈 Calculating normalization statistics (TrainingSet)...")
    training_set = TrainingSet(
        data_path,
        normalize=True,
        center_on_defective=True,
    )

    print("📊 TrainingSet Normalization - Mean:", training_set.stats["mean"])
    print("📊 TrainingSet Normalization - Std: ", training_set.stats["std"])

    # SkullBreak shares the same stats and also centers on defective skull
    skullbreak_set = SkullBreakDataset(
        data_path,
        normalize=True,
        stats=training_set.stats,
        center_on_defective=True,
    )

    print(f"✅ SkullBreak: {len(skullbreak_set)} total samples")
    print(f"✅ Defect types: {sorted(skullbreak_set.defect_types)}")

    combined_dataset = ConcatDataset([training_set, skullbreak_set])

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(combined_dataset))
    val_size = len(combined_dataset) - train_size
    train_dataset, val_dataset = random_split(
        combined_dataset,
        [train_size, val_size],
        generator=generator,
    )

    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} val")

    # batch_size=1 + gradient accumulation (like before)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    ########################
    # Model & optimizer
    ########################
    coarse_points = 4096  # coarse implant points
    model = ImplantCompletionGNN(
        coarse_points=coarse_points,
        k=16,
        hidden_dim=64,
        num_layers=3,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 ImplantCompletionGNN coarse points: {coarse_points}")
    print(f"📊 Total parameters: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    ckpt_dir = project_root / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ckpt_dir / "best_implant_completion_gnn.pt"

    best_val_loss = float("inf")

    num_epochs = 80
    accum_steps = 4

    print("🎯 Starting training (Chamfer loss on implant point clouds)...")

    for epoch in range(num_epochs):
        start_time = time.time()

        ########################
        # TRAIN
        ########################
        model.train()
        train_loss = 0.0
        train_batches = 0

        optimizer.zero_grad()
        last_step = 0

        for step, batch in enumerate(train_loader):
            defective = batch["defective"][0].to(device)
            implant = batch["implant"][0].to(device)

            # Set batch index for defective graph, if needed by some ops
            defective.batch = torch.zeros(
                defective.pos.size(0),
                dtype=torch.long,
                device=device,
            )

            gt_pos = implant.pos       # [M, 3]
            target_points = gt_pos.size(0)

            # Forward: get predicted implant points
            pred_implant = model(defective, target_points=target_points)  # [M, 3] approx.

            pred_pc = pred_implant.unsqueeze(0)  # [1, P, 3]
            gt_pc = gt_pos.unsqueeze(0)          # [1, M, 3]

            loss = chamfer_distance(pred_pc, gt_pc, n_samples=4000)
            loss = loss / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * accum_steps
            train_batches += 1
            last_step = step

        # Flush remaining grads if we didn't hit accum_steps exactly
        if train_batches > 0 and (last_step + 1) % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            optimizer.zero_grad()

        if train_batches == 0:
            print("❌ No train batches processed this epoch")
            continue

        avg_train_loss = train_loss / train_batches

        ########################
        # VALIDATION
        ########################
        model.eval()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                defective = batch["defective"][0].to(device)
                implant = batch["implant"][0].to(device)

                defective.batch = torch.zeros(
                    defective.pos.size(0),
                    dtype=torch.long,
                    device=device,
                )

                gt_pos = implant.pos
                target_points = gt_pos.size(0)

                pred_implant = model(defective, target_points=target_points)

                pred_pc = pred_implant.unsqueeze(0)
                gt_pc = gt_pos.unsqueeze(0)

                loss = chamfer_distance(pred_pc, gt_pc, n_samples=4000)

                val_loss += loss.item()
                val_batches += 1

        if val_batches == 0:
            print("❌ No validation batches processed")
            continue

        avg_val_loss = val_loss / val_batches
        scheduler.step(avg_val_loss)

        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"📍 Epoch {epoch+1:03d} | Time: {epoch_time:.1f}s")
        print(f"   Train Chamfer: {avg_train_loss:.6f}")
        print(f"   Val   Chamfer: {avg_val_loss:.6f} | LR: {current_lr:.2e}")

        # Checkpoint
        if avg_val_loss < best_val_loss:
            improvement = best_val_loss - avg_val_loss
            best_val_loss = avg_val_loss

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "coarse_points": coarse_points,
                "architecture": "ImplantCompletionGNN_skull_fixed",
                "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "timestamp": datetime.now().isoformat(),
            }

            torch.save(checkpoint, checkpoint_path)
            print(f"💾 Saved new best model! Improvement: {improvement:.6f}")

    print("✅ Training finished.")
    print(f"🏁 Best Val Chamfer: {best_val_loss:.6f}")


if __name__ == "__main__":
    train_implant_completion_gnn()
