# scripts/train_resgnn_combined.py

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys
import time
from datetime import datetime

from torch.utils.data import ConcatDataset, random_split
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.simple_gnn import SimpleResGNN
from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset

####################################
# Chamfer distance utility
####################################
def _subsample_points(points, n_samples):
    B, N, _ = points.shape
    if N <= n_samples:
        return points
    idx = torch.randperm(N, device=points.device)[:n_samples]
    return points[:, idx, :]

def chamfer_distance(pred, target, n_samples=2000):
    pred_s = _subsample_points(pred, n_samples)
    target_s = _subsample_points(target, n_samples)

    dist = torch.cdist(pred_s, target_s)

    min_pred_to_target = dist.min(dim=2)[0]
    min_target_to_pred = dist.min(dim=1)[0]

    loss_batch = min_pred_to_target.mean(dim=1) + min_target_to_pred.mean(dim=1)
    return loss_batch.mean()

####################################
# Training
####################################

def train_resgnn():
    print("=== TRAINING SimpleResGNN ON COMBINED DATASET ===")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  CUDA not available, using CPU")

    # Datasets
    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading datasets...")

    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True, stats=training_set.stats)

    combined_dataset = ConcatDataset([training_set, skullbreak_set])

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(combined_dataset))
    test_size = len(combined_dataset) - train_size
    train_dataset, test_dataset = random_split(combined_dataset, [train_size, test_size], generator=generator)

    print(f"📊 Dataset: {len(train_dataset)} train, {len(test_dataset)} test")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Model
    model = SimpleResGNN(max_vertices=51000).to(device)
    print(f"📊 Model max_vertices: {model.max_vertices}")
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8, verbose=True)

    # Checkpoints
    ckpt_dir = project_root / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ckpt_dir / "best_resgnn_combined.pt"

    best_val_loss = float('inf')

    num_epochs = 100
    accum_steps = 4  # gradient accumulation steps

    print("🎯 Starting training (with gradient accumulation)...")

    for epoch in range(num_epochs):
        start_time = time.time()

        ####################################
        # TRAIN
        ####################################
        model.train()
        train_loss = 0.0
        train_batches = 0

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            defective_data = batch['defective'][0].to(device)
            complete_data  = batch['complete'][0].to(device)

            defective_data.batch = torch.zeros(
                defective_data.pos.size(0),
                dtype=torch.long,
                device=device
            )

            target_vertices = complete_data.pos.size(0)

            if target_vertices > model.max_vertices:
                # we could also clamp to max_vertices and crop GT,
                # but for now just skip these rare cases
                print(f"❌ SKIPPING (train): Target vertices {target_vertices} > max {model.max_vertices}")
                continue

            pred = model(defective_data, target_vertices=target_vertices)  # [1, N, 3]
            pred = pred.squeeze(0)  # -> [N, 3] for loss

            if pred.shape != complete_data.pos.shape:
                print(f"❌ SHAPE MISMATCH (train): pred {pred.shape} vs target {complete_data.pos.shape}")
                continue

            loss = criterion(pred, complete_data.pos)
            loss = loss / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * accum_steps  # undo division for logging
            train_batches += 1

        # Flush remaining gradients if steps not multiple of accum_steps
        if train_batches > 0 and (step + 1) % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            optimizer.zero_grad()

        if train_batches == 0:
            print("❌ No train batches processed this epoch (all skipped). Check vertex sizes!")
            continue

        avg_train_loss = train_loss / train_batches

        ####################################
        # VALIDATION
        ####################################
        model.eval()
        val_loss = 0.0
        val_chamfer = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in test_loader:
                defective_data = batch['defective'][0].to(device)
                complete_data  = batch['complete'][0].to(device)

                defective_data.batch = torch.zeros(
                    defective_data.pos.size(0),
                    dtype=torch.long,
                    device=device
                )

                target_vertices = complete_data.pos.size(0)

                if target_vertices > model.max_vertices:
                    print(f"❌ SKIPPING (val): Target vertices {target_vertices} > max {model.max_vertices}")
                    continue

                pred = model(defective_data, target_vertices=target_vertices)  # [1, N, 3]
                pred_batch = pred  # keep [B, N, 3] for Chamfer
                pred = pred.squeeze(0)  # [N, 3] for MSE

                if pred.shape != complete_data.pos.shape:
                    print(f"❌ SHAPE MISMATCH (val): pred {pred.shape} vs target {complete_data.pos.shape}")
                    continue

                mse = criterion(pred, complete_data.pos)

                # Chamfer metric
                target_pc = complete_data.pos.unsqueeze(0)  # [1, N, 3]
                ch = chamfer_distance(pred_batch, target_pc, n_samples=2000)

                val_loss += mse.item()
                val_chamfer += ch.item()
                val_batches += 1

        if val_batches == 0:
            print("❌ No validation batches processed this epoch.")
            continue

        avg_val_loss = val_loss / val_batches
        avg_val_chamfer = val_chamfer / val_batches

        scheduler.step(avg_val_loss)

        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']

        print(f"📍 Epoch {epoch+1:03d} | Time: {epoch_time:.1f}s")
        print(f"   Train MSE: {avg_train_loss:.6f}")
        print(f"   Val   MSE: {avg_val_loss:.6f}, Chamfer: {avg_val_chamfer:.6f}, LR: {current_lr:.2e}")

        # Checkpoint
        if avg_val_loss < best_val_loss:
            improvement = best_val_loss - avg_val_loss
            best_val_loss = avg_val_loss

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_chamfer': avg_val_chamfer,
                'max_vertices': model.max_vertices,
                'architecture': 'SimpleResGNN',
                'run_id': datetime.now().strftime("%Y%m%d_%H%M%S"),
                'timestamp': datetime.now().isoformat()
            }

            torch.save(checkpoint, checkpoint_path)
            print(f"💾 Saved new best model! Improvement: {improvement:.6f}")

    print("✅ Training finished.")
    print(f"🏁 Best Val MSE: {best_val_loss:.6f}")

if __name__ == "__main__":
    train_resgnn()
