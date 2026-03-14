# scripts_v2/train_completion.py
import sys
import time
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.optim as optim
from torch.utils.data import ConcatDataset, Subset
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset
from models.completion_full_gnn import CompletionFullGNN


####################################
# Chamfer distance (subsampled)
####################################
def _subsample_points(points, n_samples):
    # points: [B, N, 3]
    B, N, _ = points.shape
    if N <= n_samples:
        return points
    idx = torch.randperm(N, device=points.device)[:n_samples]
    return points[:, idx, :]


def chamfer_distance(pred, target, n_samples=4000):
    # pred: [B,N,3], target: [B,M,3]
    pred_s = _subsample_points(pred, n_samples)
    tgt_s = _subsample_points(target, n_samples)

    dist = torch.cdist(pred_s, tgt_s)           # [B, Ns, Ms]
    min_p2t = dist.min(dim=2)[0].mean(dim=1)    # [B]
    min_t2p = dist.min(dim=1)[0].mean(dim=1)    # [B]
    return (min_p2t + min_t2p).mean()


####################################
# Stable grouped split by sample_id
####################################
def _split_bucket(sample_id: str, seed: int = 42) -> float:
    """
    Deterministically map sample_id -> [0,1).
    Using a hash makes it stable even if dataset ordering changes.
    """
    s = f"{sample_id}__seed{seed}".encode("utf-8")
    h = hashlib.md5(s).hexdigest()
    x = int(h[:8], 16)  # use first 32 bits
    return x / float(0xFFFFFFFF)


def make_grouped_splits(
    training_set: TrainingSet,
    skullbreak_set: SkullBreakDataset,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    """
    Creates train/val/test subsets where ALL items with the same sample_id
    go to the same split (prevents leakage across defect variants).
    """
    assert 0 < train_ratio < 1
    assert 0 <= val_ratio < 1
    assert train_ratio + val_ratio < 1, "train_ratio + val_ratio must be < 1"

    combined = ConcatDataset([training_set, skullbreak_set])

    # Offsets inside ConcatDataset
    offsets = [0, len(training_set)]

    def assign(sample_id: str) -> str:
        r = _split_bucket(sample_id, seed=seed)
        if r < train_ratio:
            return "train"
        elif r < train_ratio + val_ratio:
            return "val"
        else:
            return "test"

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    # training_set items
    for i, meta in enumerate(training_set.samples):
        sid = str(meta["sample_id"])
        split = assign(sid)
        gi = offsets[0] + i
        if split == "train":
            train_idx.append(gi)
        elif split == "val":
            val_idx.append(gi)
        else:
            test_idx.append(gi)

    # skullbreak_set items
    for i, meta in enumerate(skullbreak_set.samples):
        sid = str(meta["sample_id"])
        split = assign(sid)
        gi = offsets[1] + i
        if split == "train":
            train_idx.append(gi)
        elif split == "val":
            val_idx.append(gi)
        else:
            test_idx.append(gi)

    train_ds = Subset(combined, train_idx)
    val_ds = Subset(combined, val_idx)
    test_ds = Subset(combined, test_idx)
    return train_ds, val_ds, test_ds


####################################
# Training
####################################
def train_full_completion_gnn():
    print("=== TRAINING CompletionFullGNN: defective -> full skull (Chamfer loss) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA not available, using CPU")

    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading datasets...")
    print(f"🔍 Loading data from: {data_path / 'training_set'}")

    training_set = TrainingSet(
        data_path,
        normalize=True,
        center_on_defective=True,
    )
    skullbreak_set = SkullBreakDataset(
        data_path,
        normalize=True,
        stats=training_set.stats,
        center_on_defective=True,
    )

    # ✅ Stable, leakage-safe split by sample_id
    train_ds, val_ds, test_ds = make_grouped_splits(
        training_set=training_set,
        skullbreak_set=skullbreak_set,
        train_ratio=0.80,
        val_ratio=0.10,
        seed=42,
    )

    print(f"📊 Dataset: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # Model (✅ keep API compatible with your uploaded best model)
    model = CompletionFullGNN(
        coarse_points=4096,
        def_points=3072,      # 3072 copied + 1024 generated
        latent_dim=256,
        gnn_hidden=64,
        gnn_layers=3,
        k=16,
        use_fps=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Coarse + GNN total parameters: {total_params:,}")
    print("📊 Coarse points: 4096 (3072 copied + 1024 generated)")

    optimizer = optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    ckpt_dir = project_root / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ckpt_dir / "best_full_completion_gnn.pt"

    best_val = float("inf")
    num_epochs = 80
    accum_steps = 4

    # Loss weights (same as your best approach)
    lambda_fix = 10.0          # keep copied skull points fixed (strong)

    print("🎯 Starting training (Chamfer loss on full skull completion)...")

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()

        train_loss = 0.0
        nb = 0

        for step, batch in enumerate(train_loader):
            defective = batch["defective"][0].to(device)
            complete  = batch["complete"][0].to(device)

            refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

            pred = refined_full.unsqueeze(0)     # [1,P,3]
            gt   = complete.pos.unsqueeze(0)     # [1,M,3]

            # 1) global full skull chamfer
            L_full = chamfer_distance(pred, gt, n_samples=4000)

            # 2) keep copied points fixed: penalize delta on mask_def==True
            if mask_def.any():
                L_fix = (delta[mask_def] ** 2).mean()
            else:
                L_fix = torch.tensor(0.0, device=device)

            loss = L_full + lambda_fix * L_fix
            (loss / accum_steps).backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item()
            nb += 1

        # flush
        if nb > 0 and (step + 1) % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_train = train_loss / max(nb, 1)

        # ---- val
        model.eval()
        val_loss = 0.0
        vb = 0
        with torch.no_grad():
            for batch in val_loader:
                defective = batch["defective"][0].to(device)
                complete  = batch["complete"][0].to(device)

                refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)
                pred = refined_full.unsqueeze(0)
                gt   = complete.pos.unsqueeze(0)

                L_full = chamfer_distance(pred, gt, n_samples=4000)
                L_fix = (delta[mask_def] ** 2).mean() if mask_def.any() else torch.tensor(0.0, device=device)

                loss = L_full + lambda_fix * L_fix

                val_loss += loss.item()
                vb += 1

        avg_val = val_loss / max(vb, 1)
        scheduler.step(avg_val)

        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        print(f"📍 Epoch {epoch+1:03d} | Time: {dt:.1f}s")
        print(f"   Train Loss: {avg_train:.6f}")
        print(f"   Val   Loss: {avg_val:.6f} | LR: {lr:.2e}")

        if avg_val < best_val:
            improvement = best_val - avg_val
            best_val = avg_val
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train,
                "val_loss": avg_val,
                "coarse_points": 4096,
                "def_points": 3072,
                "gen_points": 1024,
                "architecture": "CompletionFullGNN_groupedSplit_by_sample_id",
                "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "timestamp": datetime.now().isoformat(),
            }
            torch.save(ckpt, checkpoint_path)
            print(f"💾 Saved new best model! Improvement: {improvement if improvement!=float('inf') else 0.0:.6f}")

    # Optional: final test evaluation (no checkpointing)
    model.eval()
    test_loss = 0.0
    tb = 0
    with torch.no_grad():
        for batch in test_loader:
            defective = batch["defective"][0].to(device)
            complete  = batch["complete"][0].to(device)

            refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)
            pred = refined_full.unsqueeze(0)
            gt   = complete.pos.unsqueeze(0)

            L_full = chamfer_distance(pred, gt, n_samples=4000)
            L_fix = (delta[mask_def] ** 2).mean() if mask_def.any() else torch.tensor(0.0, device=device)
            loss = L_full + lambda_fix * L_fix

            test_loss += loss.item()
            tb += 1

    avg_test = test_loss / max(tb, 1)
    print("✅ Training finished.")
    print(f"🏁 Best Val: {best_val:.6f}")
    print(f"🧪 Test Loss: {avg_test:.6f}")
    print("=== FULL COMPLETION + GNN TRAINING DONE ===")


if __name__ == "__main__":
    train_full_completion_gnn()

