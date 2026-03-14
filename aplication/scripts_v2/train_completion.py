# scripts_v2/train_completion.py
import sys
import time
import json
import hashlib
from datetime import datetime
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import Dataset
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

    dist = torch.cdist(pred_s, tgt_s)  # [B, Ns, Ms]
    min_p2t = dist.min(dim=2)[0].mean(dim=1)  # [B]
    min_t2p = dist.min(dim=1)[0].mean(dim=1)  # [B]
    return (min_p2t + min_t2p).mean()


####################################
# Implant helpers (for 3 fixes)
####################################
def centroid(x: torch.Tensor) -> torch.Tensor:
    # x: [N,3] -> [3]
    return x.mean(dim=0)


def rms_radius(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    # x: [N,3], c: [3] -> scalar
    d2 = ((x - c) ** 2).sum(dim=1)
    return torch.sqrt(d2.mean() + 1e-8)


####################################
# Stable combined dataset with IDs
####################################
class CombinedWithIds(Dataset):
    """
    Wrap TrainingSet + SkullBreakDataset into a single dataset that has stable string IDs.
    This makes splits deterministic and stable even if file ordering changes.
    """

    def __init__(self, training_set: TrainingSet, skullbreak_set: SkullBreakDataset):
        self.training_set = training_set
        self.skullbreak_set = skullbreak_set

        # TrainingSet IDs from paired file stems (complete files)
        self.train_ids = [p.stem for p in getattr(training_set, "complete_files", [])]

        # SkullBreak IDs from its internal samples list (sample_id + defect_type)
        self.sb_ids = []
        for s in getattr(skullbreak_set, "samples", []):
            sid = s.get("sample_id", "unknown")
            dt = s.get("defect_type", "unknown")
            self.sb_ids.append(f"skullbreak__{dt}__{sid}")

        self.ids = self.train_ids + self.sb_ids
        self.n_train = len(self.train_ids)
        self.n_sb = len(self.sb_ids)

        print(
            f"📌 CombinedWithIds: TrainingSet={self.n_train}, SkullBreak={self.n_sb}, Total={len(self.ids)}"
        )

    def __len__(self):
        return self.n_train + self.n_sb

    def __getitem__(self, idx):
        if idx < self.n_train:
            item = self.training_set[idx]
        else:
            item = self.skullbreak_set[idx - self.n_train]

        # Attach id for debugging (won't break PyG DataLoader dict collate)
        item["_id"] = self.ids[idx]
        return item


def _hash_to_unit_interval(s: str) -> float:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    x = int(h[:8], 16)  # use first 32 bits
    return x / float(0xFFFFFFFF)


def make_stable_split(ids, seed=42, val_ratio=0.1, test_ratio=0.1):
    """
    Deterministic split based on hashing (seed + id).
    - test: u < test_ratio
    - val:  test_ratio <= u < test_ratio + val_ratio
    - train: otherwise
    """
    assert 0.0 <= val_ratio < 1.0
    assert 0.0 <= test_ratio < 1.0
    assert val_ratio + test_ratio < 1.0

    train_idx, val_idx, test_idx = [], [], []

    for i, sid in enumerate(ids):
        u = _hash_to_unit_interval(f"{seed}__{sid}")
        if u < test_ratio:
            test_idx.append(i)
        elif u < (test_ratio + val_ratio):
            val_idx.append(i)
        else:
            train_idx.append(i)

    return train_idx, val_idx, test_idx


class SubsetByIndex(Dataset):
    def __init__(self, base: Dataset, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[self.indices[i]]


####################################
# Training
####################################
def train_full_completion_gnn():
    print("=== TRAINING CompletionFullGNN: defective -> full skull (full + implant + anchors) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA not available, using CPU")

    # IMPORTANT: root must be processed/downsampled (NOT /training_set)
    data_root = project_root / "processed" / "downsampled"
    print("📂 Loading datasets...")
    print(f"🔍 TrainingSet root:  {data_root}")
    print(f"🔍 SkullBreak root:   {data_root}")
    print(f"🔍 Loading data from: {data_root / 'training_set'}")

    training_set = TrainingSet(
        data_root,
        normalize=True,
        center_on_defective=True,
    )

    # These kwargs are safe ONLY if your SkullBreakDataset supports them.
    skullbreak_set = SkullBreakDataset(
        data_root,
        normalize=True,
        stats=training_set.stats,
        center_on_defective=True,
        require_implant=True,
        verbose=True,
    )

    combined = CombinedWithIds(training_set, skullbreak_set)

    # ---- stable split
    seed = 42
    val_ratio = 0.1
    test_ratio = 0.1
    train_idx, val_idx, test_idx = make_stable_split(
        combined.ids, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio
    )

    train_ds = SubsetByIndex(combined, train_idx)
    val_ds = SubsetByIndex(combined, val_idx)
    test_ds = SubsetByIndex(combined, test_idx)

    print(f"📊 Dataset: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")

    # Save split for reproducibility
    split_dir = project_root / "outputs" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / f"full_completion_split_seed{seed}_v{int(val_ratio*100)}_{int(test_ratio*100)}.json"
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "train_ids": [combined.ids[i] for i in train_idx],
                "val_ids": [combined.ids[i] for i in val_idx],
                "test_ids": [combined.ids[i] for i in test_idx],
            },
            f,
            indent=2,
        )
    print(f"🧾 Saved stable split to: {split_path}")

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # ---- model (KEEP SAME API/ARGS AS BEST MODEL)
    model = CompletionFullGNN(
        coarse_points=4096,
        def_points=3072,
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

    # ---------------------------
    # Loss weights
    # ---------------------------
    lambda_fix = 10.0            # keep copied points fixed

    # Implant supervision (shape)
    lambda_implant_cd = 1.0      # chamfer(pred_gen, gt_implant)
    implant_n = 1024             # subsample size for implant chamfer

    # FIX 1: centroid anchor (prevents same-position collapse)
    lambda_center = 5.0          # ||mean(pred_gen) - mean(gt_implant)||^2

    # FIX 2: "generate around defect center" prior
    # (since model API is model(defective) only, we implement it as a loss:
    # encourage generated points to stay near the defect center)
    lambda_near = 0.1            # mean ||pred_gen - defect_center||^2

    # FIX 3: radius/scale match (prevents same-size generic blob)
    lambda_radius = 0.5          # (rms_radius(pred_gen) - rms_radius(gt_implant))^2

    print("🎯 Starting training (Chamfer full + implant Chamfer + center/near/radius anchors)...")

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()

        train_total = 0.0
        nb = 0

        # term logging (averages)
        sum_full = 0.0
        sum_fix = 0.0
        sum_impl = 0.0
        sum_center = 0.0
        sum_near = 0.0
        sum_radius = 0.0
        used_implant_batches = 0

        for step, batch in enumerate(train_loader):
            defective = batch["defective"][0].to(device)
            complete = batch["complete"][0].to(device)

            implant = batch.get("implant", None)
            if implant is not None:
                implant = implant[0].to(device)

            refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

            pred_full = refined_full.unsqueeze(0)     # [1,P,3]
            gt_full = complete.pos.unsqueeze(0)       # [1,M,3]

            # (A) full skull chamfer
            L_full = chamfer_distance(pred_full, gt_full, n_samples=4000)

            # (B) keep copied points fixed
            L_fix = (delta[mask_def] ** 2).mean() if mask_def.any() else torch.tensor(0.0, device=device)

            # (C) Implant-related terms on GENERATED-ONLY points
            L_implant = torch.tensor(0.0, device=device)
            L_center = torch.tensor(0.0, device=device)
            L_near = torch.tensor(0.0, device=device)
            L_radius = torch.tensor(0.0, device=device)

            gen_mask = ~mask_def
            if implant is not None and hasattr(implant, "pos") and implant.pos is not None and gen_mask.any():
                pred_gen_pts = refined_full[gen_mask]          # [G,3]
                gt_impl_pts = implant.pos                      # [I,3]

                # FIX 2: use GT implant centroid as defect center (best signal)
                c_gt = centroid(gt_impl_pts)                   # [3]
                c_pred = centroid(pred_gen_pts)                # [3]

                # implant chamfer (shape)
                L_implant = chamfer_distance(
                    pred_gen_pts.unsqueeze(0),
                    gt_impl_pts.unsqueeze(0),
                    n_samples=implant_n,
                )

                # FIX 1: centroid anchor
                L_center = ((c_pred - c_gt) ** 2).mean()

                # FIX 2: "generate around defect center" prior (keeps points near hole region)
                L_near = ((pred_gen_pts - c_gt) ** 2).sum(dim=1).mean()

                # FIX 3: radius match (scale/extent)
                r_pred = rms_radius(pred_gen_pts, c_pred)
                r_gt = rms_radius(gt_impl_pts, c_gt)
                L_radius = (r_pred - r_gt) ** 2

                used_implant_batches += 1

            loss = (
                L_full
                + lambda_fix * L_fix
                + lambda_implant_cd * L_implant
                + lambda_center * L_center
                + lambda_near * L_near
                + lambda_radius * L_radius
            )

            (loss / accum_steps).backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()

            train_total += loss.item()
            nb += 1

            sum_full += float(L_full.detach().cpu())
            sum_fix += float(L_fix.detach().cpu())
            sum_impl += float(L_implant.detach().cpu())
            sum_center += float(L_center.detach().cpu())
            sum_near += float(L_near.detach().cpu())
            sum_radius += float(L_radius.detach().cpu())

        # flush
        if nb > 0 and (step + 1) % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_train = train_total / max(nb, 1)

        # ---- val
        model.eval()
        val_total = 0.0
        vb = 0

        sum_full_v = 0.0
        sum_fix_v = 0.0
        sum_impl_v = 0.0
        sum_center_v = 0.0
        sum_near_v = 0.0
        sum_radius_v = 0.0
        used_implant_batches_val = 0

        with torch.no_grad():
            for batch in val_loader:
                defective = batch["defective"][0].to(device)
                complete = batch["complete"][0].to(device)

                implant = batch.get("implant", None)
                if implant is not None:
                    implant = implant[0].to(device)

                refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

                pred_full = refined_full.unsqueeze(0)
                gt_full = complete.pos.unsqueeze(0)

                L_full = chamfer_distance(pred_full, gt_full, n_samples=4000)
                L_fix = (delta[mask_def] ** 2).mean() if mask_def.any() else torch.tensor(0.0, device=device)

                L_implant = torch.tensor(0.0, device=device)
                L_center = torch.tensor(0.0, device=device)
                L_near = torch.tensor(0.0, device=device)
                L_radius = torch.tensor(0.0, device=device)

                gen_mask = ~mask_def
                if implant is not None and hasattr(implant, "pos") and implant.pos is not None and gen_mask.any():
                    pred_gen_pts = refined_full[gen_mask]
                    gt_impl_pts = implant.pos

                    c_gt = centroid(gt_impl_pts)
                    c_pred = centroid(pred_gen_pts)

                    L_implant = chamfer_distance(
                        pred_gen_pts.unsqueeze(0),
                        gt_impl_pts.unsqueeze(0),
                        n_samples=implant_n,
                    )
                    L_center = ((c_pred - c_gt) ** 2).mean()
                    L_near = ((pred_gen_pts - c_gt) ** 2).sum(dim=1).mean()

                    r_pred = rms_radius(pred_gen_pts, c_pred)
                    r_gt = rms_radius(gt_impl_pts, c_gt)
                    L_radius = (r_pred - r_gt) ** 2

                    used_implant_batches_val += 1

                loss = (
                    L_full
                    + lambda_fix * L_fix
                    + lambda_implant_cd * L_implant
                    + lambda_center * L_center
                    + lambda_near * L_near
                    + lambda_radius * L_radius
                )

                val_total += loss.item()
                vb += 1

                sum_full_v += float(L_full.detach().cpu())
                sum_fix_v += float(L_fix.detach().cpu())
                sum_impl_v += float(L_implant.detach().cpu())
                sum_center_v += float(L_center.detach().cpu())
                sum_near_v += float(L_near.detach().cpu())
                sum_radius_v += float(L_radius.detach().cpu())

        avg_val = val_total / max(vb, 1)
        scheduler.step(avg_val)

        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        # averages of terms (for readability)
        def _avg(x, n): return x / max(n, 1)

        print(f"📍 Epoch {epoch+1:03d} | Time: {dt:.1f}s | LR: {lr:.2e}")
        print(
            f"   Train Loss: {avg_train:.6f}  (implant used: {used_implant_batches}/{max(nb,1)})\n"
            f"     terms: full={_avg(sum_full, nb):.4f}  fix={_avg(sum_fix, nb):.4f}  implCD={_avg(sum_impl, nb):.4f}  "
            f"center={_avg(sum_center, nb):.4f}  near={_avg(sum_near, nb):.4f}  radius={_avg(sum_radius, nb):.4f}"
        )
        print(
            f"   Val   Loss: {avg_val:.6f}  (implant used: {used_implant_batches_val}/{max(vb,1)})\n"
            f"     terms: full={_avg(sum_full_v, vb):.4f}  fix={_avg(sum_fix_v, vb):.4f}  implCD={_avg(sum_impl_v, vb):.4f}  "
            f"center={_avg(sum_center_v, vb):.4f}  near={_avg(sum_near_v, vb):.4f}  radius={_avg(sum_radius_v, vb):.4f}"
        )

        if avg_val < best_val:
            improvement = (best_val - avg_val) if best_val != float("inf") else 0.0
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
                "latent_dim": 256,
                "gnn_hidden": 64,
                "gnn_layers": 3,
                "k": 16,
                "use_fps": True,
                "architecture": "CompletionFullGNN_copied3072_gen1024_masked_deform",
                "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "timestamp": datetime.now().isoformat(),
                "split_file": str(split_path),
                "seed": seed,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "lambda_fix": lambda_fix,
                "lambda_implant_cd": lambda_implant_cd,
                "lambda_center": lambda_center,
                "lambda_near": lambda_near,
                "lambda_radius": lambda_radius,
                "implant_n": implant_n,
            }
            torch.save(ckpt, checkpoint_path)
            print(f"💾 Saved new best model! Improvement: {improvement:.6f}")

    print("✅ Training finished.")
    print(f"🏁 Best Val: {best_val:.6f}")

    # ---- final test eval using best checkpoint
    if checkpoint_path.exists() and len(test_ds) > 0:
        print("🧪 Evaluating best checkpoint on TEST set...")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        test_total = 0.0
        tb = 0
        used_implant_batches_test = 0

        with torch.no_grad():
            for batch in test_loader:
                defective = batch["defective"][0].to(device)
                complete = batch["complete"][0].to(device)

                implant = batch.get("implant", None)
                if implant is not None:
                    implant = implant[0].to(device)

                refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

                pred_full = refined_full.unsqueeze(0)
                gt_full = complete.pos.unsqueeze(0)

                L_full = chamfer_distance(pred_full, gt_full, n_samples=4000)
                L_fix = (delta[mask_def] ** 2).mean() if mask_def.any() else torch.tensor(0.0, device=device)

                L_implant = torch.tensor(0.0, device=device)
                L_center = torch.tensor(0.0, device=device)
                L_near = torch.tensor(0.0, device=device)
                L_radius = torch.tensor(0.0, device=device)

                gen_mask = ~mask_def
                if implant is not None and hasattr(implant, "pos") and implant.pos is not None and gen_mask.any():
                    pred_gen_pts = refined_full[gen_mask]
                    gt_impl_pts = implant.pos

                    c_gt = centroid(gt_impl_pts)
                    c_pred = centroid(pred_gen_pts)

                    L_implant = chamfer_distance(
                        pred_gen_pts.unsqueeze(0),
                        gt_impl_pts.unsqueeze(0),
                        n_samples=implant_n,
                    )
                    L_center = ((c_pred - c_gt) ** 2).mean()
                    L_near = ((pred_gen_pts - c_gt) ** 2).sum(dim=1).mean()

                    r_pred = rms_radius(pred_gen_pts, c_pred)
                    r_gt = rms_radius(gt_impl_pts, c_gt)
                    L_radius = (r_pred - r_gt) ** 2

                    used_implant_batches_test += 1

                loss = (
                    L_full
                    + lambda_fix * L_fix
                    + lambda_implant_cd * L_implant
                    + lambda_center * L_center
                    + lambda_near * L_near
                    + lambda_radius * L_radius
                )

                test_total += loss.item()
                tb += 1

        avg_test = test_total / max(tb, 1)
        print(f"✅ TEST Loss: {avg_test:.6f}  (implant used: {used_implant_batches_test}/{max(tb,1)})")

    print("=== FULL COMPLETION + GNN TRAINING DONE ===")


if __name__ == "__main__":
    train_full_completion_gnn()
