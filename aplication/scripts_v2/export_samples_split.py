# scripts_v2/export_samples_split.py
import sys
import json
import argparse
from pathlib import Path
import torch
from torch.utils.data import Dataset

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset
from models.completion_full_gnn import CompletionFullGNN


# ----------------------------
# I/O
# ----------------------------
def write_ply_xyz(path: Path, points: torch.Tensor):
    """
    Writes ASCII PLY with xyz vertices only.
    points: [N,3] torch tensor
    """
    pts = points.detach().cpu().float().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x} {y} {z}\n")


def load_split(split_path: Path):
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    for key in ["train_ids", "val_ids", "test_ids"]:
        if key not in split:
            raise KeyError(
                f"Split file missing key '{key}'. Found keys: {list(split.keys())}"
            )
    return split


# ----------------------------
# Combined dataset with stable IDs
# ----------------------------
class CombinedWithIds(Dataset):
    """
    Combines TrainingSet + SkullBreakDataset with stable string IDs that match the split file.

    TrainingSet IDs:
      - uses training_set.complete_files stems if present (recommended)
      - else uses training_set.ids if present
      - else falls back to index strings

    SkullBreak IDs:
      - 'skullbreak__{defect_type}__{sample_id}'
      - matches your train_completion.py
    """

    def __init__(self, training_set: TrainingSet, skullbreak_set: SkullBreakDataset):
        self.training_set = training_set
        self.skullbreak_set = skullbreak_set

        # TrainingSet IDs
        train_ids = []
        if hasattr(training_set, "complete_files") and training_set.complete_files:
            train_ids = [p.stem for p in training_set.complete_files]
        elif hasattr(training_set, "ids") and training_set.ids:
            train_ids = [str(x) for x in training_set.ids]
        else:
            train_ids = [f"{i:03d}" for i in range(len(training_set))]

        # SkullBreak IDs
        sb_ids = []
        for s in getattr(skullbreak_set, "samples", []):
            sid = s.get("sample_id", "unknown")
            dt = s.get("defect_type", "unknown")
            sb_ids.append(f"skullbreak__{dt}__{sid}")

        self.train_ids = train_ids
        self.sb_ids = sb_ids
        self.ids = self.train_ids + self.sb_ids

        self.n_train = len(self.train_ids)
        self.n_sb = len(self.sb_ids)

    def __len__(self):
        return self.n_train + self.n_sb

    def __getitem__(self, idx):
        if idx < self.n_train:
            item = self.training_set[idx]
        else:
            item = self.skullbreak_set[idx - self.n_train]

        # Attach ID for debug/logging (won't break dict collate)
        item["_id"] = self.ids[idx]
        return item


def build_id_to_index_map(combined: CombinedWithIds):
    """
    Map stable ID -> combined dataset index.
    """
    return {sid: i for i, sid in enumerate(combined.ids)}


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        type=str,
        default="",
        help="Path to split JSON (outputs/splits/...json). If empty, exports first K samples by combined index.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Which subset from the split to export.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help="How many samples to export (from chosen subset).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/full_completion_exports",
        help="Output folder (relative to project root or absolute).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="outputs/checkpoints/best_full_completion_gnn.pt",
        help="Checkpoint path (relative to project root or absolute).",
    )
    parser.add_argument(
        "--include_training",
        action="store_true",
        help="If split is provided, include TrainingSet samples from the chosen subset (default: True).",
    )
    parser.add_argument(
        "--include_skullbreak",
        action="store_true",
        help="If split is provided, include SkullBreak samples from the chosen subset (default: True).",
    )
    args = parser.parse_args()

    # defaults: include both unless user explicitly restricts
    include_training = args.include_training or (not args.include_skullbreak)
    include_skullbreak = args.include_skullbreak or (not args.include_training)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load datasets (same as training)
    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading TrainingSet + SkullBreak from:", data_path)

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

    combined = CombinedWithIds(training_set, skullbreak_set)
    id_to_idx = build_id_to_index_map(combined)

    print(f"✅ TrainingSet: {len(training_set)} samples")
    print(f"✅ SkullBreak:  {len(skullbreak_set)} samples")
    print(f"✅ Combined:    {len(combined)} samples")

    # Load checkpoint
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = project_root / ckpt_path
    print("📦 Loading checkpoint:", ckpt_path)

    ckpt = torch.load(ckpt_path, map_location="cpu")

    # Instantiate model (best-model API: model(defective) only)
    model = CompletionFullGNN(
        coarse_points=ckpt.get("coarse_points", 4096),
        def_points=ckpt.get("def_points", 3072),
        latent_dim=ckpt.get("latent_dim", 256),
        gnn_hidden=ckpt.get("gnn_hidden", 64),
        gnn_layers=ckpt.get("gnn_layers", 3),
        k=ckpt.get("k", 16),
        use_fps=ckpt.get("use_fps", True),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("✅ Model loaded and set to eval().")

    # Output dir
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print("📂 Export folder:", out_dir)

    # Choose samples
    export_indices = []
    export_ids = []

    if args.split:
        split_path = Path(args.split)
        if not split_path.is_absolute():
            split_path = project_root / split_path
        print("🧾 Loading split:", split_path)
        split = load_split(split_path)

        subset_key = f"{args.subset}_ids"
        wanted_ids = [str(x) for x in split[subset_key]]

        # Filter by dataset type
        filtered = []
        for sid in wanted_ids:
            is_sb = sid.startswith("skullbreak__")
            if is_sb and include_skullbreak:
                filtered.append(sid)
            if (not is_sb) and include_training:
                filtered.append(sid)

        # Keep only IDs that exist in our current combined dataset
        filtered = [sid for sid in filtered if sid in id_to_idx]

        if len(filtered) == 0:
            raise RuntimeError(
                f"No IDs from split subset '{args.subset}' matched the current combined dataset.\n"
                f"- Did you generate the split from a different dataset root?\n"
                f"- Did you change folder structure or filenames?\n"
            )

        filtered = filtered[: min(args.k, len(filtered))]
        export_ids = filtered
        export_indices = [id_to_idx[sid] for sid in export_ids]
        print(f"➡️ Exporting {len(export_indices)} samples from subset='{args.subset}'")

    else:
        # fallback: first K by combined index
        export_indices = list(range(min(args.k, len(combined))))
        export_ids = [combined.ids[i] for i in export_indices]
        print(f"➡️ Exporting first {len(export_indices)} samples by combined index (no split provided)")

    # Export loop
    for i, (ds_idx, sid) in enumerate(zip(export_indices, export_ids)):
        item = combined[ds_idx]

        defective = item["defective"].to(device)
        complete = item["complete"].to(device)
        implant = item.get("implant", None)
        if implant is not None:
            implant = implant.to(device)

        print(f"➡️  [{i+1:03d}/{len(export_indices):03d}] id={sid} (combined_idx={ds_idx})")

        with torch.no_grad():
            refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

        refined_gen = refined_full[~mask_def] if (~mask_def).any() else refined_full[:0]

        # Subfolder per subset for cleanliness (if split used)
        subfolder = args.subset if args.split else "unsplit"
        sample_dir = out_dir / subfolder
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Save
        write_ply_xyz(sample_dir / f"{sid}__defective.ply", defective.pos)
        write_ply_xyz(sample_dir / f"{sid}__gt_complete.ply", complete.pos)
        write_ply_xyz(sample_dir / f"{sid}__coarse_full.ply", coarse_full)
        write_ply_xyz(sample_dir / f"{sid}__refined_full.ply", refined_full)
        write_ply_xyz(sample_dir / f"{sid}__refined_generated_only.ply", refined_gen)

        # Implant (if present)
        if implant is not None and hasattr(implant, "pos"):
            write_ply_xyz(sample_dir / f"{sid}__implant.ply", implant.pos)

    print("✅ Export done.")
    print(f"📁 Output written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()


# python export_samples_split.py \
#   --split outputs/splits/full_completion_split_seed42_v10_10.json \
#   --subset test \
#   --k 10 \
#   --out outputs/best_model

