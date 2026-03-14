# src/data/skullbreak_dataset.py
import torch
from torch_geometric.data import Dataset
from pathlib import Path
from collections import defaultdict


class SkullBreakDataset(Dataset):
    def __init__(
        self,
        root_dir,
        defect_types=None,
        normalize=True,
        stats=None,
        center_on_defective=False,
        require_implant=True,  # <--- NEW (default keeps your logic)
        verbose=True,          # <--- NEW
    ):
        """
        SkullBreak Dataset - Multiple defect types

        Structure under root_dir/skullbreak:
        skullbreak/
        ├── complete_skull/000.pt, 001.pt...
        ├── defective_skull/<defect_type>/000.pt...
        └── implant/<defect_type>/000.pt...
        """
        self.root_path = Path(root_dir) / "skullbreak"
        self.normalize = normalize
        self.center_on_defective = center_on_defective
        self.require_implant = require_implant
        self.verbose = verbose

        self.defect_types = defect_types or [
            "bilateral",
            "frontoorbital",
            "parietotemporal",
            "random_1",
            "random_2",
        ]

        self.samples = self._load_samples()

        # Normalization stats
        if stats is not None:
            self.stats = stats
            if self.verbose:
                print("📊 SkullBreak Normalization - Using shared stats")
        elif self.normalize:
            self.stats = self._calculate_normalization_stats()
            if self.verbose:
                print(f"📊 SkullBreak Normalization - Mean: {self.stats['mean']}")
                print(f"📊 SkullBreak Normalization - Std:  {self.stats['std']}")
        else:
            self.stats = None

        if self.verbose:
            print(f"✅ SkullBreak: {len(self.samples)} total samples")
            print(f"✅ Defect types: {self.defect_types}")

        # If we ended up with 0, give a strong hint *why*
        if self.verbose and len(self.samples) == 0:
            print("⚠️ SkullBreakDataset produced 0 samples.")
            print(f"   root_path resolved to: {self.root_path}")
            print("   Expected folders:")
            print(f"     {self.root_path / 'complete_skull'}")
            print(f"     {self.root_path / 'defective_skull' / '<defect_type>'}")
            if self.require_implant:
                print(f"     {self.root_path / 'implant' / '<defect_type>'}")

    def _load_samples(self):
        """Load all samples across defect types."""
        samples = []
        complete_dir = self.root_path / "complete_skull"
        complete_files = sorted(list(complete_dir.glob("*.pt")))

        if self.verbose:
            print(f"🔍 SkullBreak: found {len(complete_files)} complete skull files in {complete_dir}")

        # For debugging: count matches per defect type
        per_type_counts = defaultdict(int)

        for complete_file in complete_files:
            sample_id = complete_file.stem

            for defect_type in self.defect_types:
                defective_path = self.root_path / "defective_skull" / defect_type / f"{sample_id}.pt"
                implant_path = self.root_path / "implant" / defect_type / f"{sample_id}.pt"

                if not defective_path.exists():
                    continue

                if self.require_implant and (not implant_path.exists()):
                    continue

                entry = {
                    "sample_id": sample_id,
                    "defect_type": defect_type,
                    "complete_path": complete_file,
                    "defective_path": defective_path,
                }
                if self.require_implant:
                    entry["implant_path"] = implant_path

                samples.append(entry)
                per_type_counts[defect_type] += 1

        if self.verbose:
            for dt in self.defect_types:
                print(f"   ✅ pairs for {dt}: {per_type_counts[dt]}")

        return samples

    def _calculate_normalization_stats(self, num_samples=20):
        """Calculate normalization from complete skulls."""
        print("📈 Calculating normalization statistics (SkullBreak)...")
        all_positions = []

        for i in range(min(num_samples, len(self.samples))):
            data = torch.load(self.samples[i]["complete_path"], weights_only=False)
            all_positions.append(data.pos)

        if len(all_positions) == 0:
            # avoid crash; caller will see 0 samples anyway
            mean = torch.zeros(3)
            std = torch.ones(3)
            return {"mean": mean, "std": std}

        all_positions = torch.cat(all_positions, dim=0)
        stats = {
            "mean": all_positions.mean(dim=0),
            "std": all_positions.std(dim=0),
        }
        stats["std"] = torch.where(stats["std"] == 0, torch.ones_like(stats["std"]), stats["std"])
        return stats

    def _normalize_data(self, data):
        if self.normalize and self.stats is not None:
            data.pos = (data.pos - self.stats["mean"]) / self.stats["std"]
        return data

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_info = self.samples[idx]

        complete_data = torch.load(sample_info["complete_path"], weights_only=False)
        defective_data = torch.load(sample_info["defective_path"], weights_only=False)

        implant_data = None
        if self.require_implant:
            implant_data = torch.load(sample_info["implant_path"], weights_only=False)

        if self.normalize:
            complete_data = self._normalize_data(complete_data)
            defective_data = self._normalize_data(defective_data)
            if implant_data is not None:
                implant_data = self._normalize_data(implant_data)

        # Optional: center everything on defective skull centroid
        if self.center_on_defective:
            center = defective_data.pos.mean(dim=0, keepdim=True)
            complete_data.pos = complete_data.pos - center
            defective_data.pos = defective_data.pos - center
            if implant_data is not None:
                implant_data.pos = implant_data.pos - center

        defect_type = sample_info["defect_type"]

        complete_data.defect_type = defect_type
        defective_data.defect_type = defect_type
        if implant_data is not None:
            implant_data.defect_type = defect_type

        out = {
            "complete": complete_data,
            "defective": defective_data,
            "sample_id": sample_info["sample_id"],
            "defect_type": defect_type,
        }
        if implant_data is not None:
            out["implant"] = implant_data

        return out
