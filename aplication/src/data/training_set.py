# src/data/training_set.py
import torch
from torch_geometric.data import Dataset
from pathlib import Path


class TrainingSet(Dataset):
    def __init__(
        self,
        root_dir,
        transform=None,
        normalize=True,
        stats=None,
        center_on_defective=False,
    ):
        """
        Training Set - flat structure WITH NORMALIZATION

        Structure:
        training_set/
        ├── complete_skull/000.pt, 001.pt...
        ├── defective_skull/000.pt, 001.pt...
        └── implant/000.pt, 001.pt...
        """
        self.root_path = Path(root_dir) / "training_set"
        self.transform = transform
        self.normalize = normalize
        self.center_on_defective = center_on_defective

        print(f"🔍 Loading data from: {self.root_path}")

        # Load file paths
        self.complete_files = sorted(
            list((self.root_path / "complete_skull").glob("*.pt"))
        )
        self.defective_files = sorted(
            list((self.root_path / "defective_skull").glob("*.pt"))
        )
        self.implant_files = sorted(
            list((self.root_path / "implant").glob("*.pt"))
        )

        self._verify_pairing()

        # Normalization stats: either provided or computed
        if stats is not None:
            self.stats = stats
            print("📊 TrainingSet Normalization - Using provided stats")
            print(f"   Mean: {self.stats['mean']}")
            print(f"   Std:  {self.stats['std']}")
        elif self.normalize:
            self.stats = self._calculate_normalization_stats()
            print(f"📊 Normalization - Mean: {self.stats['mean']}")
            print(f"📊 Normalization - Std:  {self.stats['std']}")
        else:
            self.stats = None

    def _calculate_normalization_stats(self, num_samples=10):
        """Calculate mean and std from sample of complete skulls."""
        print("📈 Calculating normalization statistics (TrainingSet)...")
        all_positions = []

        for i in range(min(num_samples, len(self.complete_files))):
            data = torch.load(self.complete_files[i], weights_only=False)
            all_positions.append(data.pos)

        all_positions = torch.cat(all_positions, dim=0)
        stats = {
            "mean": all_positions.mean(dim=0),
            "std": all_positions.std(dim=0),
        }

        # Avoid division by zero
        stats["std"] = torch.where(
            stats["std"] == 0, torch.ones_like(stats["std"]), stats["std"]
        )
        return stats

    def _normalize_data(self, data):
        """Normalize vertex coordinates."""
        if self.normalize and self.stats is not None:
            data.pos = (data.pos - self.stats["mean"]) / self.stats["std"]
        return data

    def _verify_pairing(self):
        """Verify that all samples are properly paired."""
        complete_ids = {f.stem for f in self.complete_files}
        defective_ids = {f.stem for f in self.defective_files}
        implant_ids = {f.stem for f in self.implant_files}

        assert complete_ids == defective_ids == implant_ids
        print(f"✅ Perfect pairing: {len(complete_ids)} matched samples")

    def __len__(self):
        return len(self.complete_files)

    def __getitem__(self, idx):
        # Load all three data types for one sample
        complete_data = torch.load(self.complete_files[idx], weights_only=False)
        defective_data = torch.load(self.defective_files[idx], weights_only=False)
        implant_data = torch.load(self.implant_files[idx], weights_only=False)

        # Normalize all data
        if self.normalize:
            complete_data = self._normalize_data(complete_data)
            defective_data = self._normalize_data(defective_data)
            implant_data = self._normalize_data(implant_data)

        # Optional: center everything on defective skull centroid
        if self.center_on_defective:
            center = defective_data.pos.mean(dim=0, keepdim=True)
            complete_data.pos = complete_data.pos - center
            defective_data.pos = defective_data.pos - center
            implant_data.pos = implant_data.pos - center

        # 🔹 Ensure every Data object has defect_type attribute
        if not hasattr(complete_data, "defect_type"):
            complete_data.defect_type = "none"
        if not hasattr(defective_data, "defect_type"):
            defective_data.defect_type = "none"
        if not hasattr(implant_data, "defect_type"):
            implant_data.defect_type = "none"

        sample = {
            "complete": complete_data,
            "defective": defective_data,
            "implant": implant_data,
            "sample_id": self.complete_files[idx].stem,
            # Dict-level key to keep PyG DataLoader happy
            "defect_type": "none",
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

