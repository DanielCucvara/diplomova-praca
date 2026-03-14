# src/data/completion_dataset.py
import torch
from torch_geometric.data import Dataset
from pathlib import Path


class CompletionDataset(Dataset):
    """
    Generic dataset for full-skull completion:
    defective_skull -> complete_skull

    Can be used for either:
    - training_set/
    - skullbreak/A
    """

    def __init__(
        self,
        root_dir,
        dataset_type="training_set",
        defect_types=None,
        normalize=True,
        stats=None,
        center_on_defective=False,
    ):
        """
        dataset_type: "training_set" or "skullbreak"
        defect_types: list of subtypes (SkullBreak only)
        """
        self.root = Path(root_dir)
        self.dataset_type = dataset_type
        self.normalize = normalize
        self.center_on_defective = center_on_defective

        if dataset_type == "training_set":
            self._load_training_set()

        elif dataset_type == "skullbreak":
            self.defect_types = defect_types or [
                "bilateral",
                "frontoorbital",
                "parietotemporal",
                "random_1",
                "random_2",
            ]
            self._load_skullbreak_set()

        else:
            raise ValueError("dataset_type must be 'training_set' or 'skullbreak'")

        # Handle normalization stats (shared with TrainingSet)
        if stats is not None:
            self.stats = stats
        elif normalize:
            self.stats = self._calculate_normalization_stats()
        else:
            self.stats = None

    # ---------------------------------------------------------
    # TRAINING_SET version
    # ---------------------------------------------------------
    def _load_training_set(self):
        root = self.root / "training_set"

        self.complete_files = sorted(list((root / "complete_skull").glob("*.pt")))
        self.defective_files = sorted(list((root / "defective_skull").glob("*.pt")))

        assert len(self.complete_files) == len(self.defective_files)
        self.samples = [
            {
                "sample_id": f.stem,
                "complete_path": f,
                "defective_path": self.root / "training_set" / "defective_skull" / f"{f.stem}.pt",
                "defect_type": "none",
            }
            for f in self.complete_files
        ]

    # ---------------------------------------------------------
    # SKULLBREAK version
    # ---------------------------------------------------------
    def _load_skullbreak_set(self):
        root = self.root / "skullbreak"

        complete_files = sorted(list((root / "complete_skull").glob("*.pt")))

        samples = []
        for cfile in complete_files:
            sid = cfile.stem
            for dt in self.defect_types:
                dfile = root / "defective_skull" / dt / f"{sid}.pt"
                if dfile.exists():
                    samples.append(
                        {
                            "sample_id": sid,
                            "complete_path": cfile,
                            "defective_path": dfile,
                            "defect_type": dt,
                        }
                    )

        self.samples = samples

    # ---------------------------------------------------------
    # Normalization
    # ---------------------------------------------------------
    def _calculate_normalization_stats(self, num_samples=20):
        print("📈 CompletionDataset: calculating normalization stats...")
        pts = []
        for i in range(min(num_samples, len(self.samples))):
            data = torch.load(self.samples[i]["complete_path"], weights_only=False)
            pts.append(data.pos)

        pts = torch.cat(pts, dim=0)
        mean = pts.mean(dim=0)
        std = pts.std(dim=0)
        std = torch.where(std == 0, torch.ones_like(std), std)

        return {"mean": mean, "std": std}

    def _normalize(self, data):
        if self.stats is None:
            return data
        data.pos = (data.pos - self.stats["mean"]) / self.stats["std"]
        return data

    # ---------------------------------------------------------
    # PyTorch Dataset API
    # ---------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        comp = torch.load(sample["complete_path"], weights_only=False)
        defe = torch.load(sample["defective_path"], weights_only=False)

        if self.normalize:
            comp = self._normalize(comp)
            defe = self._normalize(defe)

        if self.center_on_defective:
            center = defe.pos.mean(dim=0, keepdim=True)
            comp.pos -= center
            defe.pos -= center

        # Always provide defect_type
        comp.defect_type = sample["defect_type"]
        defe.defect_type = sample["defect_type"]

        return {
            "complete": comp,
            "defective": defe,
            "sample_id": sample["sample_id"],
            "defect_type": sample["defect_type"],
        }
