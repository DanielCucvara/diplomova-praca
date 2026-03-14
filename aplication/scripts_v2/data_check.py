import torch
from pathlib import Path

root = Path("/home/marekr/implant_generation/processed/downsampled")

def check(path):
    d = torch.load(path, map_location='cpu')
    print("\n=== ", path, "===")
    print("min:", d.pos.min(dim=0).values)
    print("max:", d.pos.max(dim=0).values)
    print("mean:", d.pos.mean(dim=0))

check(root / "training_set" / "complete_skull" / "000.pt")
check(root / "training_set" / "defective_skull" / "000.pt")
check(root / "training_set" / "implant" / "000.pt")