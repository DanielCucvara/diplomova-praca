# test_training_set.py
import sys
from pathlib import Path
from torch_geometric.loader import DataLoader

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet

def test_training_set():
    print("=== TESTING TRAINING SET ===")
    
    data_path = project_root / "processed" / "downsampled"
    dataset = TrainingSet(data_path)
    
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    for i, batch in enumerate(dataloader):
        print(f"Batch {i+1}: {batch['sample_id']}")
        if i == 1: break

if __name__ == "__main__":
    test_training_set()