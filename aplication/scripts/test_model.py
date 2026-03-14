# test_model.py
import torch
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.simple_gnn import SimpleGNN
from data.training_set import TrainingSet
from torch_geometric.loader import DataLoader

def test_model():
    print("=== TESTING GNN MODEL ===")
    
    # Create model
    model = SimpleGNN()
    print(f"✅ Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Load one sample to test
    data_path = project_root / "processed" / "downsampled"
    dataset = TrainingSet(data_path)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    # Test forward pass
    for i, batch in enumerate(dataloader):
        if i >= 1:  # Just test one sample
            break
            
        defective_data = batch['defective'][0]
        print(f"📊 Input shape: {defective_data.pos.shape}")
        
        # Forward pass
        with torch.no_grad():
            predicted_displacements = model(defective_data)
            
        print(f"📊 Output shape: {predicted_displacements.shape}")
        print(f"📊 Displacement range: {predicted_displacements.min():.3f} to {predicted_displacements.max():.3f}")
        
        # Calculate reconstructed skull
        reconstructed_skull = defective_data.pos + predicted_displacements
        print(f"📊 Reconstructed shape: {reconstructed_skull.shape}")
        
        print("✅ Model forward pass works!")

if __name__ == "__main__":
    test_model()