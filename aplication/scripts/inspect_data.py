# inspect_data.py
import torch
import vedo
from pathlib import Path

def show_sample_skull():
    """Ukážme si prvú lebku z nášho datasetu"""
    
    # Načítajme prvý súbor
    data_path = Path.home() / "implant_generation/processed/downsampled/training_set/defective_skull/000.pt"
    data = torch.load(data_path, weights_only=False)
    
    print("=== INŠPEKCIA DÁT ===")
    print(f"Počet vrcholov: {data.pos.shape[0]}")
    print(f"Počet hrán: {data.edge_index.shape[1]}")
    print(f"Tvar vrcholov: {data.pos.shape}")  # [počet_vrcholov, 3]
    print(f"Tvar hrán: {data.edge_index.shape}")  # [2, počet_hran]
    
    # Vizuálna ukážka
    mesh = vedo.Mesh([data.pos.numpy(), data.edge_index.t().numpy()])
    vedo.show(mesh, title="Naša defektná lebka")

if __name__ == "__main__":
    show_sample_skull()