# find_max_vertices.py
import torch
from pathlib import Path

def find_max_vertices():
    project_root = Path.home() / "implant_generation"
    data_path = project_root / "processed" / "downsampled" / "training_set"
    
    max_vertices = 0
    vertex_counts = []
    
    # Check complete skulls
    complete_files = list((data_path / "complete_skull").glob("*.pt"))
    
    for file in complete_files:
        data = torch.load(file, weights_only=False)
        vertex_count = data.pos.shape[0]
        vertex_counts.append(vertex_count)
        max_vertices = max(max_vertices, vertex_count)
        
        if vertex_count > 50000:
            print(f"⚠️  {file.name}: {vertex_count} vertices")
    
    print(f"📊 Total samples: {len(vertex_counts)}")
    print(f"📊 Min vertices: {min(vertex_counts)}")
    print(f"📊 Max vertices: {max_vertices}")
    print(f"📊 Average vertices: {sum(vertex_counts) / len(vertex_counts):.0f}")
    
    return max_vertices

if __name__ == "__main__":
    max_v = find_max_vertices()
    print(f"🎯 Use max_vertices={max_v} in the model")