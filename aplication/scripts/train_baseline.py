# train_baseline.py - WITH NORMALIZATION
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys
import time
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.simple_gnn import SimpleGNN
from data.training_set import TrainingSet
from torch_geometric.loader import DataLoader

def train_model():
    print("=== GNN TRAINING WITH NORMALIZATION ===")
    
    # Setup
    device = torch.device('cuda')
    print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    
    # Model with correct maximum
    model = SimpleGNN(max_vertices=50100).to(device)
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Data WITH NORMALIZATION
    data_path = project_root / "processed" / "downsampled"
    dataset = TrainingSet(data_path, normalize=True)  # ENABLED NORMALIZATION
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training
    num_epochs = 50
    best_loss = float('inf')
    
    print("🎯 Starting training with normalized data...")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        start_time = time.time()
        
        for batch_idx, batch in enumerate(dataloader):
            # Get single sample
            defective_data = batch['defective'][0].to(device)
            complete_data = batch['complete'][0].to(device)
            
            # Add batch dimension
            defective_data.batch = torch.zeros(defective_data.pos.size(0), dtype=torch.long, device=device)
            
            # Get target vertex count for this specific sample
            target_vertices = complete_data.pos.size(0)
            
            # Forward pass - predict exactly the right number of vertices
            predicted_complete = model(defective_data, target_vertices=target_vertices)
            
            # Loss - now with normalized data, should be much smaller!
            loss = criterion(predicted_complete, complete_data.pos)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 10 == 0:
                print(f"  Sample {batch_idx}, Vertices: {target_vertices}, Loss: {loss.item():.6f}")
        
        # Epoch statistics
        epoch_time = time.time() - start_time
        avg_loss = epoch_loss / num_batches
        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"📍 Epoch {epoch+1:03d}/{num_epochs} | Loss: {avg_loss:.6f} | LR: {current_lr:.2e} | Time: {epoch_time:.1f}s")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'normalization_stats': dataset.stats if hasattr(dataset, 'stats') else None,
                'run_id': run_id,
                'timestamp': datetime.now().isoformat()
            }
            
            # Save as current best (always overwrites)
            current_best_path = project_root / "outputs" / "checkpoints" / "best_model.pt"
            current_best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, current_best_path)
            
            # Save historical version (never overwritten)
            historical_dir = project_root / "outputs" / "checkpoints" / "historical"
            historical_dir.mkdir(parents=True, exist_ok=True)
            historical_path = historical_dir / f"best_model_{run_id}.pt"
            torch.save(checkpoint, historical_path)
            
            print(f"💾 BEST model saved (loss: {best_loss:.6f}, run: {run_id})")
    
    print(f"✅ Training completed! Best loss: {best_loss:.6f}")

if __name__ == "__main__":
    train_model()