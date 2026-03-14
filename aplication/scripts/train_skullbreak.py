# train_skullbreak.py - FIXED WITH CORRECT MAX VERTICES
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
from data.skullbreak_dataset import SkullBreakDataset
from torch_geometric.loader import DataLoader

def train_skullbreak():
    print("=== TRAINING ON SKULLBREAK DATASET ===")
    
    device = torch.device('cuda')
    print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    
    # Use larger max_vertices for SkullBreak - UPDATE THIS NUMBER!
    model = SimpleGNN(max_vertices=50293).to(device)  # ⬅️ UPDATE BASED ON find_skullbreak_max.py OUTPUT
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # SKULLBREAK DATASET
    data_path = project_root / "processed" / "downsampled"
    dataset = SkullBreakDataset(data_path, normalize=True)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    print(f"🎯 Training on {len(dataset)} samples (5.7x more data!)")
    
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()
    
    num_epochs = 100
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        start_time = time.time()
        
        for batch_idx, batch in enumerate(dataloader):
            defective_data = batch['defective'][0].to(device)
            complete_data = batch['complete'][0].to(device)
            
            defective_data.batch = torch.zeros(defective_data.pos.size(0), dtype=torch.long, device=device)
            target_vertices = complete_data.pos.size(0)  # ✅ This is critical!
            
            # Forward pass with target_vertices parameter
            predicted_complete = model(defective_data, target_vertices=target_vertices)
            loss = criterion(predicted_complete, complete_data.pos)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 20 == 0:
                print(f"  Sample {batch_idx}, Defect: {batch['defect_type'][0]}, Vertices: {target_vertices}, Loss: {loss.item():.6f}")
        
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
                'dataset': 'skullbreak',
                'run_id': run_id,
                'timestamp': datetime.now().isoformat()
            }
            
            current_best_path = project_root / "outputs" / "checkpoints" / "best_skullbreak_model.pt"
            current_best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, current_best_path)
            
            print(f"💾 SKULLBREAK BEST model saved (loss: {best_loss:.6f})")
    
    print(f"✅ SkullBreak training completed! Best loss: {best_loss:.6f}")

if __name__ == "__main__":
    train_skullbreak()