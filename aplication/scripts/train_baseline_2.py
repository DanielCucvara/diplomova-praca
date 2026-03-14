# continue_training.py
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys
import time
import json
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.simple_gnn import SimpleGNN
from data.training_set import TrainingSet
from torch_geometric.loader import DataLoader

def continue_training():
    print("=== CONTINUING TRAINING FROM BEST MODEL ===")
    
    device = torch.device('cuda')
    print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    
    # Load the best model from previous training
    checkpoint_path = project_root / "outputs" / "checkpoints" / "best_model.pt"
    print(f"📂 Loading model from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    
    # Create model and load previous weights
    model = SimpleGNN(max_vertices=50100).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Continue from previous best loss
    previous_best_loss = checkpoint['loss']
    start_epoch = checkpoint.get('epoch', 0) + 1
    
    print(f"🔄 Continuing from epoch {start_epoch}")
    print(f"📊 Previous best loss: {previous_best_loss:.6f}")
    
    # Data (with same normalization)
    data_path = project_root / "processed" / "downsampled"
    dataset = TrainingSet(data_path, normalize=True)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    # Optimizer with SMALLER learning rate for fine-tuning
    optimizer = optim.Adam(model.parameters(), lr=0.005)  # 10x smaller
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.3, min_lr=1e-5)
    
    # Load previous optimizer state if available
    if 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("✅ Loaded previous optimizer state")
    
    criterion = nn.MSELoss()
    
    # Training - continue for more epochs
    additional_epochs = 100  # Train 100 more epochs
    best_loss = previous_best_loss
    train_losses = checkpoint.get('train_losses', [])
    
    print(f"🎯 Training for {additional_epochs} additional epochs")
    
    for epoch in range(additional_epochs):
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
            target_vertices = complete_data.pos.size(0)
            
            # Forward pass
            predicted_complete = model(defective_data, target_vertices=target_vertices)
            loss = criterion(predicted_complete, complete_data.pos)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 20 == 0:  # Print less frequently
                print(f"  Sample {batch_idx}, Loss: {loss.item():.6f}")
        
        # Epoch statistics
        epoch_time = time.time() - start_time
        avg_loss = epoch_loss / num_batches
        train_losses.append(avg_loss)
        
        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        total_epoch = start_epoch + epoch
        print(f"📍 Epoch {total_epoch:03d} | Loss: {avg_loss:.6f} | LR: {current_lr:.2e} | Time: {epoch_time:.1f}s")
        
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
    
    improvement = previous_best_loss - best_loss
    print(f"✅ Training completed!")
    print(f"📈 Started from: {previous_best_loss:.6f}")
    print(f"📈 Finished at:  {best_loss:.6f}")
    print(f"📈 Improvement:  {improvement:.6f} ({improvement/previous_best_loss*100:.1f}%)")

if __name__ == "__main__":
    continue_training()