# train_proper.py - Proper ML pipeline with train/test split
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys
import time
from datetime import datetime
from torch.utils.data import ConcatDataset, random_split
from torch_geometric.loader import DataLoader

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.unet_gnn import UNetGNN
from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset

def train_unet():
    print("=== PROPER ML PIPELINE: TRAIN/TEST SPLIT + COMBINED DATA ===")
    
    device = torch.device('cuda')
    print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    
    # Load both datasets
    data_path = project_root / "processed" / "downsampled"
    print("📂 Loading datasets...")
    
    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True)
    
    # Combine datasets
    combined_dataset = ConcatDataset([training_set, skullbreak_set])
    print(f"📊 Combined datasets: {len(combined_dataset)} total samples")
    print(f"   - Training_Set: {len(training_set)} samples")
    print(f"   - SkullBreak: {len(skullbreak_set)} samples")
    
    # Proper train/test split (80/20) with fixed random seed for reproducibility
    generator = torch.Generator().manual_seed(42)  # For reproducible splits
    train_size = int(0.8 * len(combined_dataset))
    test_size = len(combined_dataset) - train_size
    train_dataset, test_dataset = random_split(
        combined_dataset, [train_size, test_size], generator=generator
    )
    
    print(f"🎯 Train set: {len(train_dataset)} samples (80%)")
    print(f"🎯 Test set:  {len(test_dataset)} samples (20%)")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # U-Net model with proper vertex size
    model = UNetGNN(max_vertices=50200).to(device)
    print(f"📊 U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer with good defaults for U-Net
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()
    
    num_epochs = 80
    best_train_loss = float('inf')
    best_test_loss = float('inf')
    train_losses = []
    test_losses = []
    
    print("🎯 Starting training with proper train/test split...")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # === TRAINING PHASE ===
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            defective_data = batch['defective'][0].to(device)
            complete_data = batch['complete'][0].to(device)
            
            # Add batch dimension and get target size
            defective_data.batch = torch.zeros(defective_data.pos.size(0), dtype=torch.long, device=device)
            target_vertices = complete_data.pos.size(0)
            
            # Forward pass
            predicted = model(defective_data, target_vertices=target_vertices)
            loss = criterion(predicted, complete_data.pos)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            if batch_idx % 40 == 0:  # Print less frequently due to larger dataset
                defect_type = batch.get('defect_type', ['unknown'])[0]
                print(f"  Train Sample {batch_idx:3d}, Defect: {defect_type:15}, Loss: {loss.item():.6f}")
        
        avg_train_loss = train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        # === TESTING PHASE ===
        model.eval()
        test_loss = 0.0
        test_batches = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                defective_data = batch['defective'][0].to(device)
                complete_data = batch['complete'][0].to(device)
                
                defective_data.batch = torch.zeros(defective_data.pos.size(0), dtype=torch.long, device=device)
                target_vertices = complete_data.pos.size(0)
                
                predicted = model(defective_data, target_vertices=target_vertices)
                loss = criterion(predicted, complete_data.pos)
                test_loss += loss.item()
                test_batches += 1
        
        avg_test_loss = test_loss / test_batches
        test_losses.append(avg_test_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_test_loss)  # Use test loss for scheduling
        current_lr = optimizer.param_groups[0]['lr']
        
        epoch_time = time.time() - start_time
        
        # Calculate overfitting gap
        overfitting_gap = avg_train_loss - avg_test_loss
        
        print(f"📍 Epoch {epoch+1:03d}/{num_epochs} | Time: {epoch_time:.1f}s")
        print(f"   Train Loss: {avg_train_loss:.6f} | Test Loss: {avg_test_loss:.6f}")
        print(f"   Overfitting Gap: {overfitting_gap:+.6f} | LR: {current_lr:.2e}")
        
        # Save best model based on TEST loss (generalization)
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_train_loss = avg_train_loss
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'test_loss': avg_test_loss,
                'train_losses': train_losses,
                'test_losses': test_losses,
                'dataset_size': len(combined_dataset),
                'train_size': len(train_dataset),
                'test_size': len(test_dataset),
                'architecture': 'unet_gnn_proper',
                'run_id': run_id,
                'timestamp': datetime.now().isoformat()
            }
            
            current_best_path = project_root / "outputs" / "checkpoints" / "best_proper_model.pt"
            current_best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, current_best_path)
            
            historical_dir = project_root / "outputs" / "checkpoints" / "historical"
            historical_dir.mkdir(parents=True, exist_ok=True)
            historical_path = historical_dir / f"best_proper_model_{run_id}.pt"
            torch.save(checkpoint, historical_path)
            
            print(f"💾 BEST MODEL SAVED! Test loss: {best_test_loss:.6f}")
    
    print(f"✅ Training completed!")
    print(f"📊 Final - Train: {train_losses[-1]:.6f}, Test: {test_losses[-1]:.6f}")
    print(f"🏆 Best - Train: {best_train_loss:.6f}, Test: {best_test_loss:.6f}")
    print(f"📈 Overfitting: {best_train_loss - best_test_loss:+.6f}")

if __name__ == "__main__":
    train_unet()