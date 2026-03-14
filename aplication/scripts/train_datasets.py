# train_simple_gnn_combined_AGGRESSIVE.py - FIXED SHAPE ISSUE
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys
import time
from datetime import datetime
from torch.utils.data import ConcatDataset, random_split
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import CyclicLR

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from models.simple_gnn import SimpleGNN
from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset

def train_aggressive():
    print("=== AGGRESSIVE TRAINING - FIXED SHAPE ISSUE ===")
    
    device = torch.device('cuda')
    print(f"🚀 Using: {torch.cuda.get_device_name(0)}")
    
    data_path = project_root / "processed" / "downsampled"

    training_set = TrainingSet(data_path, normalize=True)
    skullbreak_set = SkullBreakDataset(data_path, normalize=True, stats=training_set.stats)

    combined_dataset = ConcatDataset([training_set, skullbreak_set])
    
    # Train/test split
    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(combined_dataset))
    test_size = len(combined_dataset) - train_size
    train_dataset, test_dataset = random_split(combined_dataset, [train_size, test_size], generator=generator)
    
    print(f"📊 Dataset: {len(train_dataset)} train, {len(test_dataset)} test")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # ===== FIX: Use LARGER max_vertices to handle all samples =====
    # The error shows: 50100 vs 50169 - we need bigger buffer!
    model = SimpleGNN(max_vertices=51000).to(device)  # Increased buffer
    print(f"📊 Model max_vertices: {model.max_vertices}")
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Try to load compatible checkpoint
    checkpoint_path = project_root / "outputs" / "checkpoints" / "best_combined_model.pt"
    previous_best = float('inf')
    
    if checkpoint_path.exists():
        print(f"📂 Attempting to load checkpoint...")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        previous_best = checkpoint.get('test_loss', float('inf'))
        
        # Try to load weights (might fail due to size mismatch, that's OK)
        try:
            # Create temporary model with checkpoint architecture to extract weights
            checkpoint_max_vertices = checkpoint.get('max_vertices', 50100)
            temp_model = SimpleGNN(max_vertices=checkpoint_max_vertices).to(device)
            temp_model.load_state_dict(checkpoint['model_state_dict'])
            
            # Copy compatible weights (excluding the final layer)
            model_state = model.state_dict()
            temp_state = temp_model.state_dict()
            
            # Copy all weights except the final decoder layer (which has size issues)
            for key in model_state:
                if key in temp_state and model_state[key].shape == temp_state[key].shape:
                    model_state[key] = temp_state[key]
                    print(f"✅ Loaded weights for: {key}")
                elif 'decoder_fc.4' in key:  # Skip the final layer
                    print(f"⚠️  Skipped final layer: {key} (size mismatch)")
                else:
                    print(f"⚠️  Skipped: {key} (shape mismatch)")
            
            model.load_state_dict(model_state)
            print("✅ Partially loaded checkpoint weights!")
            
        except Exception as e:
            print(f"⚠️  Could not load checkpoint: {e}")
            print("🚀 Starting with fresh weights")
    else:
        print("🚀 No checkpoint found, starting fresh")
    
    print(f"📊 Previous best loss: {previous_best:.6f}")
    
    # ===== AGGRESSIVE OPTIMIZATION =====
    optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-5)
    scheduler = CyclicLR(optimizer, base_lr=0.001, max_lr=0.02, 
                        step_size_up=500, cycle_momentum=False)
    
    criterion = nn.MSELoss()
    
    # Training
    num_epochs = 150
    best_test_loss = previous_best
    patience = 25
    no_improvement_count = 0
    
    print("🎯 Starting AGGRESSIVE training...")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # === TRAINING ===
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            defective_data = batch['defective'][0].to(device)
            complete_data = batch['complete'][0].to(device)
            
            defective_data.batch = torch.zeros(defective_data.pos.size(0), dtype=torch.long, device=device)
            target_vertices = complete_data.pos.size(0)
            
            # ===== CRITICAL FIX: Verify shapes before forward pass =====
            if target_vertices > model.max_vertices:
                print(f"❌ SKIPPING: Target vertices {target_vertices} > max {model.max_vertices}")
                continue
            
            predicted = model(defective_data, target_vertices=target_vertices)
            
            # ===== SHAPE VERIFICATION =====
            if predicted.shape != complete_data.pos.shape:
                print(f"❌ SHAPE MISMATCH: Predicted {predicted.shape} vs Target {complete_data.pos.shape}")
                print(f"   Target vertices: {target_vertices}, Max vertices: {model.max_vertices}")
                continue
            
            loss = criterion(predicted, complete_data.pos)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            if batch_idx % 50 == 0:
                defect_type = batch.get('defect_type', ['unknown'])[0]
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Batch {batch_idx}, Verts: {target_vertices}, Loss: {loss.item():.6f}")
        
        if train_batches == 0:
            print("❌ No batches processed this epoch - check vertex sizes!")
            continue
            
        avg_train_loss = train_loss / train_batches
        
        # === TESTING ===
        model.eval()
        test_loss = 0.0
        test_batches = 0
        
        with torch.no_grad():
            for batch in test_loader:
                defective_data = batch['defective'][0].to(device)
                complete_data = batch['complete'][0].to(device)
                
                defective_data.batch = torch.zeros(defective_data.pos.size(0), dtype=torch.long, device=device)
                target_vertices = complete_data.pos.size(0)
                
                # Skip if too large
                if target_vertices > model.max_vertices:
                    continue
                
                predicted = model(defective_data, target_vertices=target_vertices)
                
                # Verify shape match
                if predicted.shape == complete_data.pos.shape:
                    loss = criterion(predicted, complete_data.pos)
                    test_loss += loss.item()
                    test_batches += 1
        
        if test_batches == 0:
            print("❌ No test batches processed - check vertex sizes!")
            continue
            
        avg_test_loss = test_loss / test_batches
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - start_time
        
        print(f"📍 Epoch {epoch+1:03d} | Time: {epoch_time:.1f}s")
        print(f"   Train: {avg_train_loss:.6f} | Test: {avg_test_loss:.6f} | LR: {current_lr:.2e}")
        
        # Save ANY improvement
        if avg_test_loss < best_test_loss:
            improvement = best_test_loss - avg_test_loss
            best_test_loss = avg_test_loss
            no_improvement_count = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'test_loss': avg_test_loss,
                'max_vertices': model.max_vertices,
                'lr': current_lr,
                'architecture': 'simple_gnn_aggressive',
                'run_id': datetime.now().strftime("%Y%m%d_%H%M%S"),
                'timestamp': datetime.now().isoformat()
            }
            
            aggressive_path = project_root / "outputs" / "checkpoints" / "best_aggressive_model.pt"
            torch.save(checkpoint, aggressive_path)
            
            print(f"💥 IMPROVEMENT! +{improvement:.6f}, New best: {best_test_loss:.6f}")
        else:
            no_improvement_count += 1
            print(f"⏳ No improvement: {no_improvement_count}/{patience}")
        
        if no_improvement_count >= patience:
            print(f"🛑 Early stopping - no improvement for {patience} epochs")
            break
    
    improvement = previous_best - best_test_loss
    print(f"✅ Training completed!")
    print(f"📊 Started: {previous_best:.6f} -> Finished: {best_test_loss:.6f}")
    if improvement > 0:
        print(f"🎉 SUCCESS! Improved by: {improvement:.6f}")
    else:
        print(f"⚠️  No improvement - consider architectural changes")

if __name__ == "__main__":
    train_aggressive()