# unet_gnn.py - FIXED DYNAMIC SIZING
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data

class UNetGNN(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, max_vertices=50300):
        """
        U-Net Style GNN - FIXED for dynamic vertex counts
        """
        super(UNetGNN, self).__init__()
        
        self.max_vertices = max_vertices
        self.hidden_dim = hidden_dim
        
        # ===== ENCODER =====
        self.enc_conv1 = GCNConv(input_dim, hidden_dim)
        self.enc_conv2 = GCNConv(hidden_dim, hidden_dim * 2)
        self.enc_conv3 = GCNConv(hidden_dim * 2, hidden_dim * 4)
        
        # ===== BOTTLENECK =====
        self.bottleneck_conv = GCNConv(hidden_dim * 4, hidden_dim * 8)
        
        # ===== DECODER ===== (with skip connections)
        self.dec_conv1 = GCNConv(hidden_dim * 8 + hidden_dim * 4, hidden_dim * 4)
        self.dec_conv2 = GCNConv(hidden_dim * 4 + hidden_dim * 2, hidden_dim * 2)  
        self.dec_conv3 = GCNConv(hidden_dim * 2 + hidden_dim, hidden_dim)
        
        # ===== GRAPH-LEVEL PREDICTION ===== 
        self.graph_fc = nn.Linear(hidden_dim * 8, hidden_dim * 16)
        self.decoder_fc = nn.Sequential(
            nn.Linear(hidden_dim * 16, hidden_dim * 8),
            nn.ReLU(),
            nn.Linear(hidden_dim * 8, hidden_dim * 4),
            nn.ReLU(), 
            nn.Linear(hidden_dim * 4, max_vertices * 3)  # Maximum possible
        )
        
        # Batch normalization
        self.enc_bn1 = nn.BatchNorm1d(hidden_dim)
        self.enc_bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.enc_bn3 = nn.BatchNorm1d(hidden_dim * 4)
        self.bottleneck_bn = nn.BatchNorm1d(hidden_dim * 8)
        self.dec_bn1 = nn.BatchNorm1d(hidden_dim * 4)
        self.dec_bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.dec_bn3 = nn.BatchNorm1d(hidden_dim)
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, data, target_vertices=None):
        """
        Forward pass - FIXED: Handles dynamic vertex counts properly
        """
        x, edge_index, batch = data.pos, data.edge_index, data.batch
        
        # ===== ENCODER =====
        x1 = F.relu(self.enc_bn1(self.enc_conv1(x, edge_index)))
        x1 = self.dropout(x1)
        
        x2 = F.relu(self.enc_bn2(self.enc_conv2(x1, edge_index)))
        x2 = self.dropout(x2)
        
        x3 = F.relu(self.enc_bn3(self.enc_conv3(x2, edge_index)))
        x3 = self.dropout(x3)
        
        # ===== BOTTLENECK =====
        z = F.relu(self.bottleneck_bn(self.bottleneck_conv(x3, edge_index)))
        
        # ===== DECODER ===== (with skip connections)
        d1 = torch.cat([z, x3], dim=1)
        d1 = F.relu(self.dec_bn1(self.dec_conv1(d1, edge_index)))
        d1 = self.dropout(d1)
        
        d2 = torch.cat([d1, x2], dim=1)
        d2 = F.relu(self.dec_bn2(self.dec_conv2(d2, edge_index)))
        d2 = self.dropout(d2)
        
        d3 = torch.cat([d2, x1], dim=1)
        d3 = F.relu(self.dec_bn3(self.dec_conv3(d3, edge_index)))
        
        # ===== GRAPH-LEVEL COMPLETE SKULL GENERATION =====
        global_feat = global_mean_pool(z, batch)
        global_feat = F.relu(self.graph_fc(global_feat))
        
        # Decode to maximum vertices
        complete_flat = self.decoder_fc(global_feat)
        complete_skull = complete_flat.view(-1, self.max_vertices, 3)
        
        # ===== CRITICAL FIX: Trim to exact target size =====
        if target_vertices is not None:
            complete_skull = complete_skull[:, :target_vertices, :]
        else:
            # If no target provided, use input size (shouldn't happen in training)
            complete_skull = complete_skull[:, :data.pos.size(0), :]
        
        return complete_skull.squeeze()