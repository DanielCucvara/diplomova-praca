import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

class ImplantResGNN(nn.Module):

    def __init__(self, input_dim=3, hidden_dim=128, out_points=15000, dropout_p=0.3):
        super().__init__()
        self.out_points = out_points
        self.hidden_dim = hidden_dim
        self.dropout_p = dropout_p

        # Encoder
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim * 2)
        self.conv3 = GCNConv(hidden_dim * 2, hidden_dim * 4)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.bn3 = nn.BatchNorm1d(hidden_dim * 4)

        # Graph-level embedding
        self.graph_fc = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(hidden_dim * 4, hidden_dim * 8),
            nn.ReLU(),
        )

        # Decoder: latent -> out_points * 3
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 8, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_p),

            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_p),

            nn.Linear(hidden_dim * 2, out_points * 3),
        )

    def forward(self, data, target_points=None):
        x, edge_index, batch = data.pos, data.edge_index, data.batch

        # Encoder
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        # Global pooling
        x = global_mean_pool(x, batch)  # [B, hidden_dim*4]

        # Latent
        x = self.graph_fc(x)  # [B, hidden_dim*8]

        # Decode to point cloud
        flat = self.decoder(x)              # [B, out_points * 3]
        pts = flat.view(-1, self.out_points, 3)  # [B, out_points, 3]

        # Optional trimming
        if target_points is not None and target_points < self.out_points:
            pts = pts[:, :target_points, :]

        return pts