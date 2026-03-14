# src/models/graph_deform_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class CoarseCompletionNet(nn.Module):
    """
    PointNet-style encoder-decoder that predicts a fixed number of coarse points
    for the completed skull from the defective skull point cloud.
    """

    def __init__(self, num_coarse: int = 4096, feat_dim: int = 256):
        super().__init__()
        self.num_coarse = num_coarse
        self.feat_dim = feat_dim

        # Shared MLP on points: 3 -> 64 -> 128 -> feat_dim
        self.fc1 = nn.Linear(3, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.fc2 = nn.Linear(64, 128)
        self.bn2 = nn.BatchNorm1d(128)

        self.fc3 = nn.Linear(128, feat_dim)
        self.bn3 = nn.BatchNorm1d(feat_dim)

        # Global feature -> coarse points
        self.fc_out = nn.Linear(feat_dim, num_coarse * 3)

    def forward(self, defective_data):
        """
        defective_data: PyG Data with .pos [N, 3]
        returns: [1, num_coarse, 3]
        """
        x = defective_data.pos  # [N, 3]

        # Shared MLP
        x = F.relu(self.bn1(self.fc1(x)))      # [N, 64]
        x = F.relu(self.bn2(self.fc2(x)))      # [N, 128]
        x = F.relu(self.bn3(self.fc3(x)))      # [N, feat_dim]

        # Global max pooling over points -> [1, feat_dim]
        global_feat, _ = torch.max(x, dim=0, keepdim=True)

        # Decode to coarse point cloud
        out = self.fc_out(global_feat)  # [1, num_coarse*3]
        out = out.view(1, self.num_coarse, 3)

        return out


class GraphDeformNet(nn.Module):
    """
    GNN that refines a coarse point cloud by predicting per-point offsets.
    We build a k-NN graph in pure PyTorch (no torch-cluster).
    """

    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, k: int = 16, num_layers: int = 3):
        super().__init__()
        self.k = k
        self.num_layers = num_layers

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_dim
            conv = GCNConv(in_ch, hidden_dim)
            bn = nn.BatchNorm1d(hidden_dim)
            self.convs.append(conv)
            self.bns.append(bn)

        # Predict per-point offset (delta in R^3)
        self.out_mlp = nn.Linear(hidden_dim, 3)

    def _build_knn_graph(self, all_pts: torch.Tensor, batch_vec: torch.Tensor):
        """
        all_pts:   [N_total, 3]
        batch_vec: [N_total] (batch index per node)

        returns:
          edge_index: [2, E] built with pure PyTorch (no torch-cluster)
        """
        device = all_pts.device
        edge_src = []
        edge_dst = []

        unique_batches = batch_vec.unique()
        k = self.k

        for b in unique_batches:
            mask = (batch_vec == b)
            idx_global = mask.nonzero(as_tuple=False).view(-1)  # [Nb]
            pts_b = all_pts[idx_global]                          # [Nb, 3]
            Nb = pts_b.size(0)

            if Nb <= 1:
                continue

            # Pairwise distances within this batch
            dist = torch.cdist(pts_b, pts_b)  # [Nb, Nb]

            # Exclude self neighbors
            dist.fill_diagonal_(float("inf"))

            # For each node, find k nearest neighbors
            k_eff = min(k, Nb - 1)
            _, nn_idx_local = dist.topk(k_eff, largest=False, dim=1)  # [Nb, k_eff]

            # Map local indices back to global indices
            nn_idx_global = idx_global[nn_idx_local]  # [Nb, k_eff]

            # Build edges i -> neighbors
            src = idx_global.unsqueeze(1).expand_as(nn_idx_global)  # [Nb, k_eff]
            dst = nn_idx_global

            edge_src.append(src.reshape(-1))
            edge_dst.append(dst.reshape(-1))

        if len(edge_src) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)

        edge_src = torch.cat(edge_src, dim=0)
        edge_dst = torch.cat(edge_dst, dim=0)

        edge_index = torch.stack([edge_src, edge_dst], dim=0)  # [2, E]
        return edge_index

    def forward(self, coarse_points: torch.Tensor):
        """
        coarse_points: [1, N, 3]
        returns: refined_points [1, N, 3]
        """
        # Remove batch dim for processing
        x = coarse_points.squeeze(0)  # [N, 3]
        N = x.size(0)

        batch_vec = torch.zeros(N, dtype=torch.long, device=x.device)
        edge_index = self._build_knn_graph(x, batch_vec)

        # Apply GCN layers
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)    # [N, hidden_dim]
            x = bn(x)
            x = F.relu(x)

        delta = self.out_mlp(x)  # [N, 3]
        refined = coarse_points.squeeze(0) + delta
        return refined.unsqueeze(0)  # [1, N, 3]


class CompletionGNN(nn.Module):
    """
    Full model: Coarse completion (PointNet) + GNN refinement.
    Input: defective skull (PyG Data with .pos)
    Output: completed skull point cloud (fixed number of points).
    """

    def __init__(self, num_coarse: int = 4096, feat_dim: int = 256,
                 gnn_hidden: int = 64, gnn_k: int = 16, gnn_layers: int = 3):
        super().__init__()
        self.num_coarse = num_coarse

        self.coarse_net = CoarseCompletionNet(num_coarse=num_coarse, feat_dim=feat_dim)
        self.graph_net = GraphDeformNet(
            in_channels=3,
            hidden_dim=gnn_hidden,
            k=gnn_k,
            num_layers=gnn_layers,
        )

    def forward(self, defective_data):
        """
        defective_data: PyG Data with .pos [N, 3]
        returns: [1, num_coarse, 3]
        """
        coarse = self.coarse_net(defective_data)      # [1, P, 3]
        refined = self.graph_net(coarse)              # [1, P, 3]
        return refined

