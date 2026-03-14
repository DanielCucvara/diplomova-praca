# src/models/implant_graph_deform_net.py

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import knn_graph


class EdgeConv(MessagePassing):
    """
    Simple EdgeConv-style layer:
      h_i = phi( x_i, x_j - x_i ) aggregated over neighbors j
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(aggr="max")  # or "mean"
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
        )

    def forward(self, x, edge_index):
        # x: [N, C], edge_index: [2, E]
        return self.propagate(edge_index, x=x)

    def message(self, x_i, x_j):
        # x_i: [E, C], x_j: [E, C]
        out = torch.cat([x_i, x_j - x_i], dim=-1)
        out = self.mlp(out)
        return out


class ImplantGraphDeformNet(nn.Module):
    """
    GNN that takes:
      - skull_pts   [N_d, 3] (fixed bone)
      - implant_pts [P,   3] (to be deformed)

    Builds a single kNN graph over (N_d + P) points, runs several EdgeConv
    layers, and outputs offsets only for the implant points.
    """
    def __init__(
        self,
        k: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ):
        super().__init__()
        self.k = k
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # First layer goes from coord-dim (3) to hidden_dim
        self.input_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
        )

        # EdgeConv stack
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(EdgeConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Final linear layer that predicts coordinate offsets
        self.out_mlp = nn.Linear(hidden_dim, 3)

    def _build_knn_graph(self, pos, batch, k=None):
        """
        Wrapper around torch_geometric.nn.knn_graph.
        pos:   [N, 3]
        batch: [N] (all zeros for single graph)
        """
        if k is None:
            k = self.k

        # knn_graph expects [N, dim] and batch
        # loop=False: no self-loops
        edge_index = knn_graph(pos, k=k, batch=batch, loop=False)
        return edge_index

    def forward(self, skull_pts, implant_pts):
        """
        skull_pts:   [N_d, 3]  (fixed)
        implant_pts: [P,   3]  (to be deformed)
        returns:
          refined_implant: [P, 3]
        """
        device = skull_pts.device
        N_d = skull_pts.size(0)
        P   = implant_pts.size(0)

        # Concatenate for graph construction
        all_pts = torch.cat([skull_pts, implant_pts], dim=0)  # [N_d + P, 3]
        batch = torch.zeros(all_pts.size(0), dtype=torch.long, device=device)

        # Node features start as coordinates
        x = self.input_mlp(all_pts)  # [N_d + P, hidden_dim]

        # Build kNN graph
        edge_index = self._build_knn_graph(all_pts, batch, k=self.k)

        # EdgeConv layers
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)   # [N, hidden_dim]
            x = bn(x)
            x = torch.relu(x)

        # Predict offsets for all nodes
        offsets = self.out_mlp(x)   # [N_d + P, 3]

        # Keep only offsets for implant nodes
        implant_offsets = offsets[N_d:, :]    # [P, 3]
        refined_implant = implant_pts + implant_offsets

        return refined_implant
