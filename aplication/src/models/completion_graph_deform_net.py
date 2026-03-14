# src/models/completion_graph_deform_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


def knn_edges_single_batch(pos: torch.Tensor, k: int) -> torch.Tensor:
    """
    kNN graph WITHOUT torch-cluster, single cloud.
    pos: [N,3] -> edge_index [2, N*k]
    """
    N = pos.size(0)
    dist = torch.cdist(pos, pos)  # [N,N]
    knn = dist.topk(k=k + 1, largest=False).indices  # [N,k+1]
    knn = knn[:, 1:]  # remove self

    row = torch.arange(N, device=pos.device).view(-1, 1).repeat(1, k).reshape(-1)
    col = knn.reshape(-1)
    return torch.stack([row, col], dim=0)


class CompletionGraphDeformNet(nn.Module):
    """
    Predicts offsets Δx for ALL points of coarse_full.
    We'll keep skull points almost fixed via loss: ||Δx[mask_def]||^2.
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 3, k: int = 16):
        super().__init__()
        self.k = int(k)

        self.in_lin = nn.Linear(3, hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, coarse_full: torch.Tensor):
        """
        coarse_full: [N,3]
        returns:
          refined_full: [N,3]
          delta:        [N,3]
          edge_index:   [2,E]
        """
        edge_index = knn_edges_single_batch(coarse_full, k=self.k)

        x = F.relu(self.in_lin(coarse_full))
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))

        delta = self.out_mlp(x)
        refined_full = coarse_full + delta
        return refined_full, delta, edge_index
