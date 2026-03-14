# src/models/implant_completion_gnn.py

import torch
import torch.nn as nn

from .implant_graph_deform_net import ImplantGraphDeformNet


class ImplantCoarseNet(nn.Module):
    """
    Simple PointNet-style coarse generator:

      Input:  defective skull points [B, N, 3]
      Output: coarse implant points [B, P, 3]

    Steps:
      - Per-point MLP on coordinates
      - Global max-pooling -> global feature
      - FC -> (P * 3) coordinates
    """
    def __init__(self, out_points: int = 4096, feat_dim: int = 128):
        super().__init__()
        self.out_points = out_points
        self.feat_dim = feat_dim

        # Per-point feature extractor (PointNet style)
        self.mlp = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(64, feat_dim, kernel_size=1),
            nn.ReLU(),
        )

        # Global feature -> coordinates
        self.fc = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, out_points * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, 3] defective skull points
        returns: [B, P, 3] coarse implant points
        """
        B, N, _ = x.shape

        # [B, N, 3] -> [B, 3, N]
        x = x.permute(0, 2, 1)

        # Per-point features: [B, feat_dim, N]
        feat = self.mlp(x)

        # Global max-pooling over points -> [B, feat_dim]
        global_feat = feat.max(dim=2)[0]

        # Map to coordinates
        out = self.fc(global_feat)                # [B, P*3]
        out = out.view(B, self.out_points, 3)     # [B, P, 3]
        return out


class ImplantCompletionGNN(nn.Module):
    """
    Two-stage model for implant generation:

      1) ImplantCoarseNet:
           defective skull -> coarse implant point cloud

      2) ImplantGraphDeformNet:
           uses skull (fixed) as context and deforms the implant points

    Output: refined implant point cloud.
    """
    def __init__(
        self,
        coarse_points: int = 4096,
        k: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ):
        super().__init__()
        self.coarse_points = coarse_points

        self.coarse_net = ImplantCoarseNet(out_points=coarse_points)
        self.graph_net = ImplantGraphDeformNet(
            k=k,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

    def _match_target_points(self, pts: torch.Tensor, target_points: int) -> torch.Tensor:
        """
        pts: [P, 3]
        target_points: desired number of points
        Returns a tensor with shape [target_points, 3] by random
        sub-sampling or random duplication.
        """
        device = pts.device
        P = pts.size(0)

        if target_points is None or target_points == P:
            return pts

        if target_points < P:
            idx = torch.randperm(P, device=device)[:target_points]
            return pts[idx]
        else:
            idx = torch.randint(P, (target_points,), device=device)
            return pts[idx]

    def forward(self, defective_data, target_points: int = None):
        """
        defective_data: PyG Data with .pos (N_d, 3)
        target_points:  Optional int, if you want to match the
                        number of GT implant points.
        Returns:
          refined_implant: [target_points, 3] or [coarse_points, 3]
        """
        skull = defective_data.pos  # [N_d, 3]
        device = skull.device

        # 1) Coarse implant from defective skull
        x = skull.unsqueeze(0)                  # [1, N_d, 3]
        implant_coarse = self.coarse_net(x)     # [1, P, 3]
        implant_coarse = implant_coarse.squeeze(0)  # [P, 3]

        # 2) Match target point count if requested
        implant_coarse = self._match_target_points(implant_coarse, target_points)

        # 3) Deform implant points with skull as fixed context
        refined_implant = self.graph_net(skull, implant_coarse)  # [P', 3]
        return refined_implant
