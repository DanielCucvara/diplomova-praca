# src/models/completion_coarse.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def _farthest_point_sampling(xyz: torch.Tensor, n_samples: int) -> torch.Tensor:
    """
    Simple FPS for batch size 1.zz
    xyz: [N, 3]
    returns indices: [n_samples]
    """
    N = xyz.size(0)
    if N <= n_samples:
        return torch.arange(N, device=xyz.device)

    idx = torch.zeros(n_samples, dtype=torch.long, device=xyz.device)
    dist = torch.full((N,), float("inf"), device=xyz.device)

    farthest = torch.randint(0, N, (1,), device=xyz.device).item()
    for i in range(n_samples):
        idx[i] = farthest
        centroid = xyz[farthest].unsqueeze(0)  # [1,3]
        d = torch.sum((xyz - centroid) ** 2, dim=1)  # [N]
        dist = torch.minimum(dist, d)
        farthest = torch.argmax(dist).item()

    return idx


class CompletionCoarse(nn.Module):
    """
    Coarse completion:
    - copies def_points from defective (def_sampled)
    - generates gen_points new points (gen_points)
    - coarse_full = concat(def_sampled, gen_points)
    - mask_def marks copied points
    """

    def __init__(
        self,
        coarse_points: int = 4096,
        def_points: int = 3072,
        latent_dim: int = 256,
        use_fps: bool = True,
    ):
        super().__init__()
        assert def_points < coarse_points, "def_points must be < coarse_points"
        self.coarse_points = int(coarse_points)
        self.def_points = int(def_points)
        self.gen_points = int(coarse_points - def_points)
        self.latent_dim = int(latent_dim)
        self.use_fps = bool(use_fps)

        # PointNet-ish encoder (per-point MLP + global maxpool)
        self.mlp1 = nn.Linear(3, 64)
        self.mlp2 = nn.Linear(64, 128)
        self.mlp3 = nn.Linear(128, latent_dim)

        # batch_size=1 safe
        self.ln = nn.LayerNorm(latent_dim)

        # decoder: latent -> gen_points * 3
        self.dec1 = nn.Linear(latent_dim, 256)
        self.dec2 = nn.Linear(256, 256)
        self.dec_out = nn.Linear(256, self.gen_points * 3)

    def _sample_defective(self, def_pos: torch.Tensor) -> torch.Tensor:
        N = def_pos.size(0)
        if N <= self.def_points:
            return def_pos

        if self.use_fps:
            idx = _farthest_point_sampling(def_pos, self.def_points)
        else:
            idx = torch.randperm(N, device=def_pos.device)[: self.def_points]
        return def_pos[idx]

    def forward(self, def_pos: torch.Tensor):
        """
        def_pos: [N,3]
        returns:
          def_sampled: [<=def_points,3]
          gen_points:  [gen_points,3]
          coarse_full: [<=def_points+gen_points,3]
          mask_def:    [P] bool (True=copy from defective)
        """
        device = def_pos.device

        def_sampled = self._sample_defective(def_pos)  # [D',3]

        x = F.relu(self.mlp1(def_pos))
        x = F.relu(self.mlp2(x))
        x = self.mlp3(x)              # [N, latent_dim]
        g = x.max(dim=0)[0]           # [latent_dim]
        g = self.ln(g)

        h = F.relu(self.dec1(g))
        h = F.relu(self.dec2(h))
        out = self.dec_out(h)         # [gen_points*3]
        gen_points = out.view(self.gen_points, 3)

        coarse_full = torch.cat([def_sampled, gen_points], dim=0)

        mask_def = torch.zeros(coarse_full.size(0), dtype=torch.bool, device=device)
        mask_def[: def_sampled.size(0)] = True

        return def_sampled, gen_points, coarse_full, mask_def
