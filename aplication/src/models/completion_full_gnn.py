# src/models/completion_full_gnn.py
import torch
import torch.nn as nn

from .completion_coarse import CompletionCoarse
from .completion_graph_deform_net import CompletionGraphDeformNet


class CompletionFullGNN(nn.Module):
    """
    Full completion model (BEST MODEL API you uploaded):

      - coarse_net: copies most defective points + generates remaining points (global)
      - graph_net: predicts offsets Δx for all coarse points
      - training loss can strongly penalize moving copied points (mask_def)

    Forward signature:
        forward(defective_data)   # ONLY ONE ARG

    Returns:
        refined_full, coarse_full, def_sampled, gen_points, mask_def, delta
    """

    def __init__(
        self,
        coarse_points: int = 4096,
        def_points: int = 3072,
        latent_dim: int = 256,
        gnn_hidden: int = 64,
        gnn_layers: int = 3,
        k: int = 16,
        use_fps: bool = True,
    ):
        super().__init__()
        self.coarse_points = int(coarse_points)
        self.def_points = int(def_points)
        self.gen_points = int(coarse_points - def_points)

        self.coarse_net = CompletionCoarse(
            coarse_points=coarse_points,
            def_points=def_points,
            latent_dim=latent_dim,
            use_fps=use_fps,
        )

        self.graph_net = CompletionGraphDeformNet(
            hidden_dim=gnn_hidden,
            num_layers=gnn_layers,
            k=k,
        )

    def forward(self, defective_data):
        """
        defective_data: PyG Data with .pos

        returns:
          refined_full: [P,3]
          coarse_full:  [P,3]
          def_sampled:  [D',3]
          gen_points:   [G,3]
          mask_def:     [P] bool
          delta:        [P,3]
        """
        def_pos = defective_data.pos  # [N,3]

        def_sampled, gen_points, coarse_full, mask_def = self.coarse_net(def_pos)

        # graph_net returns (refined_full, delta, edge_index)
        refined_full, delta, _edge_index = self.graph_net(coarse_full)

        return refined_full, coarse_full, def_sampled, gen_points, mask_def, delta
