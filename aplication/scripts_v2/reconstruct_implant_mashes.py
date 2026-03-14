# scripts_v2/reconstruct_implant_meshes.py
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import open3d as o3d

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset
from models.completion_full_gnn import CompletionFullGNN


# -------------------------
# Shared ID wrapper (same as export/train idea)
# -------------------------
class CombinedWithIds(Dataset):
    def __init__(self, training_set: TrainingSet, skullbreak_set: SkullBreakDataset):
        self.training_set = training_set
        self.skullbreak_set = skullbreak_set

        self.train_ids = [p.stem for p in getattr(training_set, "complete_files", [])]

        self.sb_ids = []
        for s in getattr(skullbreak_set, "samples", []):
            sid = s.get("sample_id", "unknown")
            dt = s.get("defect_type", "unknown")
            self.sb_ids.append(f"skullbreak__{dt}__{sid}")

        self.ids = self.train_ids + self.sb_ids
        self.n_train = len(self.train_ids)
        self.n_sb = len(self.sb_ids)

        print(f"📌 CombinedWithIds: TrainingSet={self.n_train}, SkullBreak={self.n_sb}, Total={len(self.ids)}")

    def __len__(self):
        return self.n_train + self.n_sb

    def __getitem__(self, idx):
        if idx < self.n_train:
            item = self.training_set[idx]
        else:
            item = self.skullbreak_set[idx - self.n_train]
        item["_id"] = self.ids[idx]
        return item


def load_split(split_path: Path):
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    for key in ["train_ids", "val_ids", "test_ids"]:
        if key not in split:
            raise KeyError(f"Split file missing key '{key}'. Found keys: {list(split.keys())}")
    return split


def index_combined_by_id(combined: CombinedWithIds):
    return {sid: i for i, sid in enumerate(combined.ids)}


def to_o3d_pcd(points_xyz: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_xyz.astype(np.float64))
    return pcd


def estimate_normals(pcd: o3d.geometry.PointCloud, radius: float, max_nn: int = 30):
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    pcd.orient_normals_consistent_tangent_plane(30)


def clean_mesh(mesh: o3d.geometry.TriangleMesh, min_triangles: int = 200):
    # Remove degenerate / duplicated
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    # Remove tiny components
    triangle_clusters, cluster_n_triangles, cluster_area = mesh.cluster_connected_triangles()
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    triangle_clusters = np.asarray(triangle_clusters)

    if len(cluster_n_triangles) == 0:
        return mesh

    keep = cluster_n_triangles[triangle_clusters] >= min_triangles
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    return mesh


def reconstruct_poisson(pcd: o3d.geometry.PointCloud, depth: int = 8):
    # Poisson needs normals
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities = np.asarray(densities)

    # Remove very low density vertices (often floating garbage)
    if len(densities) > 0:
        thr = np.quantile(densities, 0.05)
        mask = densities < thr
        mesh.remove_vertices_by_mask(mask)

    return mesh


def reconstruct_bpa(pcd: o3d.geometry.PointCloud, radii):
    # Ball Pivoting needs normals
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(list(radii))
    )
    return mesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--subset", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=str, default="outputs/implant_meshes")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/best_full_completion_gnn.pt")

    # meshing options
    parser.add_argument("--method", type=str, default="poisson", choices=["poisson", "bpa"])
    parser.add_argument("--poisson_depth", type=int, default=8)
    parser.add_argument("--normal_radius", type=float, default=0.08)  # in normalized/centered coords
    parser.add_argument("--bpa_r0", type=float, default=0.02)
    parser.add_argument("--bpa_r1", type=float, default=0.04)
    parser.add_argument("--bpa_r2", type=float, default=0.08)

    # optional: filter points to reduce “mean implant” look
    parser.add_argument("--clip_sigma", type=float, default=2.5, help="Remove outliers by distance to centroid (sigma units). 0 disables.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    split_path = Path(args.split)
    if not split_path.is_absolute():
        split_path = project_root / split_path
    split = load_split(split_path)
    subset_key = f"{args.subset}_ids"
    wanted_ids = [str(x) for x in split[subset_key]]

    # Dataset
    data_root = project_root / "processed" / "downsampled"
    training_set = TrainingSet(data_root, normalize=True, center_on_defective=True)
    skullbreak_set = SkullBreakDataset(
        data_root,
        normalize=True,
        stats=training_set.stats,
        center_on_defective=True,
        require_implant=True,
        verbose=False,
    )
    combined = CombinedWithIds(training_set, skullbreak_set)
    id_to_idx = index_combined_by_id(combined)

    export_ids = [sid for sid in wanted_ids if sid in id_to_idx]
    export_ids = export_ids[: min(args.k, len(export_ids))]
    export_indices = [id_to_idx[sid] for sid in export_ids]
    print(f"➡️ Will reconstruct {len(export_ids)} samples from subset='{args.subset}'")

    # Model
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = project_root / ckpt_path
    ckpt = torch.load(ckpt_path, map_location="cpu")

    model = CompletionFullGNN(
        coarse_points=ckpt.get("coarse_points", 4096),
        def_points=ckpt.get("def_points", 3072),
        latent_dim=ckpt.get("latent_dim", 256),
        gnn_hidden=ckpt.get("gnn_hidden", 64),
        gnn_layers=ckpt.get("gnn_layers", 3),
        k=ckpt.get("k", 16),
        use_fps=ckpt.get("use_fps", True),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("✅ Model loaded.")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for sid, ds_idx in zip(export_ids, export_indices):
        item = combined[ds_idx]
        defective = item["defective"].to(device)
        implant_gt = item.get("implant", None)
        if implant_gt is not None:
            implant_gt = implant_gt.to(device)

        with torch.no_grad():
            refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

        gen_mask = ~mask_def
        if not gen_mask.any():
            print(f"⚠️ {sid}: no generated points found, skipping.")
            continue

        pred_gen = refined_full[gen_mask].detach().cpu().float().numpy()  # [G,3]

        # Optional outlier clipping (helps stop “global blob”)
        if args.clip_sigma and args.clip_sigma > 0:
            c = pred_gen.mean(axis=0, keepdims=True)
            d = np.linalg.norm(pred_gen - c, axis=1)
            mu, sd = d.mean(), d.std() + 1e-8
            keep = d < (mu + args.clip_sigma * sd)
            pred_gen = pred_gen[keep]
            if pred_gen.shape[0] < 200:
                # don't over-prune
                pred_gen = refined_full[gen_mask].detach().cpu().float().numpy()

        # Save point clouds
        base = out_dir / f"sample_{sid}"
        np.savetxt(str(base) + "_pred_gen.xyz", pred_gen)

        if implant_gt is not None and hasattr(implant_gt, "pos") and implant_gt.pos is not None:
            gt = implant_gt.pos.detach().cpu().float().numpy()
            np.savetxt(str(base) + "_gt_implant.xyz", gt)

        # Reconstruct mesh
        pcd = to_o3d_pcd(pred_gen)
        estimate_normals(pcd, radius=args.normal_radius)

        if args.method == "poisson":
            mesh = reconstruct_poisson(pcd, depth=args.poisson_depth)
        else:
            radii = [args.bpa_r0, args.bpa_r1, args.bpa_r2]
            mesh = reconstruct_bpa(pcd, radii=radii)

        mesh = clean_mesh(mesh, min_triangles=200)
        mesh.compute_vertex_normals()

        # Save mesh
        o3d.io.write_triangle_mesh(str(base) + f"_pred_implant_{args.method}.ply", mesh)
        o3d.io.write_triangle_mesh(str(base) + f"_pred_implant_{args.method}.stl", mesh)

        print(f"✅ {sid}: saved implant mesh ({args.method})")

    print("🏁 Done.")


if __name__ == "__main__":
    main()
