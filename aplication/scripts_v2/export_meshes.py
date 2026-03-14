# scripts_v2/export_meshes.py
# Interactive: list skull IDs → pick one → export defective mesh + predicted implant mesh (good defaults).
import sys
import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.training_set import TrainingSet
from data.skullbreak_dataset import SkullBreakDataset
from models.completion_full_gnn import CompletionFullGNN


# --------------------------
# IO helpers
# --------------------------
def write_ply_xyz(path: Path, points: torch.Tensor):
    """
    Writes ASCII PLY with xyz vertices only.
    points: [N,3] torch tensor
    """
    pts = points.detach().cpu().float().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x} {y} {z}\n")


def load_split(split_path: Path):
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    for key in ["train_ids", "val_ids", "test_ids"]:
        if key not in split:
            raise KeyError(f"Split file missing '{key}'. Keys: {list(split.keys())}")
    return split


# --------------------------
# Dataset wrapper (same ID format as training)
# --------------------------
class CombinedWithIds(Dataset):
    """
    IDs:
      - TrainingSet: "<stem>" (e.g. "000")
      - SkullBreak:  "skullbreak__{defect_type}__{sample_id}"
    """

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

        print(f"📌 CombinedWithIds: TrainingSet={self.n_train}, SkullBreak={self.n_sb}, Total={len(self.ids)}", flush=True)

    def __len__(self):
        return self.n_train + self.n_sb

    def __getitem__(self, idx):
        if idx < self.n_train:
            item = self.training_set[idx]
        else:
            item = self.skullbreak_set[idx - self.n_train]

        item["_id"] = self.ids[idx]
        return item


def index_combined_by_id(combined: CombinedWithIds):
    return {sid: i for i, sid in enumerate(combined.ids)}


def safe_get_implant(item: dict):
    imp = item.get("implant", None)
    if imp is None:
        return None
    return imp


# --------------------------
# Point filtering around centroid (helps remove "skin")
# --------------------------
@torch.no_grad()
def filter_points_near_centroid(points: torch.Tensor, keep_k: int = 1024):
    """
    Keep the keep_k points nearest to the centroid of 'points'.
    This tends to remove far-away outliers / "skin-ish" blobs.
    points: [N,3]
    returns: [K,3]
    """
    if points.numel() == 0:
        return points
    if points.size(0) <= keep_k:
        return points
    c = points.mean(dim=0, keepdim=True)  # [1,3]
    d2 = ((points - c) ** 2).sum(dim=1)   # [N]
    idx = torch.topk(d2, k=keep_k, largest=False).indices
    return points[idx]


# --------------------------
# Mesh reconstruction using Open3D (if available)
# --------------------------
def try_import_open3d():
    try:
        import open3d as o3d  # type: ignore
        return o3d
    except Exception as e:
        return None


def points_to_o3d_pcd(o3d, pts_np):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_np)
    return pcd


def estimate_normals(o3d, pcd, radius, max_nn=30):
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    pcd.orient_normals_consistent_tangent_plane(50)
    return pcd


def mesh_alpha_shape(o3d, pcd, alpha):
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    return mesh


def mesh_poisson(o3d, pcd, depth=9):
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    return mesh, densities


def clean_mesh(o3d, mesh, min_triangles=200):
    """Remove degenerate/duplicate geometry and small floating components."""
    import numpy as np

    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()

    tri_clusters, n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    n_tris = np.asarray(n_tris)
    if n_tris.size > 0:
        keep = n_tris[tri_clusters] >= min_triangles
        mesh.remove_triangles_by_mask(~keep)
        mesh.remove_unreferenced_vertices()
    return mesh


def save_mesh(o3d, mesh, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=True)


# --------------------------
# Build mesh from points (good defaults: Poisson + density trim + component cleanup)
# --------------------------
def build_mesh_from_points(o3d, points_np, *, normal_radius=0.08, depth=9, density_quantile=0.05, min_triangles=200):
    """Poisson reconstruction with density trim and small-component removal."""
    import numpy as np

    if points_np is None or len(points_np) < 50:
        return None
    pcd = points_to_o3d_pcd(o3d, points_np)
    pcd = estimate_normals(o3d, pcd, radius=normal_radius)
    mesh, densities = mesh_poisson(o3d, pcd, depth=depth)
    if densities is not None:
        dens = np.asarray(densities)
        if dens.size > 0 and 0 < density_quantile < 0.5:
            thr = np.quantile(dens, density_quantile)
            mesh.remove_vertices_by_mask(dens < thr)
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox)
    mesh = clean_mesh(o3d, mesh, min_triangles=min_triangles)
    mesh.compute_vertex_normals()
    return mesh


# --------------------------
# Main (interactive: pick ID → export defective + pred implant meshes)
# --------------------------
def main():
    parser = argparse.ArgumentParser(
        description="List skull IDs, pick one, export defective + predicted implant meshes (no extra settings)."
    )
    parser.add_argument("--split", type=str, required=True, help="Path to split JSON (e.g. outputs/splits/...json).")
    parser.add_argument("--subset", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", type=str, default="outputs/picked_sample_exports", help="Output folder.")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/best_full_completion_gnn.pt")
    parser.add_argument("--list_only", action="store_true", help="Only print IDs and exit (no pick, no export).")
    args = parser.parse_args()

    # Fixed good settings (no CLI knobs)
    NORMAL_RADIUS = 0.08
    POISSON_DEPTH = 9
    DENSITY_QUANTILE = 0.05
    MIN_COMPONENT_TRIS = 200
    CENTROID_KEEP = 1024

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, flush=True)

    # ---- dataset roots (same as training)
    data_root = project_root / "processed" / "downsampled" 

    training_set = TrainingSet(
        data_root,
        normalize=True,
        center_on_defective=True,
    )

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

    # ---- load split
    split_path = Path(args.split)
    if not split_path.is_absolute():
        split_path = project_root / split_path
    split = load_split(split_path)

    subset_key = f"{args.subset}_ids"
    wanted_ids = [str(x) for x in split[subset_key]]
    export_ids = [sid for sid in wanted_ids if sid in id_to_idx]

    if len(export_ids) == 0:
        raise RuntimeError(
            f"No IDs from '{args.subset}' matched current CombinedWithIds.\n"
            f"Split: {split_path}\n"
            f"Combined size: {len(combined)}"
        )

    # ---- print list (flush so --list_only shows output even when stdout is buffered)
    print(f"\n=== IDs in subset '{args.subset}' ({len(export_ids)} total) ===", flush=True)
    for i, sid in enumerate(export_ids):
        print(f"[{i:03d}] {sid}", flush=True)

    if args.list_only:
        print("Use without --list_only to pick and export.", flush=True)
        return

    # ---- interactive pick (index or exact ID)
    pick = input("\nPick skull: enter INDEX (e.g. 0) or exact ID (e.g. skullbreak__frontoorbital__002): ").strip()
    if not pick:
        print("Nothing entered. Exiting.")
        return

    if pick.isdigit():
        idx = int(pick)
        if idx < 0 or idx >= len(export_ids):
            raise ValueError(f"Index out of range: {idx} (valid: 0..{len(export_ids)-1})")
        sid = export_ids[idx]
    else:
        sid = pick
        if sid not in id_to_idx:
            raise ValueError(f"ID '{sid}' not in this dataset. Use an index or copy an ID from the list above.")

    ds_idx = id_to_idx[sid]
    print(f"\n✅ Picked: {sid}")

    # ---- load checkpoint + model
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = project_root / ckpt_path
    print("📦 Loading checkpoint:", ckpt_path)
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

    # ---- get sample
    item = combined[ds_idx]
    defective = item["defective"].to(device)
    complete = item["complete"].to(device)
    implant = safe_get_implant(item)
    if implant is not None:
        implant = implant.to(device)

    # ---- inference
    with torch.no_grad():
        refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

    pred_implant_pts = refined_full[~mask_def] if (~mask_def).any() else refined_full[:0]
    pred_implant_pts_f = filter_points_near_centroid(pred_implant_pts, keep_k=CENTROID_KEEP)

    base = f"sample_{sid}"
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- export point clouds
    print("📤 Exporting to:", out_dir, flush=True)
    write_ply_xyz(out_dir / f"{base}_defective.ply", defective.pos)
    write_ply_xyz(out_dir / f"{base}_pred_implant.ply", pred_implant_pts_f)
    if implant is not None:
        write_ply_xyz(out_dir / f"{base}_gt_implant.ply", implant.pos)

    # ---- always export defective + pred implant meshes (good defaults)
    o3d = try_import_open3d()
    if o3d is None:
        print("⚠️ Open3D not available. Point clouds saved; meshes skipped.")
        print("✅ Done.")
        return

    def_pts = defective.pos.detach().cpu().float().numpy()
    imp_pts = pred_implant_pts_f.detach().cpu().float().numpy()

    def_mesh = build_mesh_from_points(
        o3d, def_pts,
        normal_radius=NORMAL_RADIUS, depth=POISSON_DEPTH,
        density_quantile=DENSITY_QUANTILE, min_triangles=MIN_COMPONENT_TRIS,
    )
    imp_mesh = build_mesh_from_points(
        o3d, imp_pts,
        normal_radius=NORMAL_RADIUS, depth=POISSON_DEPTH,
        density_quantile=DENSITY_QUANTILE, min_triangles=MIN_COMPONENT_TRIS,
    )

    if def_mesh is not None:
        save_mesh(o3d, def_mesh, out_dir / f"{base}_defective_mesh.ply")
        print("  ", out_dir / f"{base}_defective_mesh.ply")
    if imp_mesh is not None:
        save_mesh(o3d, imp_mesh, out_dir / f"{base}_pred_implant_mesh.ply")
        print("  ", out_dir / f"{base}_pred_implant_mesh.ply")

    print("✅ Done.")


if __name__ == "__main__":
    main()

# python scripts_v2/export_meshes.py --split outputs/splits/full_completion_split_seed42_v10_10.json --subset test