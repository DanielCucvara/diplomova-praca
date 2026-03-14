# scripts_v2/export_full_completion_samples.py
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


# ----------------------------
# PLY point cloud writer
# ----------------------------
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
            raise KeyError(
                f"Split file missing key '{key}'. Found keys: {list(split.keys())}"
            )
    return split


# ----------------------------
# Combined dataset for export
# ----------------------------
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

        print(
            f"📌 CombinedWithIds (export): TrainingSet={self.n_train}, SkullBreak={self.n_sb}, Total={len(self.ids)}"
        )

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


# ----------------------------
# Implant filtering (centroid+radius)
# ----------------------------
@torch.no_grad()
def filter_predicted_implant_by_centroid(
    refined_full: torch.Tensor,
    mask_def: torch.Tensor,
    implant_pos: torch.Tensor,
    radius_scale: float = 1.2,
    min_keep: int = 64,
):
    """
    Keep only generated-only points near GT implant centroid.

    refined_full: [P,3]
    mask_def:     [P] bool (True=copied from defective)
    implant_pos:  [I,3] (GT implant points)
    """
    gen_mask = ~mask_def
    if not gen_mask.any():
        return refined_full[:0], None, None

    pred_gen = refined_full[gen_mask]

    if implant_pos is None or implant_pos.numel() == 0:
        return pred_gen, None, None

    centroid = implant_pos.mean(dim=0)  # [3]
    gt_radius = (implant_pos - centroid).norm(dim=1).max()  # scalar

    if not torch.isfinite(gt_radius) or gt_radius.item() <= 1e-8:
        return pred_gen, centroid, None

    R = gt_radius * float(radius_scale)

    d = (pred_gen - centroid).norm(dim=1)
    keep = d <= R
    filtered = pred_gen[keep]

    if filtered.size(0) < min_keep and pred_gen.size(0) > 0:
        kk = min(min_keep, pred_gen.size(0))
        nn_idx = torch.topk(d, k=kk, largest=False).indices
        filtered = pred_gen[nn_idx]

    return filtered, centroid, R


# ----------------------------
# Meshing via Open3D (optional)
# ----------------------------
def try_import_open3d():
    try:
        import open3d as o3d  # noqa
        return o3d
    except Exception:
        return None


def tensor_to_o3d_pcd(o3d, points_xyz: torch.Tensor):
    pts = points_xyz.detach().cpu().float().numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def estimate_normals(o3d, pcd, radius, max_nn=30):
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=float(radius), max_nn=int(max_nn))
    )
    pcd.orient_normals_consistent_tangent_plane(50)
    return pcd


def mesh_poisson(o3d, pcd, depth=9, crop=True):
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=int(depth)
    )
    mesh.compute_vertex_normals()
    if crop:
        bbox = pcd.get_axis_aligned_bounding_box()
        mesh = mesh.crop(bbox)
    return mesh


def mesh_alpha_shape(o3d, pcd, alpha):
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, float(alpha))
    mesh.compute_vertex_normals()
    return mesh


def mesh_ball_pivoting(o3d, pcd, radii):
    radii = o3d.utility.DoubleVector([float(r) for r in radii])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
    mesh.compute_vertex_normals()
    return mesh


def save_mesh(o3d, path: Path, mesh):
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, required=True, help="Path to split JSON.")
    parser.add_argument("--subset", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=str, default="outputs/full_completion_exports")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/best_full_completion_gnn.pt")

    # Implant filtering knobs
    parser.add_argument("--radius-scale", type=float, default=1.2)
    parser.add_argument("--min-keep", type=int, default=64)
    parser.add_argument("--also-save-unfiltered", action="store_true")

    # Meshing knobs
    parser.add_argument(
        "--make-mesh",
        action="store_true",
        help="If set, also reconstruct triangle meshes and save *_mesh.ply files (requires Open3D).",
    )
    parser.add_argument(
        "--mesh-method",
        type=str,
        default="poisson",
        choices=["poisson", "alpha", "bpa"],
        help="Meshing algorithm to use.",
    )
    parser.add_argument(
        "--normal-radius",
        type=float,
        default=2.5,
        help="Normal estimation radius (in your normalized units).",
    )
    parser.add_argument("--poisson-depth", type=int, default=9)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument(
        "--bpa-radii",
        type=str,
        default="1.0,2.0,4.0",
        help="Comma-separated radii for ball pivoting (e.g. '0.8,1.6,3.2').",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # dataset roots
    data_root = project_root / "processed" / "downsampled"

    training_set = TrainingSet(data_root, normalize=True, center_on_defective=True)
    skullbreak_set = SkullBreakDataset(
        data_root,
        normalize=True,
        stats=training_set.stats,
        center_on_defective=True,
        require_implant=True,
        verbose=True,
    )

    combined = CombinedWithIds(training_set, skullbreak_set)
    id_to_idx = index_combined_by_id(combined)

    # split
    split_path = Path(args.split)
    if not split_path.is_absolute():
        split_path = project_root / split_path
    print("🧾 Loading split:", split_path)
    split = load_split(split_path)

    subset_key = f"{args.subset}_ids"
    wanted_ids = [str(x) for x in split[subset_key]]
    export_ids = [sid for sid in wanted_ids if sid in id_to_idx]

    if len(export_ids) == 0:
        raise RuntimeError("No split IDs matched current dataset IDs.")

    export_ids = export_ids[: min(args.k, len(export_ids))]
    export_indices = [id_to_idx[sid] for sid in export_ids]
    print(f"➡️ Exporting {len(export_indices)} samples from subset='{args.subset}'")

    # model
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
    print("✅ Model loaded and set to eval().")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print("📂 Export folder:", out_dir)

    # Open3D (optional)
    o3d = try_import_open3d()
    if args.make_mesh and o3d is None:
        print("⚠️  --make-mesh requested but Open3D is not available in this environment.")
        print("    Run this script on the machine where Open3D is installed, or export point clouds only.")
        args.make_mesh = False

    bpa_radii = [float(x.strip()) for x in args.bpa_radii.split(",") if x.strip()]

    # export loop
    for i, (sid, ds_idx) in enumerate(zip(export_ids, export_indices)):
        item = combined[ds_idx]

        defective = item["defective"].to(device)
        complete = item["complete"].to(device)
        implant = safe_get_implant(item)
        if implant is not None:
            implant = implant.to(device)

        print(f"➡️  Processing {i} (id={sid}, combined_idx={ds_idx})")

        with torch.no_grad():
            refined_full, coarse_full, def_sampled, gen_points, mask_def, delta = model(defective)

        gen_mask = ~mask_def
        pred_gen_unfiltered = refined_full[gen_mask] if gen_mask.any() else refined_full[:0]

        implant_pos = implant.pos if (implant is not None and hasattr(implant, "pos")) else None
        pred_implant_filtered, centroid, R = filter_predicted_implant_by_centroid(
            refined_full=refined_full,
            mask_def=mask_def,
            implant_pos=implant_pos,
            radius_scale=args.radius_scale,
            min_keep=args.min_keep,
        )

        base = f"sample_{sid}"

        # ---- Save point clouds (always)
        write_ply_xyz(out_dir / f"{base}_defective.ply", defective.pos)
        write_ply_xyz(out_dir / f"{base}_gt_complete.ply", complete.pos)
        if implant is not None:
            write_ply_xyz(out_dir / f"{base}_gt_implant.ply", implant.pos)

        write_ply_xyz(out_dir / f"{base}_coarse_full.ply", coarse_full)
        write_ply_xyz(out_dir / f"{base}_refined_full.ply", refined_full)

        if args.also_save_unfiltered:
            write_ply_xyz(out_dir / f"{base}_pred_generated_unfiltered.ply", pred_gen_unfiltered)

        write_ply_xyz(out_dir / f"{base}_pred_implant_filtered.ply", pred_implant_filtered)

        if centroid is not None:
            write_ply_xyz(out_dir / f"{base}_implant_centroid.ply", centroid.view(1, 3))
        if R is not None:
            (out_dir / f"{base}_implant_filter_radius.txt").write_text(
                f"R = {float(R.item()):.6f}\nscale = {args.radius_scale}\n", encoding="utf-8"
            )

        # ---- Save meshes (optional)
        if args.make_mesh and o3d is not None:
            def save_mesh_from_points(name_suffix: str, pts: torch.Tensor):
                if pts is None or pts.numel() == 0 or pts.shape[0] < 50:
                    return

                pcd = tensor_to_o3d_pcd(o3d, pts)
                pcd = estimate_normals(o3d, pcd, radius=args.normal_radius, max_nn=30)

                if args.mesh_method == "poisson":
                    mesh = mesh_poisson(o3d, pcd, depth=args.poisson_depth, crop=True)
                elif args.mesh_method == "alpha":
                    mesh = mesh_alpha_shape(o3d, pcd, alpha=args.alpha)
                else:  # bpa
                    mesh = mesh_ball_pivoting(o3d, pcd, radii=bpa_radii)

                # basic cleanup
                mesh.remove_duplicated_vertices()
                mesh.remove_degenerate_triangles()
                mesh.remove_duplicated_triangles()
                mesh.remove_non_manifold_edges()

                save_mesh(o3d, out_dir / f"{base}_{name_suffix}_mesh.ply", mesh)

            # Meshes you probably care about in Blender:
            save_mesh_from_points("defective", defective.pos)
            save_mesh_from_points("gt_implant", implant.pos if implant is not None else None)
            save_mesh_from_points("pred_implant_filtered", pred_implant_filtered)
            save_mesh_from_points("refined_full", refined_full)

    print("✅ Export done.")


if __name__ == "__main__":
    main()





python scripts_v2/export_full_completion_samples.py \
  --split outputs/splits/full_completion_split_seed42_v10_10.json \
  --subset test \
  --k 10 \
  --out outputs/exports_full_completion_test \
  --ckpt outputs/checkpoints/best_full_completion_gnn.pt \
  --radius-scale 1.15 \
  --min-keep 96 \
  --also-save-unfiltered
