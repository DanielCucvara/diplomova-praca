# scripts_v2/view_full_completion_overlay.py
import vedo
from pathlib import Path

folder = Path(r"D:/Skola/TUKE/DP/outputs/exports_full_completion_test")  # <- set this on PC
sample_id = "007"  # change

def load_pc(path: Path):
    obj = vedo.load(str(path))
    if obj is None:
        raise FileNotFoundError(f"Could not load {path}")
    pts = obj.points if not callable(getattr(obj, "points", None)) else obj.points()
    return vedo.Points(pts)

def p(name):  # helper
    return folder / f"sample_{sample_id}_{name}.ply"

defective = load_pc(p("defective")).c("pink").alpha(0.70).point_size(3)
coarse = load_pc(p("coarse_full")).c("green").alpha(0.70).point_size(4)
# generated = load_pc(p("refined_generated_only")).c("green").alpha(0.25).point_size(3)
refined  = load_pc(p("pred_implant_filtered")).c("green").alpha(0.55).point_size(4)
gt  = load_pc(p("gt_implant")).c("orange").alpha(0.55).point_size(4)

plt = vedo.Plotter(title="Completion: defective (yellow) | GT (cyan) | coarse (orange) | refined (red) | gen-only (lime)")
plt.show(refined, defective, axes=1, viewup="z")
plt.interactive().close()

# import vedo
# from pathlib import Path
# import numpy as np

# folder = Path(r"D:/Skola/TUKE/samples/full_completion_export")
# sample_id = "000"

# def load_pts(path):
#     obj = vedo.load(str(path))
#     pts = obj.points() if callable(getattr(obj, "points", None)) else obj.points
#     return np.array(pts)

# def p(name): return folder / f"sample_{sample_id}_{name}.ply"

# for name in ["defective", "gt_complete", "refined_full", "coarse_full"]:
#     pts = load_pts(p(name))
#     c = pts.mean(axis=0)
#     mn = pts.min(axis=0)
#     mx = pts.max(axis=0)
#     print(name, "N=", len(pts), "center=", c, "bbox=", (mn, mx))

