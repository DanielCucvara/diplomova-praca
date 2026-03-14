import vedo
from pathlib import Path

# Folder where your PLYs actually are
folder = Path(r"D:/Skola/TUKE/samples/viz_implants")

sample_id = "004"  # change this for other samples, e.g. "001", "002", ...

pred_path = folder / f"sample_{sample_id}_pred_implant.ply"
gt_path   = folder / f"sample_{sample_id}_gt_implant.ply"

print("Pred path:", pred_path)
print("GT path:  ", gt_path)

pred = vedo.load(str(pred_path))
gt   = vedo.load(str(gt_path))

if pred is None:
    raise FileNotFoundError(f"❌ Could not load: {pred_path}")
if gt is None:
    raise FileNotFoundError(f"❌ Could not load: {gt_path}")

# Get raw points robustly (works whether .points is a method or an array)
def get_points(obj):
    if hasattr(obj, "points"):
        attr = obj.points
        return attr() if callable(attr) else attr
    else:
        raise AttributeError("Object has no 'points' attribute")

pred_pts = get_points(pred)
gt_pts   = get_points(gt)

pred_pc = vedo.Points(pred_pts)
gt_pc   = vedo.Points(gt_pts)

# Style (note: point_size, not pointSize)
pred_pc.c("red").alpha(0.8).point_size(5)
gt_pc.c("cyan").alpha(0.5).point_size(5)

vedo.show(
    gt_pc, pred_pc,
    title="Ground Truth (cyan) vs Predicted (red)",
    axes=1,
    viewup="z",
)