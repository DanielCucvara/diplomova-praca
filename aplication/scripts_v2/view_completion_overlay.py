import vedo
from pathlib import Path

# === CONFIG ===
# Change this to wherever you copied the exported PLYs
folder = Path(r"D:/Skola/TUKE/samples/viz_implants")  # <- adjust if needed

# Choose which sample to view (000, 001, 002, ...)
sample_id = "000"

# File name patterns – must match what you exported
defective_path = folder / f"011_frontoorbital_defective.ply"
gt_path       = folder / f"011_frontoorbital_complete_gt.ply"
pred_path     = folder / f"011_frontoorbital_complete_pred.ply"


def get_points(obj):
    """Robustly get Nx3 numpy array of points from a vedo object."""
    if hasattr(obj, "points"):
        attr = obj.points
        return attr() if callable(attr) else attr
    raise AttributeError("Object has no 'points' attribute")


def load_points_as_cloud(path):
    """Load a PLY and return a vedo.Points cloud."""
    print(f"Loading: {path}")
    mesh = vedo.load(str(path))
    if mesh is None:
        raise FileNotFoundError(f"Could not load {path}")

    pts = get_points(mesh)
    return vedo.Points(pts)


def main():
    print("Defective:", defective_path)
    print("GT:       ", gt_path)
    print("Pred:     ", pred_path)

    defective_pc = load_points_as_cloud(defective_path)
    gt_pc        = load_points_as_cloud(gt_path)
    pred_pc      = load_points_as_cloud(pred_path)

    # Style
    defective_pc.c("green").alpha(0.2).point_size(2)   # context
    gt_pc.c("green").alpha(0.8).point_size(5)         # ground truth
    pred_pc.c("red").alpha(0.8).point_size(5)         # prediction

    # Show all three overlaid
    plt = vedo.Plotter(title=f"Skull completion – sample {sample_id}", axes=1)
    plt.show(defective_pc, pred_pc, viewup="z", interactive=True)


if __name__ == "__main__":
    main()
