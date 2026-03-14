# Save as downsample_ply_to_pt.py
import torch
from torch_geometric.data import Data
from pathlib import Path
import vedo
import numpy as np
import logging
import multiprocessing as mp
from functools import partial

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def downsample_ply_file(pt_path, output_dir, fraction=0.02):
    """Downsample a .ply file (using .pt for metadata) and save as .pt."""
    try:
        # Load .pt file for metadata
        pt_data = torch.load(pt_path, weights_only=False)
        if not hasattr(pt_data, 'pos') or not hasattr(pt_data, 'edge_index'):
            logging.error(f"Invalid .pt file: {pt_path}")
            return

        # Load corresponding .ply file
        ply_path = pt_path.with_suffix('.ply')
        if not ply_path.exists():
            logging.error(f"Corresponding .ply file not found: {ply_path}")
            return
        mesh = vedo.load(str(ply_path))
        if mesh.npoints == 0:
            logging.error(f"Empty mesh in {ply_path}")
            return

        # Downsample
        mesh.decimate(fraction=fraction)

        # Get vertices and faces
        vertices = mesh.points()
        polydata = mesh.polydata()
        cells = polydata.GetPolys()
        faces = []
        if cells.GetNumberOfCells() > 0:
            for i in range(cells.GetNumberOfCells()):
                cell = cells.GetCell(i)
                if cell.GetNumberOfPoints() >= 3:  # Ensure triangular faces
                    faces.append([cell.GetPointId(j) for j in range(3)])
        faces = np.array(faces, dtype=np.int64) if faces else np.array([], dtype=np.int64)
        if faces.shape[0] == 0:
            logging.warning(f"No valid faces in {ply_path}, using Delaunay triangulation")
            points = vedo.Points(vertices)
            mesh = points.delaunay3d()
            polydata = mesh.polydata()
            cells = polydata.GetPolys()
            faces = []
            for i in range(cells.GetNumberOfCells()):
                cell = cells.GetCell(i)
                if cell.GetNumberOfPoints() >= 3:
                    faces.append([cell.GetPointId(j) for j in range(3)])
            faces = np.array(faces, dtype=np.int64) if faces else np.array([], dtype=np.int64)
        if faces.shape[0] == 0:
            logging.error(f"Failed to generate faces for {ply_path}")
            return
        logging.debug(f"Faces shape for {ply_path}: {faces.shape}")

        # Create edge_index from faces
        edges = []
        for face in faces:
            edges.extend([[face[0], face[1]], [face[1], face[2]], [face[2], face[0]]])
        edge_index = np.unique(edges, axis=0).T  # Shape (2, n_edges)

        # Create Data object
        new_data = Data(
            pos=torch.from_numpy(vertices).float(),
            edge_index=torch.from_numpy(edge_index).long(),
            group_id=pt_data.group_id,
            defect_type=pt_data.defect_type if hasattr(pt_data, 'defect_type') else None
        )

        # Save as .pt
        rel_path = Path(pt_path).relative_to(Path(pt_path).parents[3])
        output_path = Path(output_dir) / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(new_data, output_path)
        logging.info(f"Downsampled {pt_path} to {output_path}, vertices: {new_data.pos.shape[0]}")
    except Exception as e:
        logging.error(f"Error downsampling {pt_path}: {str(e)}")

def downsample_directory(input_dir, output_dir, fraction=0.02, num_workers=8):
    """Downsample all .pt files (using .ply for mesh data) in input_dir."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pt_files = list(input_dir.rglob("*.pt"))
    logging.info(f"Found {len(pt_files)} .pt files in {input_dir}")

    pool = mp.Pool(num_workers)
    pool.starmap(partial(downsample_ply_file, output_dir=output_dir, fraction=fraction), [(pt_file,) for pt_file in pt_files])
    pool.close()
    pool.join()

if __name__ == "__main__":
    input_dir = "/home/marekr/implant_generation/processed/meshes/skullbreak"
    output_dir = "/home/marekr/implant_generation/processed/meshes/skullbreak_downsampled"
    downsample_directory(input_dir, output_dir, fraction=0.02, num_workers=8)