import os
import logging
import argparse
import nrrd
import vedo
import torch
import numpy as np
from pathlib import Path
from torch_geometric.data import Data

# Windows compatibility
import platform
if platform.system() == "Windows":
    import warnings
    warnings.filterwarnings("ignore")

# Debug info at startup
import sys
print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("Current working directory:", os.getcwd())
print("Operating system:", platform.system())
sys.stdout.flush()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('conversion.log'),
        logging.StreamHandler()
    ]
)

def nrrd_to_mesh_downsampled(nrrd_path, output_dir, target_vertices=50000):
    """Convert NRRD volume to downsampled mesh"""
    try:
        # Load NRRD data
        data, header = nrrd.read(nrrd_path)
        logging.info(f"Processing: {nrrd_path} (shape: {data.shape})")

        # OPTIMIZATION 1: Downsample volume before meshing
        if data.shape[0] > 256:  # If volume is large
            from scipy import ndimage
            zoom_factor = 256 / data.shape[0]  # Target ~256 voxels per dimension
            data = ndimage.zoom(data, zoom_factor, order=1)
            logging.info(f"Downsampled volume to: {data.shape}")

        # Convert to mesh
        vol = vedo.Volume(data)
        mesh = vol.isosurface(value=0.5)
        
        # OPRAVA: Použite správne metódy pre Mesh
        original_vertices = mesh.npoints  # Správna metóda pre počet vrcholov
        logging.info(f"Original mesh vertices: {original_vertices}")

        # OPTIMIZATION 2: Decimate mesh to target vertex count
        if original_vertices > target_vertices:
            reduction = target_vertices / original_vertices
            mesh.decimate(fraction=reduction)
            logging.info(f"Decimated to: {mesh.npoints} vertices")

        # OPTIMIZATION 3: Optional - smooth the mesh
        mesh.smooth(niter=2)

        # Save as PLY
        mesh_path = output_dir / (Path(nrrd_path).stem + ".ply")
        vedo.write(mesh, str(mesh_path))
        logging.info(f"Downsampled mesh saved: {mesh_path}")

        return mesh_path

    except Exception as e:
        logging.error(f"Error converting {nrrd_path}: {str(e)}")
        return None

def mesh_to_graph(mesh_path):
    """Convert mesh to PyTorch Geometric graph"""
    try:
        import vedo
        mesh = vedo.load(str(mesh_path))

        # DEBUG: Print all available attributes
        #print(f"Mesh path: {mesh_path}")
        #print(f"Mesh type: {type(mesh)}")
        #print(f"Mesh attributes: {[attr for attr in dir(mesh) if not attr.startswith('_')]}")
        #print(f"Has points: {hasattr(mesh, 'points')}")
        #print(f"Has vertices: {hasattr(mesh, 'vertices')}")
        #print(f"Has faces: {hasattr(mesh, 'faces')}")
        #print(f"Has cells: {hasattr(mesh, 'cells')}")
        #print(f"Has polygons: {hasattr(mesh, 'polygons')}")
        #sys.stdout.flush()

        # Get vertices - try different attribute names
        if hasattr(mesh, "points"):
            verts = mesh.points
        elif hasattr(mesh, "vertices"):
            verts = mesh.vertices
        else:
            print(f"ERROR: No vertices found in {mesh_path}")
            return None

        # Get faces - try different approaches
        faces = []

        # Method 1: Try common attribute names
        for attr in ["faces", "cells", "polygons"]:
            if hasattr(mesh, attr):
                faces = getattr(mesh, attr)
                break

        # Method 2: If still no faces, try to access through mesh metadata
        if len(faces) == 0 and hasattr(mesh, "_faces"):
            faces = mesh._faces

        # Method 3: If no faces found, create a point cloud (no edges)
        if len(faces) == 0:
            print(f"WARNING: No faces found in {mesh_path}, creating point cloud")
            verts_tensor = torch.tensor(verts, dtype=torch.float32)
            return Data(pos=verts_tensor)

        # Convert to tensors
        verts_tensor = torch.tensor(verts, dtype=torch.float32)
        faces_tensor = torch.tensor(faces, dtype=torch.long)

        # Create edges from faces
        edge_list = []
        for face in faces_tensor:
            if len(face) >= 3:
                edge_list.append([face[0], face[1]])
                edge_list.append([face[1], face[2]])
                edge_list.append([face[2], face[0]])

        if not edge_list:
            print(f"WARNING: No edges generated from {mesh_path}")
            return Data(pos=verts_tensor)

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_index = torch.unique(edge_index, dim=1)

        return Data(pos=verts_tensor, edge_index=edge_index)

    except Exception as e:
        print(f"ERROR processing {mesh_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def process_dataset(input_root, output_root, dataset_type):
    """Process all NRRD files in the dataset"""
    input_path = Path(input_root)
    output_path = Path(output_root)

    logging.info(f"Starting conversion from {input_root} to {output_root}")
    logging.info(f"Dataset type: {dataset_type}")

    # Counters for statistics
    processed_count = 0
    success_count = 0

    # Process all NRRD files (REMOVED THE complete_skull SKIP)
    for nrrd_path in input_path.rglob("*.nrrd"):
        try:
            # Determine output directory structure
            filenumber = int(Path(nrrd_path).stem)
            rel_path = nrrd_path.relative_to(input_path)

            # Handle different file types
            if "complete_skull" in str(rel_path):
                target_vertices = 50000
                # Complete skulls - flat structure
                mesh_output_dir = output_path / "complete_skull"
                graph_output_dir = output_path / "complete_skull"

            elif "implant" in str(rel_path):
                target_vertices = 15000
                # Implants - structure depends on dataset
                if dataset_type == "skullbreak" and len(rel_path.parts) > 2:
                    defect_type = rel_path.parts[2]  # "bilateral", etc.
                    mesh_output_dir = output_path / "implant" / defect_type
                    graph_output_dir = output_path / "implant" / defect_type
                else:
                    mesh_output_dir = output_path / "implant"
                    graph_output_dir = output_path / "implant"

            elif "defective_skull" in str(rel_path):
                target_vertices = 45000
                # Defective skulls - structure depends on dataset
                if dataset_type == "skullbreak" and len(rel_path.parts) > 2:
                    defect_type = rel_path.parts[2]  # "bilateral", etc.   
                    mesh_output_dir = output_path / "defective_skull" / defect_type
                    graph_output_dir = output_path / "defective_skull" / defect_type
                else:
                    mesh_output_dir = output_path / "defective_skull"
                    graph_output_dir = output_path / "defective_skull"

            else:
                # Unknown type, skip
                continue

            # Create output directories
            mesh_output_dir.mkdir(parents=True, exist_ok=True)
            graph_output_dir.mkdir(parents=True, exist_ok=True)

            # Convert NRRD to mesh
            mesh_path = nrrd_to_mesh_downsampled(nrrd_path, mesh_output_dir,target_vertices)
            if mesh_path is None:
                continue

            # Convert mesh to graph
            graph_data = mesh_to_graph(mesh_path)
            if graph_data is None:
                continue

            # Add metadata
            graph_data.group_id = rel_path.stem
            if dataset_type == "skullbreak" and "defective_skull" in str(rel_path) and len(rel_path.parts) > 2:
                graph_data.defect_type = rel_path.parts[2]
            elif dataset_type == "skullbreak" and "implant" in str(rel_path) and len(rel_path.parts) > 2:
                graph_data.defect_type = rel_path.parts[2]

            # Save graph
            graph_filename = graph_output_dir / f"{rel_path.stem}.pt"
            torch.save(graph_data, graph_filename)

            success_count += 1
            logging.info(f"Graph saved: {graph_filename}")

        except Exception as e:
            logging.error(f"Error processing {nrrd_path}: {str(e)}")

        processed_count += 1

    logging.info(f"Processing complete. Success: {success_count}/{processed_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert NRRD files to PyG graphs")
    parser.add_argument("--input", type=str, required=True, help="Input directory with NRRD files")
    parser.add_argument("--output", type=str, required=True, help="Output directory for graphs")
    parser.add_argument("--dataset_type", choices=["skullbreak", "skullfix"], required=True, help="Dataset type")

    args = parser.parse_args()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    # Process the dataset
    process_dataset(args.input, args.output, args.dataset_type)