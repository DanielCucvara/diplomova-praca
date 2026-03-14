import torch
from torch_geometric.data import Data
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

def inspect_pt_file(file_path):
    """Inspect a single .pt file and print its properties."""
    try:
        # Load the .pt file
        data = torch.load(file_path)
        logging.info(f"Inspecting file: {file_path}")

        # Check if it's a valid Data object
        if not isinstance(data, Data):
            logging.error(f"File {file_path} is not a PyTorch Geometric Data object!")
            return

        # Check pos (vertices)
        if hasattr(data, 'pos') and data.pos is not None:
            logging.info(f"  pos.shape: {data.pos.shape} (vertices: {data.pos.shape[0]})")
        else:
            logging.warning(f"  No pos attribute in {file_path}")

        # Check edge_index (edges)
        if hasattr(data, 'edge_index') and data.edge_index is not None:
            logging.info(f"  edge_index.shape: {data.edge_index.shape} (edges: {data.edge_index.shape[1]})")
            if data.edge_index.shape[0] != 2:
                logging.error(f"  Invalid edge_index shape in {file_path}: Expected [2, num_edges]")
        else:
            logging.warning(f"  No edge_index in {file_path} (point cloud only)")

        # Check for empty graphs
        if (hasattr(data, 'pos') and data.pos.shape[0] == 0) or \
           (hasattr(data, 'edge_index') and data.edge_index is not None and data.edge_index.shape[1] == 0):
            logging.error(f"  Empty graph detected in {file_path}")

        # Check metadata (group_id, defect_type)
        if hasattr(data, 'group_id'):
            logging.info(f"  group_id: {data.group_id}")
        if hasattr(data, 'defect_type'):
            logging.info(f"  defect_type: {data.defect_type}")

    except Exception as e:
        logging.error(f"Error loading {file_path}: {str(e)}")

def inspect_dataset(pt_dir, max_files=5):
    """Inspect up to max_files .pt files in the given directory."""
    pt_dir = Path(pt_dir)
    if not pt_dir.exists():
        logging.error(f"Directory {pt_dir} does not exist!")
        return

    # Get list of .pt files
    pt_files = list(pt_dir.rglob("*.pt"))
    logging.info(f"Found {len(pt_files)} .pt files in {pt_dir}")

    # Inspect up to max_files
    for i, pt_file in enumerate(pt_files[:max_files]):
        logging.info(f"Processing file {i+1}/{min(max_files, len(pt_files))}")
        inspect_pt_file(pt_file)

if __name__ == "__main__":
    # Specify the root directory containing your .pt files
    output_root = "~/implant_generation/processed/meshes/skullbreak"  # Replace with your actual output_root
    datasets = [
        output_root + "/complete_skull",
        output_root + "/defective_skull",
        output_root + "/implant"
    ]

    # Inspect each dataset directory
    for dataset_dir in datasets:
        inspect_dataset(dataset_dir, max_files=5)