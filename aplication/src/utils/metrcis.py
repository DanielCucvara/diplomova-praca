import torch

def _subsample_points(points, n_samples):
    """
    points: [B, N, 3]
    returns: [B, n_samples, 3]
    """
    B, N, _ = points.shape
    if N <= n_samples:
        return points

    idx = torch.randperm(N, device=points.device)[:n_samples]
    # same indices for all batch items (good enough)
    return points[:, idx, :]

def chamfer_distance(pred, target, n_samples=2000):
    """
    pred:   [B, N, 3]
    target: [B, M, 3]
    returns: scalar Chamfer distance
    """
    pred_s = _subsample_points(pred, n_samples)
    target_s = _subsample_points(target, n_samples)

    # Pairwise distances: [B, N_s, M_s]
    dist = torch.cdist(pred_s, target_s)

    # For each point in pred, min distance to target
    min_pred_to_target = dist.min(dim=2)[0]  # [B, N_s]

    # For each point in target, min distance to pred
    min_target_to_pred = dist.min(dim=1)[0]  # [B, M_s]

    loss_batch = min_pred_to_target.mean(dim=1) + min_target_to_pred.mean(dim=1)
    return loss_batch.mean()
