import math
from fractions import Fraction

import numpy as np
import torch

from .kernels import assign_to_prototypes, build_local_trees, reselect_prototypes

NUM_REGIONS = 196


def joint_distance(features, xyz):
    if features.ndim != 2 or xyz.shape != (features.shape[0], 3):
        raise ValueError("expected (N,D) features and (N,3) coordinates")
    if len(features) == 0 or not torch.isfinite(features).all() or not torch.isfinite(xyz).all():
        raise ValueError("expected nonempty, finite features and coordinates")
    features = features.detach().float()
    xyz = xyz.detach().float()
    norms = torch.linalg.vector_norm(features, dim=1)
    if torch.any(norms <= 0):
        raise ValueError("cosine distance requires nonzero feature vectors")
    features = features / norms[:, None]
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        cosine = (features @ features.T).clamp(-1, 1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    feature_dist = 1 - cosine
    feature_dist = (feature_dist + feature_dist.T) / 2
    feature_dist.diagonal().zero_()
    spatial_dist = torch.cdist(xyz, xyz, p=2)
    spatial_dist = (spatial_dist + spatial_dist.T) / 2
    spatial_dist.diagonal().zero_()
    feature_max = feature_dist.max()
    spatial_max = spatial_dist.max()
    feature_dist = feature_dist / feature_max.masked_fill(feature_max == 0, 1)
    spatial_dist = spatial_dist / spatial_max.masked_fill(spatial_max == 0, 1)
    distance = feature_dist + torch.log1p(spatial_dist) / math.log(2)
    distance = (distance + distance.T) / 2
    distance.diagonal().zero_()
    if not torch.isfinite(distance).all():
        raise ValueError("feature-spatial distance contains nonfinite values")
    return distance.contiguous()


def morton_regions(xyz, count):
    points = np.asarray(xyz, dtype=np.float64)
    origin = points.min(axis=0)
    extent = (points.max(axis=0) - origin).max()
    quantized = np.zeros(points.shape, dtype=np.int64)
    if extent > 0:
        quantized = np.floor(65535 * np.clip((points - origin) / extent, 0, 1)).astype(np.int64)
    keys = np.zeros(len(points), dtype=np.int64)
    for bit in range(16):
        for axis in range(3):
            keys |= ((quantized[:, axis] >> bit) & 1) << (3 * bit + axis)

    order = np.lexsort((np.arange(len(points)), keys))
    regions = []
    for region in range(count):
        start = region * len(order) // count
        end = (region + 1) * len(order) // count
        regions.append(np.sort(order[start:end]))
    return sorted(regions, key=lambda ids: ids[0])


def cut_forest(regions, events, budget):
    n = sum(map(len, regions))
    clusters = {(region_id, leaf): (int(token), [int(token)])
                for region_id, region in enumerate(regions) for leaf, token in enumerate(region)}
    merges = sorted((radius, step, region_id) for region_id, tree in enumerate(events)
                    for step, (_, _, _, radius) in enumerate(tree))
    for _, step, region_id in merges[:n - budget]:
        left, right, prototype, _ = events[region_id][step]
        _, left_members = clusters.pop((region_id, int(left)))
        _, right_members = clusters.pop((region_id, int(right)))
        parent = len(regions[region_id]) + step
        clusters[region_id, parent] = (int(prototype), left_members + right_members)

    labels = np.empty(n, dtype=np.int64)
    prototypes = []
    for label, (prototype, members) in enumerate(sorted(clusters.values(), key=lambda item: item[0])):
        labels[members] = label
        prototypes.append(prototype)
    return prototypes, labels


@torch.inference_mode()
def select_tokens(features, xyz, keep_ratio):
    """Return sorted source indices for one scene of aligned features and world coordinates."""
    if features.ndim != 2 or xyz.shape != (len(features), 3) or features.device != xyz.device:
        raise ValueError("expected aligned features [N,D] and xyz [N,3] on the same device")
    if not features.is_cuda:
        raise ValueError("ReMiC requires CUDA tensors")
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio must be in (0, 1]")
    n = len(features)
    budget = math.ceil(n * Fraction(str(keep_ratio)))
    if budget < NUM_REGIONS:
        raise ValueError(f"budget {budget} must cover all {NUM_REGIONS} regions")
    if budget == n:
        return torch.arange(n, device=features.device)
    if n > NUM_REGIONS * 64:
        raise ValueError("the local tree kernel supports up to 64 tokens per region")

    with torch.cuda.device(features.device):
        # Build one minimax tree per Morton-ordered region using the joint feature-spatial distance.
        distance = joint_distance(features, xyz)
        regions = morton_regions(xyz.detach().to(device="cpu", dtype=torch.float64).numpy(), NUM_REGIONS)
        events = build_local_trees(distance, regions)

        # Cut all trees at a shared budget by taking the lowest-radius merges first.
        prototypes, labels = cut_forest(regions, events, budget)
        prototypes = torch.as_tensor(prototypes, dtype=torch.long, device=features.device)
        labels = torch.as_tensor(labels, device=features.device)

        # Assign tokens across regions, keeping each prototype in its own group.
        owners, members, offsets = assign_to_prototypes(distance, prototypes)

        # Score candidates from the old/new cluster intersection against the whole new group.
        return reselect_prototypes(distance, prototypes, labels, owners, members, offsets)
