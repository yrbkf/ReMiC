import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _tree(Block, Indices, Events, W: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    region = tl.program_id(0)
    x = tl.arange(0, T)
    row, col = x[:, None], x[None, :]
    h = tl.load(Block + region * W * W + row * W + col,
                (row < W) & (col < W), other=float("inf"))
    members = (row == col) & (row < W)
    links = tl.where(row == col, float("inf"), h)
    active = x < W
    ids = x
    base: tl.constexpr = 2 * W + 1
    sentinel: tl.constexpr = base * base
    for step in range(W - 1):
        valid = active[:, None] & active[None, :] & (ids[:, None] < ids[None, :])
        height = tl.min(tl.min(tl.where(valid, links, float("inf")), 1), 0)
        key = ids[:, None] * base + ids[None, :]
        selected = tl.min(tl.min(tl.where(valid & (links == height), key, sentinel), 1), 0)
        id_a, id_b = selected // base, selected % base
        a = tl.min(tl.where(active & (ids == id_a), x, T), 0)
        b = tl.min(tl.where(active & (ids == id_b), x, T), 0)
        h_a = tl.max(tl.where(row == a, h, -float("inf")), 0)
        h_b = tl.max(tl.where(row == b, h, -float("inf")), 0)
        new_h = tl.maximum(h_a, h_b)
        new_members = tl.max(tl.where((row == a) | (row == b), members.to(tl.int32), 0), 0) > 0
        costs = tl.where(new_members, new_h, float("inf"))
        radius = tl.min(costs, 0)
        rep_local = tl.min(tl.where((costs == radius) & (x < W), x, T), 0)
        rep = tl.load(Indices + region * W + rep_local)
        event = Events + (step * B + region) * 4
        tl.store(event, id_a.to(tl.float32))
        tl.store(event + 1, id_b.to(tl.float32))
        tl.store(event + 2, rep.to(tl.float32))
        tl.store(event + 3, radius)
        h = tl.where(row == a, new_h[None, :], h)
        members = tl.where(row == a, new_members[None, :], members)
        active = active & (x != b)
        ids = tl.where(x == a, W + step, ids)
        union_cost = tl.where(members | new_members[None, :],
                              tl.maximum(h, new_h[None, :]), float("inf"))
        new_links = tl.min(union_cost, 1)
        new_links = tl.where(active & (x != a), new_links, float("inf"))
        links = tl.where(row == a, new_links[None, :], links)
        links = tl.where(col == a, new_links[:, None], links)
        links = tl.where((row == b) | (col == b), float("inf"), links)


@triton.jit
def _nearest_groups(Distance, Representatives, Owners, Counts,
                    N: tl.constexpr, B: tl.constexpr,
                    ROWS: tl.constexpr, COLS: tl.constexpr):
    points = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slots = tl.arange(0, COLS)
    centers = tl.load(Representatives + slots, slots < B, other=0)
    values = tl.load(Distance + points[:, None] * N + centers[None, :],
                     (points[:, None] < N) & (slots[None, :] < B),
                     other=float("inf"))
    bits = values.to(tl.int32, bitcast=True) & 0x7fffffff
    min_distance_bits = tl.min(bits, 1)
    nearest_slot = tl.min(tl.where(
        (slots[None, :] < B) & (bits == min_distance_bits[:, None]),
        slots[None, :], COLS), 1)
    prototype_slot = tl.min(tl.where(
        (slots[None, :] < B) & (centers[None, :] == points[:, None]),
        slots[None, :], COLS), 1)
    owner = tl.where(prototype_slot < B, prototype_slot, nearest_slot)
    tl.store(Owners + points, owner, points < N)
    tl.atomic_add(Counts + owner, 1, points < N)


@triton.jit
def _candidate_radii(Distance, Representatives, Owners, Members, Offsets,
                     OldLabels, BestKeys, N: tl.constexpr,
                     BLOCK: tl.constexpr):
    candidate = tl.program_id(0)
    group = tl.load(Owners + candidate)
    old_prototype = tl.load(Representatives + group)
    eligible = tl.load(OldLabels + candidate) == tl.load(OldLabels + old_prototype)
    if eligible:
        begin = tl.load(Offsets + group)
        end = tl.load(Offsets + group + 1)
        lanes = tl.arange(0, BLOCK)
        largest_bits = tl.full((BLOCK,), 0, tl.int32)
        cursor = begin
        while cursor < end:
            indices = cursor + lanes
            members = tl.load(Members + indices, indices < end, other=0)
            values = tl.load(Distance + members * N + candidate,
                             indices < end, other=0.0)
            bits = values.to(tl.int32, bitcast=True) & 0x7fffffff
            largest_bits = tl.maximum(largest_bits, bits)
            cursor += BLOCK
        radius_bits = tl.max(largest_bits, 0)
        # Equal radii favor the old prototype, then the lowest source index.
        priority = tl.where(candidate == old_prototype, 0, candidate + 1)
        key = (radius_bits.to(tl.int64) << 32) | priority.to(tl.int64)
        tl.atomic_min(BestKeys + group, key)


def build_local_trees(distance, regions):
    events = [None] * len(regions)
    buckets = {}
    for region_id, region in enumerate(regions):
        buckets.setdefault(len(region), []).append(region_id)

    for width, region_ids in buckets.items():
        indices = torch.as_tensor(np.stack([regions[r] for r in region_ids]),
                                  device=distance.device)
        batch = len(region_ids)
        records = distance.new_empty((width - 1, batch, 4))
        if width > 1:
            blocks = distance[indices[:, :, None], indices[:, None, :]].contiguous()
            _tree[(batch,)](blocks, indices, records, width, triton.next_power_of_2(width),
                            batch, num_warps=4)
        records = records.cpu().numpy()
        for column, region_id in enumerate(region_ids):
            events[region_id] = records[:, column]
    return events


def assign_to_prototypes(distance, prototypes):
    n, budget = len(distance), len(prototypes)
    owners = torch.empty(n, dtype=torch.int32, device=distance.device)
    counts = owners.new_zeros(budget)
    _nearest_groups[(triton.cdiv(n, 4),)](
        distance, prototypes, owners, counts, n, budget, 4,
        triton.next_power_of_2(budget), num_warps=4)
    members = torch.argsort(owners, stable=True)
    offsets = prototypes.new_zeros(budget + 1)
    torch.cumsum(counts, dim=0, dtype=torch.long, out=offsets[1:])
    return owners, members, offsets


def reselect_prototypes(distance, prototypes, labels, owners, members, offsets):
    n = len(distance)
    best = torch.full_like(prototypes, torch.iinfo(torch.long).max)
    _candidate_radii[(n,)](distance, prototypes, owners, members, offsets,
                           labels, best, n, 32, num_warps=1)
    priority = best & 0xffffffff
    centers = torch.where(priority == 0, prototypes, priority - 1)
    return centers.sort().values
