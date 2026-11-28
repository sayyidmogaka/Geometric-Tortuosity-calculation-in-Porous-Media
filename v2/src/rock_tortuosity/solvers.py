"""Face-connected graph distances and a first-order Eikonal solver."""
from collections import deque
import heapq
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

METHODS = ("bfs", "dijkstra", "dilation", "scipy", "numba", "fmm", "skfmm", "cupy")


def graph_distance(a, spacing, method):
    seeds = np.zeros(a.shape, bool); seeds[0] = a[0]
    d = np.full(a.shape, np.inf); d[seeds] = 0
    if not seeds.any():
        return d
    if method == "scipy":
        ids = np.full(a.shape, -1, dtype=np.int64)
        ids[a] = np.arange(a.sum())
        rows, cols, costs = [], [], []
        for axis, step in enumerate(spacing):
            lo, hi = [slice(None)] * a.ndim, [slice(None)] * a.ndim
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            x, y = ids[tuple(lo)], ids[tuple(hi)]
            valid = (x >= 0) & (y >= 0)
            rows.append(x[valid]); cols.append(y[valid])
            costs.append(np.full(valid.sum(), step))
        r, c, w = map(np.concatenate, (rows, cols, costs))
        graph = sparse.coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])),
                                  shape=(int(a.sum()), int(a.sum()))).tocsr()
        d[a] = dijkstra(graph, indices=ids[seeds], min_only=True, directed=True)
        return d
    if method == "dilation":
        frontier, seen, step = seeds.copy(), seeds.copy(), 0
        structure = ndimage.generate_binary_structure(a.ndim, 1)
        while frontier.any():
            frontier = ndimage.binary_dilation(frontier, structure=structure) & a & ~seen
            step += 1; d[frontier] = step * spacing[0]; seen |= frontier
        return d
    sources = [tuple(p) for p in np.argwhere(seeds)]
    q = deque(sources) if method == "bfs" else [(0., p) for p in sources]
    if method != "bfs":
        heapq.heapify(q)
    while q:
        if method == "bfs":
            p = q.popleft(); cost = d[p]
        else:
            cost, p = heapq.heappop(q)
            if cost > d[p]:
                continue
        for axis, step in enumerate(spacing):
            for sign in (-1, 1):
                v = list(p); v[axis] += sign
                if not 0 <= v[axis] < a.shape[axis]:
                    continue
                v = tuple(v)
                if a[v] and cost + step < d[v]:
                    d[v] = cost + step
                    if method == "bfs":
                        q.append(v)
                    else:
                        heapq.heappush(q, (d[v], v))
    return d


def fast_marching(a, spacing):
    """Monotone first-order |grad(T)|=1; inlet voxel centres have T=0."""
    d = np.full(a.shape, np.inf)
    accepted = np.zeros(a.shape, bool)
    d[0] = np.where(a[0], 0., np.inf)
    queue = [(0., tuple(p)) for p in np.argwhere(d == 0)]
    heapq.heapify(queue)

    def update(p):
        terms = []
        for axis, step in enumerate(spacing):
            best = np.inf
            for sign in (-1, 1):
                v = list(p); v[axis] += sign
                if 0 <= v[axis] < a.shape[axis] and accepted[tuple(v)]:
                    best = min(best, d[tuple(v)])
            if np.isfinite(best):
                terms.append((best, step))
        terms.sort(); aa = bb = cc = 0.; trial = np.inf
        for i, (value, step) in enumerate(terms):
            weight = 1. / step**2
            aa += weight; bb += value * weight; cc += value**2 * weight
            trial = (bb + np.sqrt(max(0., bb**2 - aa * (cc - 1.)))) / aa
            if i + 1 == len(terms) or trial <= terms[i + 1][0]:
                break
        return trial

    while queue:
        cost, p = heapq.heappop(queue)
        if accepted[p] or cost > d[p]:
            continue
        accepted[p] = True
        for axis in range(a.ndim):
            for sign in (-1, 1):
                v = list(p); v[axis] += sign
                if not 0 <= v[axis] < a.shape[axis]:
                    continue
                v = tuple(v)
                if a[v] and not accepted[v]:
                    trial = update(v)
                    if trial < d[v]:
                        d[v] = trial; heapq.heappush(queue, (trial, v))
    return d


def compiled_bfs(a, spacing):
    if a.size > np.iinfo(np.int32).max:
        raise ValueError('Numba FIFO indices support at most 2^31-1 voxels')
    try:
        from ._numba import bfs
    except ImportError as e:
        raise RuntimeError("Install the cpu extra for the numba backend") from e
    return bfs(np.ascontiguousarray(a), float(spacing[0]))


def gpu_dilation(a, spacing):
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import binary_dilation, generate_binary_structure
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device available")
    except (ImportError, RuntimeError) as e:
        raise RuntimeError("cupy requires a compatible CUDA installation and GPU") from e
    x = cp.asarray(a)
    seen = cp.zeros(x.shape, bool); seen[0] = x[0]
    frontier = seen.copy(); d = cp.full(x.shape, cp.inf); d[seen] = 0
    structure = generate_binary_structure(x.ndim, 1); step = 0
    while bool(frontier.any()):
        frontier = binary_dilation(frontier, structure=structure) & x & ~seen
        step += 1; d[frontier] = step * spacing[0]; seen |= frontier
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(d)


def skfmm_distance(a, spacing):
    try:
        import skfmm
    except ImportError as e:
        raise RuntimeError("Install the fmm extra for the skfmm backend") from e
    if not a[0].any():
        return np.full(a.shape, np.inf)
    phi = np.ma.MaskedArray(np.ones(a.shape), mask=~a)
    phi[0] = np.ma.MaskedArray(np.zeros(a[0].shape), mask=~a[0])
    t = skfmm.travel_time(phi, speed=np.ones(a.shape), dx=spacing, order=1)
    return np.asarray(np.ma.filled(t, np.inf))
