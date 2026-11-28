"""Directional geometric tortuosity with explicit metric and endpoints."""
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from time import perf_counter
import numpy as np
from scipy import ndimage
from .solvers import (graph_distance, fast_marching, compiled_bfs,
                      gpu_dilation, skfmm_distance, METHODS)


def validate(mask, axis=0, spacing=None, method="bfs"):
    a = np.asarray(mask)
    if a.ndim not in (1, 2, 3) or not a.size or not np.all((a == 0) | (a == 1)):
        raise ValueError("Expected nonempty binary pore mask, 1=pore")
    if not isinstance(axis, Integral) or isinstance(axis, bool) or not 0 <= axis < a.ndim or a.shape[axis] < 2:
        raise ValueError("Invalid axis or fewer than two planes")
    s = np.ones(a.ndim) if spacing is None else np.asarray(spacing, dtype=float)
    if s.shape != (a.ndim,) or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("Spacing must be positive, one value per axis")
    if method not in METHODS:
        raise ValueError(f"Unknown method; choose from {METHODS}")
    if method in ("bfs", "dilation", "numba", "cupy") and not np.all(s == s[0]):
        raise ValueError("Use dijkstra, scipy or fmm for anisotropic spacing")
    return a.astype(bool, copy=False), s


def distance_map(mask, axis=0, spacing=None, method="bfs", reverse=False):
    a, s = validate(mask, axis, spacing, method)
    x = np.moveaxis(a, axis, 0); steps = np.r_[s[axis], np.delete(s, axis)]
    if reverse:
        x = x[::-1]
    solver = {"fmm": fast_marching, "numba": compiled_bfs,
              "cupy": gpu_dilation, "skfmm": skfmm_distance}.get(method)
    d = solver(x, steps) if solver else graph_distance(x, steps, method)
    if reverse:
        d = d[::-1]
    return np.moveaxis(d, 0, axis)


def estimate(mask, axis=0, spacing=None, method="bfs"):
    start = perf_counter(); a, s = validate(mask, axis, spacing, method)
    d = distance_map(a, axis, s, method)
    out = np.take(d, -1, axis=axis); finite = out[np.isfinite(out)]
    length = (a.shape[axis] - 1) * s[axis]
    labels, _ = ndimage.label(a, structure=ndimage.generate_binary_structure(a.ndim, 1))
    spanning = np.intersect1d(np.take(labels, 0, axis=axis), np.take(labels, -1, axis=axis))
    spanning = spanning[spanning != 0]
    return dict(axis=int(axis), method=method, shape=list(a.shape), spacing=s.tolist(),
        metric="eikonal_first_order" if method in ("fmm", "skfmm") else "face_graph",
        boundary_convention="voxel_centres", porosity=float(a.mean()),
        spanning_porosity=float(np.isin(labels, spanning).mean()),
        percolates=bool(finite.size), tortuosity_min=float(finite.min() / length) if finite.size else None,
        tortuosity_mean=float(finite.mean() / length) if finite.size else None,
        reachable_outlet_fraction=float(finite.size / max(1, np.count_nonzero(np.take(a, -1, axis=axis)))),
        elapsed_seconds=perf_counter() - start)


def tortuosity_map(mask, axis=0, spacing=None, method="bfs"):
    """Forward + backward distance, normalized by plane-centre separation.

    Inf marks solid/non-spanning voxels. This is a shortest WALK through each
    voxel; branches can require retracing, so it need not be a simple path.
    """
    a, s = validate(mask, axis, spacing, method)
    return (distance_map(a, axis, s, method) + distance_map(a, axis, s, method, True)) / ((a.shape[axis] - 1) * s[axis])


def shortest_path(mask, axis=0, spacing=None, method="bfs"):
    """Reconstruct an exact graph path by descending weighted distances."""
    a, s = validate(mask, axis, spacing, method)
    if method in ("fmm", "skfmm"):
        raise ValueError("Path reconstruction requires a graph method")
    d = distance_map(a, axis, s, method); out = np.take(d, -1, axis=axis)
    if not np.isfinite(out).any():
        return np.empty((0, a.ndim), dtype=int)
    p = list(np.unravel_index(np.argmin(out), out.shape)); p.insert(axis, a.shape[axis] - 1)
    p = tuple(p); path = [p]
    while p[axis] != 0:
        candidates = []
        for k in range(a.ndim):
            for sign in (-1, 1):
                q = list(p); q[k] += sign
                if 0 <= q[k] < a.shape[k]:
                    q = tuple(q)
                    if d[q] < d[p] and np.isclose(d[q] + s[k], d[p]):
                        candidates.append(q)
        if not candidates:
            raise RuntimeError("Distance map has no consistent predecessor")
        p = min(candidates, key=lambda q: d[q]); path.append(p)
    return np.asarray(path[::-1])


def estimate_axes(mask, spacing=None, method="bfs", workers=1):
    a = np.asarray(mask)
    if not isinstance(workers, Integral) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    axis = next((k for k, n in enumerate(a.shape) if n > 1), 0)
    validate(a, axis, spacing, method)
    axes = [i for i, n in enumerate(a.shape) if n > 1]
    if workers == 1:
        return [estimate(a, i, spacing, method) for i in axes]
    # Shared read-only volume, no process serialization; numba releases the GIL.
    with ThreadPoolExecutor(max_workers=min(workers, len(axes))) as pool:
        return list(pool.map(lambda i: estimate(a, i, spacing, method), axes))
