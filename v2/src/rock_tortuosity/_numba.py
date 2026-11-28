"""Compiled O(N) FIFO propagation without per-voxel Python objects."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def bfs(a, step):
    shape = np.array(a.shape)
    strides = np.ones(a.ndim, dtype=np.int64)
    for k in range(a.ndim - 2, -1, -1):
        strides[k] = strides[k + 1] * shape[k + 1]
    flat = a.ravel(); distance = np.full(flat.size, np.inf)
    queue = np.empty(flat.size, dtype=np.int32); head = tail = 0
    for p in range(strides[0]):
        if flat[p]:
            distance[p] = 0.; queue[tail] = p; tail += 1
    while head < tail:
        p = queue[head]; head += 1
        for k in range(a.ndim):
            coordinate = (p // strides[k]) % shape[k]
            for sign in (-1, 1):
                if 0 <= coordinate + sign < shape[k]:
                    v = p + sign * strides[k]
                    if flat[v] and np.isinf(distance[v]):
                        distance[v] = distance[p] + step
                        queue[tail] = v; tail += 1
    return distance.reshape(a.shape)
