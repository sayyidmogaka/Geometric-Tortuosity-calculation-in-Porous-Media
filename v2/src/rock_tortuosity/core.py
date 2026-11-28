"""Directional shortest-path geometric tortuosity on voxel centres."""
import heapq
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import numpy as np
from scipy import ndimage

def estimate(mask, axis=0, spacing=None, method="bfs"):
    start = perf_counter()
    a = np.asarray(mask)
    if a.ndim not in (1,2,3) or not a.size or not np.all((a==0)|(a==1)):
        raise ValueError("Expected nonempty binary pore mask, 1=pore")
    a = a.astype(bool)
    if not 0 <= axis < a.ndim or a.shape[axis] < 2:
        raise ValueError("Invalid axis or fewer than two planes")
    s = np.ones(a.ndim) if spacing is None else np.asarray(spacing,dtype=float)
    if s.shape != (a.ndim,) or not np.all(np.isfinite(s)&(s>0)):
        raise ValueError("Spacing must be positive, one value per axis")
    if method not in ("bfs","dijkstra","dilation"):
        raise ValueError("Unknown method")
    if method in ("bfs","dilation") and not np.all(s==s[0]):
        raise ValueError("Use dijkstra for anisotropic spacing")
    a = np.moveaxis(a,axis,0)
    s = np.r_[s[axis],np.delete(s,axis)]
    seeds = np.zeros_like(a); seeds[0] = a[0]
    d = np.full(a.shape,np.inf); d[seeds]=0
    offsets = [tuple(sign if j==i else 0 for j in range(a.ndim)) for i in range(a.ndim) for sign in (-1,1)]
    if method=="dilation":
        frontier=seeds.copy(); seen=seeds.copy(); step=0
        structure=ndimage.generate_binary_structure(a.ndim,1)
        while frontier.any():
            frontier=ndimage.binary_dilation(frontier,structure=structure)&a&~seen
            step+=1; d[frontier]=step*s[0]; seen|=frontier
    else:
        sources=[tuple(p) for p in np.argwhere(seeds)]
        q=deque(sources) if method=="bfs" else [(0.,p) for p in sources]
        if method=="dijkstra": heapq.heapify(q)
        while q:
            if method=="bfs": p=q.popleft(); cost=d[p]
            else:
                cost,p=heapq.heappop(q)
                if cost>d[p]: continue
            for off in offsets:
                v=tuple(x+y for x,y in zip(p,off))
                if any(x<0 or x>=n for x,n in zip(v,a.shape)) or not a[v]: continue
                new=cost+s[next(i for i,x in enumerate(off) if x)]
                if new<d[v]:
                    d[v]=new
                    if method=="bfs": q.append(v)
                    else: heapq.heappush(q,(new,v))
    out=np.asarray(d[-1]); finite=out[np.isfinite(out)]
    length=(a.shape[0]-1)*s[0]
    labels,_=ndimage.label(a,structure=ndimage.generate_binary_structure(a.ndim,1))
    spanning=np.intersect1d(labels[0],labels[-1]); spanning=spanning[spanning!=0]
    return dict(axis=axis, method=method, shape=list(mask.shape) if hasattr(mask,"shape") else list(np.asarray(mask).shape),
        porosity=float(a.mean()), spanning_porosity=float(np.isin(labels,spanning).mean()),
        percolates=bool(finite.size), tortuosity_min=float(finite.min()/length) if finite.size else None,
        tortuosity_mean=float(finite.mean()/length) if finite.size else None,
        reachable_outlet_fraction=float(finite.size/max(1,np.count_nonzero(a[-1]))),
        elapsed_seconds=perf_counter()-start)

def _job(args):
    return estimate(*args)

def estimate_axes(mask, spacing=None, method="bfs", workers=1):
    a=np.asarray(mask)
    jobs=[(a,i,spacing,method) for i,n in enumerate(a.shape) if n>1]
    if workers<1: raise ValueError("workers must be positive")
    if workers==1: return list(map(_job,jobs))
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs) or 1)) as pool:
        return list(pool.map(_job,jobs))
