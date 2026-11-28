import json
from time import perf_counter
import numpy as np
from rock_tortuosity import estimate_axes

if __name__=="__main__":
    rng=np.random.default_rng(42)
    a=rng.random((40,40,40))<.65
    for method in ("bfs","dijkstra","dilation"):
        for workers in (1,3):
            t=perf_counter()
            result=estimate_axes(a,method=method,workers=workers)
            print(json.dumps({"method":method,"workers":workers,"wall_seconds":perf_counter()-t,"results":result}))
