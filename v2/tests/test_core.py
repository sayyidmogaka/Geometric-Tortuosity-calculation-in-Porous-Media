import numpy as np
import pytest
from rock_tortuosity import estimate
@pytest.mark.parametrize("method",["bfs","dijkstra","dilation"])
@pytest.mark.parametrize("shape",[(8,),(8,5),(8,5,4)])
def test_straight(method,shape):
    r=estimate(np.ones(shape,bool),method=method)
    assert r["tortuosity_min"]==1
    assert r["percolates"]
@pytest.mark.parametrize("method",["bfs","dijkstra","dilation"])
def test_blocked(method):
    a=np.ones((8,5),bool); a[4]=False
    r=estimate(a,method=method)
    assert not r["percolates"] and r["tortuosity_min"] is None
@pytest.mark.parametrize("method",["bfs","dijkstra","dilation"])
def test_bend(method):
    a=np.array([[1,0,0],[1,1,1],[0,0,1]])
    assert estimate(a,method=method)["tortuosity_min"]==2
def test_anisotropy():
    a=np.array([[1,0,0],[1,1,1],[0,0,1]])
    assert estimate(a,spacing=[2,3],method="dijkstra")["tortuosity_min"]==2.5
