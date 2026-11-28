import numpy as np
import pytest
from rock_tortuosity import estimate, estimate_axes, distance_map, tortuosity_map, shortest_path

METHODS = ["bfs", "dijkstra", "dilation", "scipy", "fmm", "numba"]

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(9,), (9, 7), (9, 7, 5)])
def test_planes_and_blocked(method, shape):
    a = np.ones(shape, bool)
    for axis in range(a.ndim):
        assert estimate(a, axis, method=method)["tortuosity_mean"] == pytest.approx(1.)
    a[4] = False
    assert not estimate(a, method=method)["percolates"]

@pytest.mark.parametrize("shape", [(17,), (13, 9), (8, 9, 7)])
def test_graph_agreement(shape):
    rng = np.random.default_rng(52)
    for _ in range(4):
        a = rng.random(shape) < .68
        for axis in range(a.ndim):
            expected = distance_map(a, axis)
            for method in ("dijkstra", "dilation", "scipy", "numba"):
                np.testing.assert_allclose(distance_map(a, axis, method=method), expected)

def test_anisotropic_and_reversal():
    a = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 1]])
    for method in ("dijkstra", "scipy", "fmm"):
        r = estimate(a, spacing=[2., 3.], method=method)
        assert r["tortuosity_min"] == pytest.approx(2.5)
    for method in METHODS:
        assert estimate(a, method=method)["tortuosity_min"] == pytest.approx(2.)
        np.testing.assert_allclose(distance_map(a, method=method, reverse=True),
                                   distance_map(a[::-1], method=method)[::-1])

def test_maps_path_and_shared_parallel():
    a = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 1]], bool)
    m = tortuosity_map(a)
    assert np.all(m[a] == 2.) and np.isinf(m[~a]).all()
    p = shortest_path(a)
    assert len(p) == 5 and p[0, 0] == 0 and p[-1, 0] == 2
    assert a[tuple(p.T)].all()
    assert np.all(np.abs(np.diff(p, axis=0)).sum(axis=1) == 1)
    x = np.ones((8, 9, 7), bool)
    assert [r['tortuosity_mean'] for r in estimate_axes(x, method='numba', workers=3)] == [1., 1., 1.]

@pytest.mark.parametrize("a,axis,spacing", [(np.ones((1,)), 0, None),
    (np.ones((3, 3)), .5, None), (np.array([1., np.nan]), 0, None),
    (np.ones((3, 3)), 0, [1., 0.]), (np.ones((3, 3)), 0, [1.])])
def test_invalid(a, axis, spacing):
    with pytest.raises(ValueError):
        estimate(a, axis, spacing)

def test_no_diagonal_leak_and_empty_inlet():
    for method in METHODS:
        assert not estimate(np.eye(4, dtype=bool), method=method)["percolates"]
        assert not estimate(np.zeros((5, 4), bool), method=method)["percolates"]

def test_fmm_grid_bias_is_explicit():
    a = np.ones((17, 17), bool); a[0, 1:] = False
    graph, fmm = distance_map(a), distance_map(a, method="fmm")
    # At a diagonal target, the Eikonal front improves on Manhattan distance.
    assert 16 * np.sqrt(2) <= fmm[-1, -1] < graph[-1, -1]

def test_fmm_refinement_toward_euclidean_point_source():
    errors=[]
    for n in (9,17,33):
        a=np.ones((n,n),bool);a[0,1:]=False
        d=distance_map(a,spacing=[1/(n-1)]*2,method='fmm')
        errors.append(abs(d[-1,-1]-np.sqrt(2)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < .09
