import numpy as np
import pytest
pytest.importorskip('porespy')
pytest.importorskip('openpnm')
from rock_tortuosity.science import porespy_transport

def test_transport_straight_and_dimension():
    r=porespy_transport(np.ones((8,8),bool))
    assert r['metric']=='diffusive_tortuosity'
    assert r['converged'] and abs(r['tortuosity']-1.)<1e-3
    with pytest.raises(ValueError):
        porespy_transport(np.ones(8,bool))
