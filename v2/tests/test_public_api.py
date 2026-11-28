import io
from time import monotonic
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rock_tortuosity.public_api import app,recent,rate_lock,gate
client=TestClient(app)

def upload(a,route='/analyze',**fields):
    stream=io.BytesIO();np.save(stream,a)
    return client.post(route,files={'file':('mask.npy',stream.getvalue())},data=fields,
                       headers={'Origin':'https://sayyidmogaka.github.io'})

@pytest.mark.parametrize('shape',[(8,),(8,5),(8,5,4)])
def test_hosted_dimensions_and_cors(shape):
    response=upload(np.ones(shape,bool))
    assert response.status_code==200
    assert response.json()['result']['tortuosity_min']==1
    assert response.headers['access-control-allow-origin']=='https://sayyidmogaka.github.io'

def test_public_limits_and_invalid_inputs():
    assert upload(np.ones((350,350),bool)).status_code==413
    assert upload(np.ones((30,30,30),bool),method='fmm').status_code==413
    assert upload(np.ones((8,8),bool),method='numba').status_code==422
    assert upload(np.ones((8,8),bool),spacing='1,2').status_code==422
    assert client.post('/estimate',content=b'',headers={'Content-Length':str(5*1024**2)}).status_code==413
    assert client.post('/estimate',content=b'',headers={'Origin':'https://unrelated.example'}).status_code==403
    assert client.get('/health').json()['max_voxels']==120000

def test_public_preflight_and_busy():
    response=client.options('/analyze',headers={'Origin':'https://sayyidmogaka.github.io',
        'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'})
    assert response.status_code==200
    assert gate.acquire(False)
    try:
        assert upload(np.ones(8,bool)).status_code==429
    finally:
        gate.release()

def test_public_blocked_and_weighted():
    a=np.array([[1,0,0],[1,1,1],[0,0,1]],bool)
    response=upload(a,spacing='2,3',method='dijkstra')
    assert response.status_code==200 and response.json()['result']['tortuosity_min']==2.5
    a[1]=False;response=upload(a)
    assert response.status_code==200 and response.json()['result']['tortuosity_min'] is None
    assert 'Infinity' not in response.text

def test_instance_rate_limit():
    with rate_lock:
        recent.clear();recent.extend([monotonic()]*60)
    try:
        assert upload(np.ones(8,bool)).status_code==429
    finally:
        with rate_lock:
            recent.clear()
