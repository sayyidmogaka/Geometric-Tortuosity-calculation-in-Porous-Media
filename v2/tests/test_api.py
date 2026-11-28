import io
import zipfile
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rock_tortuosity.api import app, gate
client=TestClient(app)

def upload(a, route='/estimate', **fields):
    f=io.BytesIO(); np.save(f,a)
    return client.post(route,files={'file':('mask.npy',f.getvalue(),'application/octet-stream')},data=fields)

@pytest.mark.parametrize('shape',[(8,),(8,5),(8,5,4)])
def test_dimensions(shape):
    r=upload(np.ones(shape,bool), method='scipy')
    assert r.status_code==200 and r.json()['tortuosity_min']==1
    p=upload(np.ones(shape,bool),'/analyze',method='scipy')
    assert p.status_code==200 and p.json()['preview']['shape']==list(shape)

def test_validation_and_blocked_json():
    a=np.ones((8,5),bool);a[4]=False
    r=upload(a,'/analyze',method='fmm')
    assert r.status_code==200 and r.json()['result']['tortuosity_min'] is None
    assert 'Infinity' not in r.text and 'NaN' not in r.text
    assert upload(a,axis=2).status_code==422
    assert upload(a,method='bad').status_code==422
    assert upload(a,spacing='0,1').status_code==422
    assert upload(np.ones((2001,1000),bool)).status_code==413
    r=client.post('/estimate',files={'file':('bad.zip',b'invalid')})
    assert r.status_code==422

def test_busy_and_static():
    assert gate.acquire(False)
    try:
        assert upload(np.ones(8,bool)).status_code==429
    finally:
        gate.release()
    assert client.get('/').status_code==200
    assert client.get('/static/app.js').status_code==200
    assert client.get('/health').json()['status']=='ok'
    assert client.get('/demo').json()['result']['percolates']
