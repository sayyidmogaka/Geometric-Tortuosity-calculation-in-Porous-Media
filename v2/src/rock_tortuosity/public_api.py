"""Bounded public demonstration API for a serverless Python host.

Vercel enforces the configured 30 s invocation limit. This service deliberately
excludes full-volume jobs, model training and GPU libraries.
"""
from collections import deque
import os
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
from time import monotonic
import zipfile
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .core import estimate, distance_map, validate
from .io import load_mask, InputTooLarge

MAX_UPLOAD = 4 * 1024**2
MAX_VOXELS = 120_000
MAX_FMM_VOXELS = 25_000
MAX_REQUESTS_PER_MINUTE = 60
ORIGINS = [x.strip() for x in os.environ.get('TORTUOSITY_CORS_ORIGINS', 'https://sayyidmogaka.github.io').split(',') if x.strip()]
gate = threading.BoundedSemaphore(1)
rate_lock = threading.Lock()
recent = deque()
app = FastAPI(title='Porous Paths · demonstration API', version='0.3.0')


@app.middleware('http')
async def admission(request: Request, call_next):
    if request.method == 'POST':
        if request.headers.get('origin') and request.headers['origin'] not in ORIGINS:
            return JSONResponse({'detail':'This origin is not allowed'}, status_code=403)
        try:
            size = int(request.headers.get('content-length','-1'))
        except ValueError:
            size = -1
        if size < 0:
            return JSONResponse({'detail':'A Content-Length header is required'},status_code=411)
        if size > MAX_UPLOAD:
            return JSONResponse({'detail':'Demonstration requests are limited to 4 MiB'},status_code=413)
        with rate_lock:
            now = monotonic()
            while recent and recent[0] < now-60:
                recent.popleft()
            if len(recent) >= MAX_REQUESTS_PER_MINUTE:
                return JSONResponse({'detail':'Demo request limit reached; retry in a minute'},status_code=429,headers={'Retry-After':'60'})
            recent.append(now)
    return await call_next(request)


# Registered last so even admission-error responses get the appropriate CORS headers.
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=['GET','POST','OPTIONS'],
                   allow_headers=['Content-Type'], allow_credentials=False)


@app.get('/')
def root():
    return {'service':'Porous Paths · FastAPI', 'playground':'https://sayyidmogaka.github.io/tortuosity/',
            'documentation':'/docs', 'scope':'Small numerical demonstrations; not full-volume research jobs'}


@app.get('/health')
def health():
    return {'status':'ok','max_voxels':MAX_VOXELS,'max_upload_bytes':MAX_UPLOAD,
            'max_fmm_voxels':MAX_FMM_VOXELS,'methods':['bfs','dijkstra','fmm'],
            'execution':'SciPy face graph or first-order CPU FMM', 'gpu_verified':False,
            'uploads_retained':False,'rate_limit_scope':'per warm function instance'}


def _run(file, axis, threshold, pore, method, spacing, visualize):
    if not gate.acquire(False):
        raise HTTPException(429,'A demo calculation is already running in this instance')
    try:
        if method not in ('bfs','dijkstra','fmm'):
            raise ValueError('The public demo supports bfs, dijkstra and fmm')
        ext = Path(file.filename or '').suffix.lower()
        if ext not in ('.npy','.png','.bmp','.tif','.tiff','.zip'):
            raise HTTPException(415,'Unsupported scalar input format')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/('input'+ext);total = 0
            with path.open('wb') as out:
                while chunk := file.file.read(256*1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD:
                        raise InputTooLarge('File exceeds the 4 MiB demo limit')
                    out.write(chunk)
            a = load_mask(path,threshold,pore,max_voxels=MAX_VOXELS,max_bytes=32*1024**2)
            s = None if spacing is None or not spacing.strip() else [float(x) for x in spacing.split(',')]
            _, s = validate(a,axis,s,method)
            if method == 'fmm' and a.size > MAX_FMM_VOXELS:
                raise InputTooLarge('Hosted Fast Marching is limited to 25000 voxels; use a smaller crop')
            actual = 'fmm' if method == 'fmm' else 'scipy'
            r = estimate(a,axis,s,actual)
            r.update(requested_method=method,engine='Python FastAPI · SciPy/CPU')
            if not visualize:
                return r
            forward = distance_map(a,axis,s,actual)
            backward = distance_map(a,axis,s,actual,True)
            tau = (forward+backward)/((a.shape[axis]-1)*s[axis])
            steps = [max(1,int(np.ceil(n/32))) for n in a.shape]
            selection = tuple(slice(None,None,k) for k in steps)
            def finite_json(x):
                x = x[selection]
                return np.where(np.isfinite(x),np.round(x,5),None).tolist()
            return {'result':r,'preview':{'mask':a[selection].astype(int).tolist(),
                'distance':finite_json(forward),'tortuosity':finite_json(tau),
                'shape':list(a[selection].shape),'original_shape':list(a.shape),'strides':steps,
                'note':'Display sampled to at most 32 voxels per axis; calculation uses the full uploaded array.'}}
    except InputTooLarge as e:
        raise HTTPException(413,str(e)) from e
    except (ValueError,OSError,EOFError,TypeError,zipfile.BadZipFile) as e:
        raise HTTPException(422,str(e)) from e
    finally:
        gate.release()


@app.post('/estimate')
def calculate(file:UploadFile=File(...),axis:int=Form(0),threshold:float|None=Form(None),
              pore:str=Form('high'),method:str=Form('bfs'),spacing:str|None=Form(None)):
    return _run(file,axis,threshold,pore,method,spacing,False)


@app.post('/analyze')
def analyze(file:UploadFile=File(...),axis:int=Form(0),threshold:float|None=Form(None),
            pore:str=Form('high'),method:str=Form('bfs'),spacing:str|None=Form(None)):
    return _run(file,axis,threshold,pore,method,spacing,True)
