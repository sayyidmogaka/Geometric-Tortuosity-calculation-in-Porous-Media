"""Local scientific service. Bind loopback; numerical work is bounded per request."""
import importlib.util
import os
import threading
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .io import load_mask, InputTooLarge
from .core import estimate, distance_map, tortuosity_map
from .solvers import METHODS

app = FastAPI(title="Rock Tortuosity", version="0.2.0")
MAX_UPLOAD = 16 * 1024**2
MAX_VOXELS = int(os.environ.get('TORTUOSITY_MAX_VOXELS', '2000000'))
gate = threading.BoundedSemaphore(1)
static = Path(__file__).parent / 'static'
app.mount('/static', StaticFiles(directory=static), name='static')


@app.get('/')
def interface():
    return FileResponse(static / 'index.html')


@app.get('/health')
def health():
    return dict(status='ok', max_voxels=MAX_VOXELS,
        methods=list(METHODS), numba_installed=importlib.util.find_spec('numba') is not None,
        gpu_verified=False)


def _calculate(a, axis, spacing, method, visualize):
    if a.size > 250_000 and method in ('bfs','dijkstra','dilation','scipy','fmm'):
        raise InputTooLarge('Reference solvers are limited to 250000 voxels; use numba or a crop')
    if visualize and a.size > 2_000_000:
        raise InputTooLarge('Visualization maps require a crop of at most 2 million voxels')
    result = estimate(a, axis, spacing, method)
    if not visualize:
        return result
    d = distance_map(a, axis, spacing, method)
    tau = tortuosity_map(a, axis, spacing, method)
    steps = [max(1, int(np.ceil(n/64))) for n in a.shape]
    selection = tuple(slice(None,None,step) for step in steps)
    # Nulls represent solids or unreachable voxels; JSON never emits infinity.
    def finite_json(x):
        x = x[selection]
        return np.where(np.isfinite(x), np.round(x,5), None).tolist()
    return dict(result=result, preview=dict(mask=a[selection].astype(int).tolist(),
        distance=finite_json(d), tortuosity=finite_json(tau),
        shape=list(a[selection].shape), original_shape=list(a.shape), strides=steps,
        note='Preview is strided for display only; calculation uses the complete input.'))


def _request(file, axis, threshold, pore, method, spacing, visualize=False):
    if not gate.acquire(blocking=False):
        raise HTTPException(429, 'A calculation is running; retry after it finishes')
    try:
        ext = Path(file.filename or '').suffix.lower()
        if ext not in ('.npy','.tif','.tiff','.png','.bmp','.zip'):
            raise HTTPException(415, 'Unsupported input format')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / ('input' + ext); total = 0
            with path.open('wb') as out:
                while chunk := file.file.read(1024**2):
                    total += len(chunk)
                    if total > MAX_UPLOAD:
                        raise InputTooLarge('Upload exceeds 16 MiB')
                    out.write(chunk)
            a = load_mask(path, threshold, pore, max_voxels=MAX_VOXELS, max_bytes=256*1024**2)
            s = None if spacing is None or not spacing.strip() else [float(x) for x in spacing.split(',')]
            return _calculate(a, axis, s, method, visualize)
    except InputTooLarge as e:
        raise HTTPException(413, str(e)) from e
    except (ValueError, OSError, TypeError, EOFError, zipfile.BadZipFile) as e:
        raise HTTPException(422, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    finally:
        gate.release()


@app.post('/estimate')
def calculate(file: UploadFile=File(...), axis:int=Form(0), threshold:float|None=Form(None),
              pore:str=Form('high'), method:str=Form('numba'), spacing:str|None=Form(None)):
    return _request(file, axis, threshold, pore, method, spacing)


@app.post('/analyze')
def analyze(file: UploadFile=File(...), axis:int=Form(0), threshold:float|None=Form(None),
            pore:str=Form('high'), method:str=Form('numba'), spacing:str|None=Form(None)):
    return _request(file, axis, threshold, pore, method, spacing, True)


@app.get('/demo')
def demo():
    if not gate.acquire(blocking=False):
        raise HTTPException(429, 'A calculation is running')
    try:
        # Small reproducible offset-channel phantom; no hidden local-file access.
        a = np.zeros((24,24,24),bool)
        for k in range(24):
            centre = 7 if k < 8 else (12 if k < 16 else 17)
            a[k,centre-3:centre+4,9:16] = True
        return _calculate(a,0,None,'scipy',True)
    finally:
        gate.release()
