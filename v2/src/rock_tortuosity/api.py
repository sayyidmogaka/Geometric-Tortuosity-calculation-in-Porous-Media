"""Local prototype; do not expose publicly without resource isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from .io import load_mask
from .core import estimate
app=FastAPI(title="Rock Tortuosity",version="0.1.0")

@app.get("/health")
def health(): return {"status":"ok"}

@app.post("/estimate")
def calculate(file: UploadFile=File(...), axis:int=Form(0), threshold:float|None=Form(None), pore:str=Form("high"), method:str=Form("bfs"), spacing:str|None=Form(None)):
    ext=Path(file.filename or "").suffix.lower()
    if ext not in (".npy",".tif",".tiff",".png",".bmp"): raise HTTPException(415,"Unsupported file")
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/("input"+ext)
        total=0
        with path.open("wb") as out:
            while chunk:=file.file.read(1024*1024):
                total+=len(chunk)
                if total>16*1024*1024: raise HTTPException(413,"Upload exceeds 16 MiB")
                out.write(chunk)
        try:
            mask=load_mask(path,threshold,pore)
            if mask.size>2_000_000: raise HTTPException(413,"Decoded array exceeds 2 million voxels")
            return estimate(mask,axis,None if spacing is None else [float(x) for x in spacing.split(",")],method)
        except (ValueError,OSError,TypeError) as e: raise HTTPException(422,str(e)) from e
