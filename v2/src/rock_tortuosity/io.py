import numpy as np
from pathlib import Path
from PIL import Image
import tifffile

def load_mask(path, threshold=None, pore="high"):
    path=Path(path)
    ext=path.suffix.lower()
    if ext==".npy": a=np.load(path,allow_pickle=False)
    elif ext in (".tif",".tiff"):
        with tifffile.TiffFile(path) as f:
            series=f.series[0]
            if "S" in series.axes or "C" in series.axes: raise ValueError("Use scalar grayscale data")
            a=series.asarray()
    elif ext in (".png",".bmp"):
        with Image.open(path) as im:
            if im.mode not in ("1","L","I","I;16"): raise ValueError("Use grayscale image")
            a=np.asarray(im)
    else: raise ValueError("Unsupported format")
    if a.ndim not in (1,2,3) or not a.size or not np.isfinite(a).all(): raise ValueError("Invalid scalar array")
    if pore not in ("high","low"): raise ValueError("pore must be high or low")
    if threshold is None:
        if not np.all((a==0)|(a==1)): raise ValueError("Specify threshold for non-binary input")
        return a==1 if pore=="high" else a==0
    if not np.isfinite(threshold): raise ValueError("Invalid threshold")
    return a>threshold if pore=="high" else a<=threshold
