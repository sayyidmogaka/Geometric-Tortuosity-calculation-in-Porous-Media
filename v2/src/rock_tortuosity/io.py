"""Bounded scalar image, NPY, TIFF and indexed PNG-stack ZIP ingestion."""
import math
import re
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile


class InputTooLarge(ValueError):
    pass


def _check(shape, dtype, max_voxels, max_bytes):
    dtype = np.dtype(dtype)
    if len(shape) not in (1, 2, 3) or any(n < 1 for n in shape):
        raise ValueError("Expected nonempty scalar 1D, 2D or 3D array")
    if dtype.kind not in "buif":
        raise ValueError("Expected real numeric scalar array")
    count = math.prod(shape)
    if count > max_voxels or count * dtype.itemsize > max_bytes:
        raise InputTooLarge("Decoded input exceeds voxel or memory limit")


def _image(im, max_voxels, max_bytes):
    if im.mode not in ("1", "L", "I", "I;16", "F"):
        raise ValueError("Use scalar grayscale data; RGB images require explicit preprocessing")
    _check(im.size, np.float64, max_voxels, max_bytes)
    return np.asarray(im)


def _zip_stack(path, max_voxels, max_bytes):
    with zipfile.ZipFile(path) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        if not entries or len(entries) > 10000 or sum(i.file_size for i in entries) > max_bytes:
            raise InputTooLarge("Archive exceeds file count or expanded byte limit")
        indexed = []
        for i in entries:
            # Never extract archive paths into the filesystem.
            match = re.fullmatch(r"([\w-]*?)(\d+)\.png", i.filename, re.IGNORECASE)
            if not match:
                raise ValueError("Stack ZIP must contain only numbered PNG slices at its root")
            indexed.append((match[1], int(match[2]), i))
        if len({x[0] for x in indexed}) != 1:
            raise ValueError("Stack slices must share a filename prefix")
        indexed.sort(key=lambda x: x[1])
        indices = [x[1] for x in indexed]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError("Missing or duplicate slice indices")
        with z.open(indexed[0][2]) as stream, Image.open(stream) as im:
            _check((len(indexed), *im.size), np.float64, max_voxels, max_bytes)
            first = _image(im, max_voxels, max_bytes).copy()
        stack = np.empty((len(indexed), *first.shape), dtype=first.dtype); stack[0] = first
        for k, (_, _, entry) in enumerate(indexed[1:], 1):
            with z.open(entry) as stream, Image.open(stream) as im:
                x = _image(im, max_voxels, max_bytes)
                if x.shape != first.shape or x.dtype != first.dtype:
                    raise ValueError("All slices must have the same shape and dtype")
                stack[k] = x
        return stack


def load_mask(path, threshold=None, pore="high", *, max_voxels=64_000_000, max_bytes=512 * 1024**2):
    path = Path(path); ext = path.suffix.lower()
    if ext == ".npy":
        with path.open("rb") as f:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                raise ValueError("Supported NPY header versions are 1 and 2")
            _check(shape, dtype, max_voxels, max_bytes)
        a = np.load(path, allow_pickle=False)
    elif ext in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as f:
            series = f.series[0]
            if "S" in series.axes or "C" in series.axes:
                raise ValueError("Use scalar grayscale data")
            _check(series.shape, series.dtype, max_voxels, max_bytes)
            a = series.asarray()
    elif ext in (".png", ".bmp"):
        with Image.open(path) as im:
            a = _image(im, max_voxels, max_bytes).copy()
    elif ext == ".zip":
        a = _zip_stack(path, max_voxels, max_bytes)
    else:
        raise ValueError("Unsupported format")
    _check(a.shape, a.dtype, max_voxels, max_bytes)
    if not np.isfinite(a).all():
        raise ValueError("Array must contain finite values")
    if pore not in ("high", "low"):
        raise ValueError("pore must be high or low")
    if threshold is None:
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("Specify threshold for non-binary input (including 0/255 images)")
        return a == 1 if pore == "high" else a == 0
    if not np.isfinite(threshold):
        raise ValueError("Invalid threshold")
    return a > threshold if pore == "high" else a <= threshold
