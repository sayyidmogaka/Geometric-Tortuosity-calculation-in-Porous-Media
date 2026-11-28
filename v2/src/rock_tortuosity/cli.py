"""Reproducible local ingestion and numerical execution."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from .core import estimate, estimate_axes
from .io import load_mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--threshold', type=float)
    p.add_argument('--pore', choices=['high', 'low'], default='high')
    p.add_argument('--method', default='numba')
    p.add_argument('--axis', type=int)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--spacing', type=float, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--copy-source', action='store_true')
    args = p.parse_args()
    a = load_mask(args.input, args.threshold, args.pore)
    args.output.mkdir(parents=True, exist_ok=True)
    with args.input.open('rb') as source:
        source_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    if args.copy_source:
        destination = args.output / args.input.name
        if destination.resolve() != args.input.resolve():
            shutil.copy2(args.input, destination)
    np.save(args.output / 'mask.npy', a)
    manifest = dict(source=str(args.input.resolve()), source_sha256=source_hash,
        shape=list(a.shape), dtype=str(a.dtype), threshold=args.threshold, pore=args.pore,
        axis_order='slice,row,column' if a.ndim == 3 else 'numpy order',
        spacing=args.spacing or [1.] * a.ndim, spacing_calibrated=args.spacing is not None,
        porosity=float(a.mean()))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    result = estimate_axes(a, args.spacing, args.method, args.workers) if args.axis is None else [estimate(a, args.axis, args.spacing, args.method)]
    (args.output / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(manifest=manifest, results=result), indent=2))


if __name__ == '__main__':
    main()
