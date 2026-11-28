# Porous Paths: GitHub Pages playground

Buildless static site. Publish this directory under `/tortuosity/` in the existing
`sayyidmogaka.github.io` repository. All asset/worker/config paths are relative,
so the playground works under that subdirectory without rewrites or an application
server. The parent projects page links to the playground and displays an original
Model300 slice. Existing portfolio pages are retained.

## Browser mode

The default uses a module Web Worker implementing face-graph BFS, weighted
Dijkstra and first-order anisotropic Fast Marching. No uploaded input is sent
to a server in browser mode. Computation supports scalar 1D–3D NPY and binary
JSON, or opaque grayscale PNG/BMP. RGB images require explicit preprocessing.
NPY object arrays and Fortran ordering are rejected; supported numeric dtypes
are bool, 8/16/32-bit integers and 32/64-bit floats. No Python header is evaluated.

Browser caps: 16 MiB files, 1 million voxels, 100000 voxels for FMM. Gallery files
are three original 300² slices and a 48³ crop, with provenance metadata. Only
these selected examples are published, not the complete input archive.

The interface exposes threshold, polarity, voxel spacing, propagation axis,
field/slice controls, graph-path overlay, sampled 3D points, painting/undo,
mask NPY download and result JSON download. Four guided exercises and twelve
primary-source reading links cover arrays, segmentation, graph paths, Eikonal
methods, PoreSpy/OpenPNM, ML validation and API development.

## Python backend on Vercel

GitHub Pages cannot execute FastAPI. The research repository has a Vercel
entrypoint at root `app.py`, `vercel.json`, `.python-version` and a minimal
`requirements.txt`. It exports `rock_tortuosity.public_api:app`, independently
of the local workbench API. Deploy from the repository root with Vercel's
FastAPI framework preset, or import that development branch in Vercel.

The public demo accepts at most 4 MiB per request, 120000 decoded voxels and
25000 voxels for FMM. It omits PyTorch, GPU, Numba and PoreSpy/OpenPNM dependencies
from the hosted function. Graph requests use SciPy's compiled shortest-path
solver; the requested metric/spacing are validated before selecting that backend.
Vercel's function duration is explicitly limited to 30 seconds. Arrays are
sampled to at most 32 per axis in map responses, keeping responses bounded.
Input files live only in a temporary directory and are removed after a request.
The service admits one numerical request per warm instance and limits requests
per instance; this is not a globally distributed quota or authentication system.

CORS defaults to `https://sayyidmogaka.github.io`; the optional
`TORTUOSITY_CORS_ORIGINS` environment variable is a comma-separated exact origin
allowlist. For local browser-to-backend checks, add `http://127.0.0.1:18078`.
CORS is a browser access policy, not authorization. Do not use this small public
demo as a full research-volume or model-training service.

The UI defaults to browser mode even when `config.json` contains `apiBase`.
Visitors explicitly select FastAPI before a segmented mask is uploaded. A
custom HTTPS API URL can be entered; no server-side URL fetching is performed.

An accountless Vercel `--temporary` deployment can be claimed by its owner.
The actual deployment/claim status must be verified and recorded separately;
preparing these files alone is not evidence of a live backend.

On 2026-11-28, the personal GitHub Pages deployment succeeded and the playground
and original image assets returned HTTP 200. Research source was published only
to `research/tortuosity-v2`; the thesis main branch was not modified.

The minimal Vercel bundle built successfully as an accountless temporary
deployment, but public `/health` returned HTTP 403 at the Vercel edge. It is not
reported as a verified working public API, and its URL is not preconfigured in
the playground. Claiming/linking the deployment in the owner's Vercel account
and repeating the health/upload/CORS checks are still required. Temporary links
expire; claim information stays out of published source.

The Vercel runtime is pinned to Python 3.14, matching the tested local Python
generation. Root `pyproject.toml` and `uv.lock` record hosted dependencies. A
minimal staging bundle was used for the accountless CLI build to avoid tracing
local data/model directories. CLI cache and login files are excluded from source.

## Validation

```powershell
node --test web/tests/solver.test.js
python -m pytest v2/tests/test_public_api.py -q
```

The cross-language fixtures compare every distance voxel with Python for 18
cases across dimensions, axes and spacing. Other checks cover analytic channels,
barriers, anisotropic path reconstruction, FMM refinement, NPY endianness and
malformed input. Real-browser checks cover the 3D sample, fields/slices,
painting/undo, blocked channels and Fast Marching.

Primary hosting references:
- https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages
- https://vercel.com/docs/frameworks/backend/fastapi
- https://vercel.com/docs/functions/limitations
- https://render.com/docs/deploy-fastapi (alternative long-running Python web service)

## Editorial revision

The current visual direction references https://allenai.org/: warm cream,
deep teal, pink accents, large typography and a more spacious editorial sequence.
It uses an original SVG contour illustration and the existing Model300 examples;
no Ai2 logo, proprietary typeface or artwork is reused. DM Sans is loaded from
Google Fonts with an Arial fallback. Personal/MSc marketing labels were removed;
the footer reads “Research playground”. The implementation notebook link now
opens the corrected, executed notebook; a byte-preserved historical copy remains
under `archive/` in the research repository.
