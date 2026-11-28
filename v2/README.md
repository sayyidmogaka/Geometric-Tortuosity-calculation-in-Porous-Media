# Rock Tortuosity v2

Local MSc research implementation for scalar 1D, 2D and 3D pore masks. The
historical thesis notebook is preserved under `archive/`, and the thesis document
remains unchanged in the repository root. The root notebook now runs the corrected
modular workflow, analytic checks, FMM refinement and Model300 crop comparisons.
See `RESEARCH_LOG.md` for review findings, stage checks and experiment limits.

## Setup

From the repository root, with Python 3.12–3.14 recommended:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "v2[api,cpu,ml,test,science]"
.\.venv\Scripts\python.exe -m pytest v2/tests -q
node v2/tests/test_interface.cjs
```

For the existing Codex checkout, the working `.venv` is one level **above** the
repository. Use `..\.venv\Scripts\python.exe` from this repository root. That
environment inherits preinstalled scientific libraries, with additional packages
installed inside the venv; the saved environment inventory records this choice.
The clean-environment commands above are provided but have not been separately
verified in a fresh environment. No global packages were changed.

`cpu` adds Numba; `science` adds PoreSpy and OpenPNM. Optional `fmm` adds
scikit-fmm, which has no binary wheel for the tested Windows/Python 3.14 setup.
The built-in `fmm` method works without it. Optional `gpu` adds CuPy for CUDA 12;
choose a CuPy build matching your CUDA stack. GPU execution is not verified here.

## Scientific definitions

`True`/1 means pore. Directional geometric tortuosity is shortest inlet-to-outlet
path length divided by `(shape[axis]-1)*spacing[axis]`, with zero distance at the
inlet voxel centres. Outlet mean averages reachable pore outlets only; disconnected
media return `None`, never zero. Spanning porosity is spanning pore volume divided
by total volume. There is no periodic wraparound or corner-only connection.

- `bfs`, `dijkstra`, `dilation`, `scipy`, `numba`, `cupy` use face adjacency
  (2/4/6 neighbors). BFS/dilation/Numba/CuPy require isotropic spacing.
- `dijkstra` and compact SciPy sparse Dijkstra support anisotropic edge lengths.
- `fmm` solves the first-order anisotropic upwind Eikonal equation, with masked
  solids and a heap-ordered accepted front. `skfmm` is an optional comparison.
  Continuum FMM and face graphs have different distance metrics; their difference
  is not automatically an implementation error.
- `distance_map` returns inlet distances. `tortuosity_map` adds forward/backward
  distances and divides by plane separation. It describes a shortest **walk**
  through a voxel; branches can require retracing. Solid/unreachable voxels are
  infinite internally and null in API previews.
- `shortest_path` reconstructs an exact graph path. FMM path reconstruction is
  intentionally unsupported rather than approximated by graph descent.
- 1D is a connectivity check; it cannot infer 3D pore geometry. Geometric,
  diffusive and hydraulic tortuosity are distinct quantities.

## Run Model300

The user-identified `Downloads/model300.zip` contains `im_000.png` through
`im_299.png`: 300³ uint8 voxels, values 0/255, in slice/row/column order. The
archive is copied and hashed under ignored `data/local/model300`. No voxel size,
lithology, provenance or physical pore polarity is supplied. Both polarities
are evaluated; do not assign the white-phase result to physical pores without
checking dataset metadata.

```powershell
python -m rock_tortuosity.cli "C:\path\to\model300.zip" --threshold 127.5 --pore high --method numba --workers 1 --copy-source --output data/local/model300
python -m rock_tortuosity.cli "C:\path\to\model300.zip" --threshold 127.5 --pore low --method numba --workers 1 --output data/local/model300-black
```

Use the venv Python in place of `python` unless the venv is activated. The CLI
saves the full-resolution boolean mask, manifest and per-axis results. Raw source
files and generated large data are ignored by Git. Unit spacing is uncalibrated;
use `--spacing dz dy dx` only when known. Independent axes can run in shared-input
threads using `--workers 3`; full 300³ volumes are run sequentially on this 8 GB
machine. Axis threading is not domain decomposition of one distance transform.

## API and interactive interface

```powershell
python -m uvicorn rock_tortuosity.api:app --host 127.0.0.1 --port 18077
```

Open http://127.0.0.1:18077 for the workbench or `/docs` for OpenAPI. Routes:

- `GET /health`: capability/configuration information.
- `POST /estimate`: numerical summary.
- `POST /analyze`: summary and sampled mask/distance/tortuosity fields.
- `GET /demo`: reproducible connected offset-channel phantom.

Multipart fields: `file`, `axis`, `method`, optional `threshold`, `pore` (`high`
or `low`), and optional comma-separated `spacing` in NumPy order. Supported
inputs are scalar NPY, grayscale PNG/BMP, scalar TIFF stacks and ZIPs of
consecutive numbered PNG slices sharing a prefix. RGB and ambiguous nonbinary
data require explicit preprocessing/thresholding. Missing/duplicate slices,
object arrays, NaNs and oversized decoded shapes are rejected.

Upload cap: 16 MiB. Default decoded cap: 2 million voxels; pure reference
solvers are limited to 250000 voxels. Visualization stays at most 2 million
input voxels, with display sampling at most 64 per axis. The output crop NPY
files are suitable for workbench inspection. Full-volume work uses the CLI.
`TORTUOSITY_MAX_VOXELS` can raise the summary cap for local optimized runs;
this does not remove the visualization cap. One request runs at a time.

The interface has slice/field/axis controls, a rotatable 3D point cloud and JSON
export. No external JS/CDN is required. It supports different 1D/2D/3D display
layouts. API and JS state tests pass, but embedded browser automation timed out;
visual layout and pointer interactions have not been verified in a real browser.
Keep the service on loopback. Authentication, worker isolation and hard request
timeouts are not implemented; this is not a publicly deployable service.

## Benchmarks and library comparisons

```powershell
python -m rock_tortuosity.benchmarking data/local/model300/mask.npy --crop 24 --repeats 3 --output artifacts/numerical-benchmarks.json
```

Benchmarks record cold/import/JIT and warm runs, CPU seconds, wall time and sampled
process RSS including native allocations. Warm state and allocators are retained;
RSS peaks are sampled, not exact isolated high-water marks. Optional
`--hourly-cost` estimates rental cost from an explicit rate; energy is not
measured. Full-volume results report all three axes sequentially. Do not infer
general scaling from a single crop and machine under variable system load.

`science.porespy_transport` runs finite-difference **diffusive** tortuosity;
`science.extract_network` applies SNOW2 and imports a network into OpenPNM.
Network calibration currently assumes isotropic voxels. Numerical convergence
and transport definitions are recorded separately from geometric solver error.

## Train and evaluate CNNs

```powershell
python -m rock_tortuosity.training --ndim 2 --count 256 --size 20 --epochs 25 --seed 42 --output artifacts/ml-2d
python -m rock_tortuosity.evaluation artifacts/ml-2d
```

Run with `--ndim 1` or `3` for dimension-specific networks. Labels are exact face
graph **minimum** tortuosity and connectivity, with isotropic spacing. Independent
synthetic specimen groups are split 70/15/15 before training. Validation selects
the checkpoint; test groups are held out. Reports include conditional MAE/RMSE,
connectivity F1/accuracy, a constant baseline, training cost, and warm inference
versus numerical cost on the same test inputs. Checkpoints and data are saved.
For real data, preserve parent specimen IDs when constructing datasets; patches
from one rock must remain in one split. The Python `train(dataset=...)` entry point
accepts `masks`, `axes`, `percolates`, `tau` and `groups` arrays of uniform shape.

The initial 1D/2D/3D synthetic models train and reload successfully but do not beat
constant tortuosity baselines. No independent real-rock/lithology generalization,
uncertainty calibration or out-of-distribution detection is established. Models
are experimental, not integrated as validated production estimators. One rock
volume cannot establish specimen-independent real-data train/test performance.
