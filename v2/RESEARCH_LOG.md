# Implementation record

Work date: 2026-11-28. Base commit: `3b394af`, branch `research/tortuosity-v2`.
Original notebook, thesis DOCX and root files are retained without edits.

## Stage 1: thesis review and numerical baseline

The notebook loads `/content/drive/MyDrive/Model300/im_000.png`, then overwrites
the volume with hand-built 2D phantoms. Its repeated `geodesic_distance_bf`
definitions obscure which implementation ran. Repeated full-volume EDT calls
are unnecessary for face adjacency. Unreached voxels become finite sentinel
values after max-minus-count inversion; outlet minima can therefore include
solids or disconnected regions. Printed `height / distance` reverses the
geometric tortuosity ratio and uses height rather than centre separation.
The separate file named “Parallel Implementation…” is one blank line.

The modular implementation's definition is retained: shortest distance from any
inlet pore voxel to each reachable outlet voxel, divided by `(N_axis-1)*spacing`.
The outlet mean is not a volume average or transport tortuosity. Added forward
and reverse maps and a shortest graph path. The sum of two maps gives the
shortest walk through a voxel; dead-end branches can require retracing.

Implemented a first-order Fast Marching solver with impermeable solids,
anisotropic spacing, zero-time inlet voxel centres and no periodic boundaries.
This approximates the continuum Eikonal equation, while BFS/Dijkstra compute
face-connected graph distances. Differences between these metrics are not
automatically numerical errors. Added compact SciPy sparse Dijkstra and Numba
FIFO propagation. Independent axes run in threads sharing the read-only input;
Numba releases the GIL. Pure Python solvers do not gain CPU parallel speedups.
An optional CuPy wavefront backend is provided; local PyTorch reports CPU only,
so GPU results cannot be claimed on this machine.

Validation: original 16 tests plus new backend/map/path/invalid-input checks:
**46 passed**. A separate initial check covered 9 straight 1D/2D/3D channels.
Random graph comparisons cover each axis, barriers, diagonally touching pores,
anisotropic bends, reversal and shared-input parallel axes. FMM is checked on
planes, narrow bends and a point-source Euclidean lower bound. Full continuum
convergence and real-rock studies remain separate research work.

## Stage 2: environment and dataset ingestion

Local `.venv` is created at the workspace root with Python 3.14.2. It explicitly
inherits preinstalled scientific packages (including CPU PyTorch) and installs
project-specific packages locally. This avoids modifying global packages;
an environment snapshot records inherited dependencies as well. This is a
local working environment, not a claim of clean-environment reproducibility.

User identified `Downloads/model300.zip`. It contains 300 consecutive PNG
slices, 300x300, uint8 values 0/255; axis order is slice,row,column. Pore polarity
is high/white to match the original notebook; spacing defaults to unit voxels
because physical calibration is not supplied. No external dataset provenance
or lithology is inferred from the archive name. Raw archive is hashed and
copied locally; Downloads remains untouched. “porous 1/2/3.PNG” are book contents
screenshots and excluded from analysis.

Loading preflights NPY headers, TIFF metadata, image dimensions and ZIP slice
metadata before volume allocation. Stack indices must be unique, consecutive,
and share a prefix; ZIP paths are read in memory, never extracted. RGB data,
object arrays, NaNs, missing slices and ambiguous 0/255 polarity are rejected.
scikit-fmm has no binary wheel for this Windows/Python combination; the native
FMM implementation does not require it.

Validation of stages 1 and 2: **49 tests passed**. Initial full-volume Model300
axis-0 run (Numba, including local warm/import overhead): minimum 1.0,
outlet mean 1.1091698717681238, porosity 0.7770132962962963,
spanning porosity 0.7762047407407408, about 15.23 s inside `estimate`.
This is a measured result, not an independent external validation.

## Stage 3: benchmarking and ML pipeline

Benchmark runner separates cold/import/JIT and warm calls, records wall and CPU
seconds, and samples process RSS every 5 ms including native allocations.
Sampled RSS can miss brief peaks; in-process warm baselines retain allocator
and library state, so they are not isolated per-backend memory comparisons.
Graph differences use exact Dijkstra labels; FMM differences are explicitly
marked as different-metric comparisons. Optional rental-cost estimates require
an explicit hourly assumption; electrical energy is not measured.

Training generates independent seeded synthetic specimens and exact graph
minimum-tortuosity labels, splits parent groups before training, chooses the
checkpoint on validation loss, and evaluates once on held-out test groups.
CNN classification and conditional regression are trained jointly. Reported
regression error covers all truly connected test cases, including ones the
classifier misses. A constant training-set baseline is included. Saved models
are experimental and restricted to isotropic spacing. Synthetic accuracy is
not evidence of generalization to real rocks; Model300 is a single specimen
and cannot supply independent rock-level train/validation/test sets by patching.

Validation: **53 tests passed**, including CNN forward/backward passes in all
dimensions, no regression loss on disconnected labels, group separation and
safe checkpoint roundtrip. Training runs: 128 1D specimens / 15 epochs,
256 2D specimens / 25 epochs, 160 3D specimens / 20 epochs, seed 42. Initial
2D test MAE 0.1054 versus constant baseline 0.1049; 3D MAE 0.0945 versus 0.0632.
These initial surrogates do not beat their constant regression baselines.
1D geometry is an exact connectivity sanity check, so the constant connected
tortuosity baseline is already perfect; a learned regressor is unnecessary.

## Stage 4: API and local scientific interface

FastAPI supports scalar 1D/2D/3D NPY, grayscale images, scalar TIFF stacks and
indexed PNG ZIP stacks. The default 2-million-voxel decoded limit is preflighted;
reference solvers have a 250000-voxel cap. Larger local numerical runs use the
CLI. One concurrent calculation is admitted; others receive HTTP 429. Numerical
and decoding errors receive meaningful 413/415/422/503 responses. This remains
a loopback research service: no authentication or hard worker timeout has been
implemented, so it should not be exposed as a public service.

The browser interface supports file upload, threshold, phase, spacing, solver,
axis, mask/distance/through-voxel map selection, 3D slice navigation, rotatable
sampled point clouds and JSON export. Preview sampling is explicit and does not
alter calculations. No remote scripts, fonts or visualization services are
required. The models are not served as validated estimators.

Validation: **58 tests passed**. API tests exercise all dimensions, blocked
JSON with nulls, bad axis/spacing/method, decoded limits, corrupt ZIP, busy
admission, static assets and connected demo. JavaScript passes `node --check`.
Live HTTP health and asset requests succeed. Embedded browser control timed
out twice; browser-level visual and interaction verification is incomplete.

PoreSpy 3.3.1 and OpenPNM 3.6.6 installed successfully in the local environment.
An all-pore PoreSpy transport smoke test converged with tortuosity 0.9999948,
consistent with 1 within solver tolerance. The adapter explicitly labels this
as diffusive tortuosity. SNOW2 network import and Model300 crop comparisons are
run separately and saved as reproducible results.

## Stage 5: validation and checkpoint delivery

Final cross-library checks: PoreSpy's 24³ Model300 white-phase crop converged
with diffusive tortuosity 1.0011745; geometric outlet mean was 1.0021966. These
are different definitions, not competing estimates of one ground truth. SNOW2
extraction/import returned 66 pores and 210 throats for a seeded 32³ synthetic
field. `pip check` reports no broken requirements.

All six full-volume polarity/direction combinations percolate. White-phase
porosity is 0.7770133 and outlet means are 1.1091699 / 1.1081364 / 1.1010798.
Black-phase porosity is 0.2229867 and outlet means are
1.3663346 / 1.4222948 / 1.3280578, with minima
1.1204013 / 1.1103679 / 1.1170569. Physical phase remains unconfirmed.
Unit voxel spacing is not a physical calibration.

The browser JS state/rendering check covers all dimensions, three fields,
three slice normals and a full 64³ preview without native browser automation.
This does not validate layout, accessibility or actual pointer interactions.
The embedded browser opened assets successfully according to HTTP logs, but
its automation timed out; no visual QA pass is claimed.

GPU execution, isolated per-algorithm memory benchmarking, multi-seed ML studies,
independent real-rock/lithology validation, uncertainty calibration, and public
service deployment remain outstanding research/engineering work. No measured
electrical or monetary cost is claimed. All changes remain local on the named
development branch; no remote commits or main-branch changes are performed.

Final validation: **61 Python tests passed**, plus the Node interface runtime
check, Python compilation, dependency consistency and whitespace checks. FMM
error decreases under refinement of a point-source Euclidean phantom. Custom
training datasets with only one parent specimen are rejected rather than split
into apparently independent patches. One dependency deprecation warning remains:
the installed Starlette version recommends `httpx2` instead of `httpx` for its
test client; current tests still pass with `httpx`.

## Stage 6: public playground and hosted demo preparation

Added `web/`, a buildless GitHub Pages playground with browser-side reference
BFS, weighted Dijkstra and first-order FMM in a module Web Worker. It supports
NPY/PNG/BMP/binary JSON input, segmentation, spacing/axis selection, graph paths,
distance/tortuosity fields, sampled 3D points, painting/undo, NPY mask download
and JSON results. Inputs remain local in browser mode. Twelve primary-source
reading links and four guided exercises are included. Three original Model300
slices and one explicitly labelled black-phase 48³ crop are published as examples;
the complete archive is not part of the public site.

Scientific verification: seven Node tests include 18 cross-language reference
cases, comparing every voxel against Python across dimensions, axes and spacing,
plus FMM refinement, phase handling, NPY endianness, malformed input and graph
path length. Real-browser checks verified 3D loading, fields/slice normal changes,
painting, undo, blocked channels and FMM; no console errors were observed.

The separate `public_api` provides bounded, CORS-enabled numerical demonstrations
for Vercel. It caps requests at 4 MiB, masks at 120000 voxels, FMM at 25000 voxels,
and response previews at 32 per axis. Graph requests use compiled SciPy after
validating the requested metric. Uploads are temporary, admission/rate limits are
per warm function instance, and the Vercel invocation limit is configured at 30 s.
This is not an authenticated research batch service or a globally enforced quota.
Seven public API tests pass; the combined Python suite now has **68 passing tests**.

Deployment uses the existing personal GitHub Pages repository, under `/tortuosity/`,
with its existing research project linking to the playground. The thesis repository
main remains untouched. Vercel accountless deployment is attempted separately;
its live/claim status must be verified, not inferred from deployment files.

Publication result: the personal-site Pages workflow completed successfully for
commit `ffe1d1781b3425a491498481ccd352de93729606`. The playground and gallery
asset returned HTTP 200. The research development source was published in
`bcf95005f2b786bfa94d3e64d2625a6fe65b2ee9`; the local checkout was synchronized
without modifying working files or the thesis main branch.

Vercel's temporary build reached READY after using a minimal deployment bundle
and the tested Python 3.14 generation. Its public health route returned HTTP 403
from the platform edge, so hosted numerical execution is not yet verified. The
frontend continues to default to fully functional browser computation, with no
preconfigured failing API URL. The owner must claim/link the temporary deployment
and repeat health/upload/CORS verification. No credentials or private claim URL
are committed. The temporary link's recorded expiry is 2026-11-28 16:30:50 EAT.

## Stage 7: editorial redesign and executable implementation notebook

At the user's request, the public site adopts an editorial direction informed by
Ai2's cream surfaces, deep teal sections, pink accents and large sans-serif type.
The contour artwork is original SVG illustration, not copied Ai2 imagery or a
physical CT reconstruction. Removed the personal research header, MSc subtitle,
“Scientific playground” heading, portfolio attribution under related research,
and the personal/MSc footer. The implementation link, publisher-access notice and
working scientific controls remain. Four metric explanations now distinguish
minimum/mean tortuosity, porosity and connectivity.

The user explicitly requested changes to the original notebook. Its prior bytes
are preserved at `archive/Geometric_tortuosity_calculation.original.ipynb`, matching
the initial development commit with SHA256
`8b624b140859629833f28a013b14481d768d3a8fa03ee1f719ae4718d9066bc8`.
The root notebook now calls the maintained package, removes Colab/fixed-path and
duplicate implementation assumptions, checks the corrected distance ratio and
disconnected states, demonstrates graph maps and paths, verifies FMM refinement,
analyzes a bounded Model300 crop, checks shared-input CPU axes, and measures
SciPy/Numba runtime and sampled RSS. The historical thesis document and repository
main branch are not changed. Added a `notebook` development extra.

Validation: 68 Python tests and seven browser-solver tests passed. All eight code
cells in the updated notebook executed successfully, with outputs saved. Jupyter
and Matplotlib runtime/profile state are kept in workspace scratch directories.
Real-browser checks covered a 1440 px desktop grid, a 390 px mobile viewport with
no horizontal overflow, the 48³ rock crop, field selection and slice normals.
No browser console errors were observed. Browser viewport overrides were reset.

## References used in implementation

- SciPy multi-source `min_only` Dijkstra: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.dijkstra.html
- scikit-fmm Eikonal equation and masked obstacles: https://scikit-fmm.readthedocs.io/en/master/
- PoreSpy finite-difference transport tortuosity: https://porespy.org/autoapi/porespy/simulations/tortuosity_fd.html
- OpenPNM transport simulation: https://openpnm.org/examples/tutorials/08_simulating_transport.html
