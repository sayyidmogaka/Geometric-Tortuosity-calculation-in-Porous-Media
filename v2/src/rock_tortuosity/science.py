"""Optional scientific-library comparisons with explicitly different definitions."""
import numpy as np
from .core import validate


def porespy_transport(mask, axis=0):
    """Finite-difference diffusive tortuosity, NOT shortest-path tortuosity."""
    import porespy as ps
    a, _ = validate(mask, axis)
    if a.ndim not in (2, 3):
        raise ValueError('PoreSpy transport comparison requires 2D or 3D')
    result = ps.simulations.tortuosity_fd(im=a, axis=axis)
    return dict(metric='diffusive_tortuosity', tortuosity=float(result.tortuosity),
        effective_porosity=float(result.effective_porosity),
        original_porosity=float(result.original_porosity),
        formation_factor=float(result.formation_factor),
        converged=bool(getattr(result, 'converged', True)))


def extract_network(mask, voxel_size=1.):
    """SNOW2 image network imported into OpenPNM; isotropic calibration only."""
    import porespy as ps
    import openpnm as op
    a, _ = validate(mask)
    if a.ndim != 3 or not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('Expected 3D mask and positive isotropic voxel size')
    result = ps.networks.snow2(phases=a, voxel_size=voxel_size,
                              boundary_width=0, parallel_kw=None)
    return op.io.network_from_porespy(result.network)
