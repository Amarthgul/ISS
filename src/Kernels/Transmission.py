"""Fused transmission on an aperture-filtered, private copy of the rays."""

import cupy as cp
from cupyx import jit

from . import Launch
from .Polarization import Dielectric
from .Refraction import Snell


@jit.rawkernel(mode="numpy")
def _Transmit(rays, points, normals, n1, n2, tir):
    i = jit.grid(1)
    if i >= rays.shape[0]:
        return
    x, y, z = rays[i, 3], rays[i, 4], rays[i, 5]
    nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
    if x*nx + y*ny + z*nz > 0:
        nx, ny, nz = -nx, -ny, -nz
    u, v, w, reflected = Snell(x, y, z, nx, ny, nz, n1[i], n2[i])
    tir[i] = reflected
    if reflected:
        return

    # RayBatch stores Cxx, Cyy, Cxy. The Jones map takes Cxx, Cxy, Cyy.
    state = Dielectric(rays[i, 7], rays[i, 9], rays[i, 8], x, y, z,
                       nx, ny, nz, u, v, w, n1[i], n2[i], False)
    rays[i, 7], rays[i, 9], rays[i, 8] = state
    rays[i, 0], rays[i, 1], rays[i, 2] = points[i, 0], points[i, 1], points[i, 2]
    rays[i, 3], rays[i, 4], rays[i, 5] = u, v, w


def Transmit(rays, points, normals, n1, n2):
    """Update non-TIR rows in place and preserve all wavelength, index and AOV columns."""
    tir = cp.empty(len(rays), dtype=cp.bool_)
    Launch(_Transmit, len(rays), rays, points, normals, n1, n2, tir)
    return rays[~tir], tir
