"""Three-component device arithmetic shared by the optical kernels."""

import cupy as cp
from cupyx import jit


@jit.rawkernel(device=True)
def Cross(x, y, z, u, v, w):
    return y*w - z*v, z*u - x*w, x*v - y*u


@jit.rawkernel(device=True)
def Unit(x, y, z):
    length = cp.sqrt(x*x + y*y + z*z)
    return x/length, y/length, z/length
