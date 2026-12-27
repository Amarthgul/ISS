"""Real dielectric coherency in the canonical transverse frame."""

import cupy as cp
from cupyx import jit

from . import Launch
from .Vectors import Cross, Unit


@jit.rawkernel(device=True)
def _Axis(x, y, z):
    # Preserve argmin's first-axis tie break, including axial rays.
    if cp.abs(x) <= cp.abs(y) and cp.abs(x) <= cp.abs(z):
        return Unit(1.0 - x*x, -x*y, -x*z)
    if cp.abs(y) <= cp.abs(z):
        return Unit(-y*x, 1.0 - y*y, -y*z)
    return Unit(-z*x, -z*y, 1.0 - z*z)


@jit.rawkernel(device=True)
def _Projection(x, y, z, sx, sy, sz):
    # Components of s and p in the ray's canonical transverse frame.
    ax, ay, az = _Axis(x, y, z)
    bx, by, bz = Cross(x, y, z, ax, ay, az)
    px, py, pz = Cross(x, y, z, sx, sy, sz)
    return (sx*ax + sy*ay + sz*az, sx*bx + sy*by + sz*bz,
            px*ax + py*ay + pz*az, px*bx + py*by + pz*bz)


@jit.rawkernel(device=True)
def _Amplitudes(ci, n1, n2, reflection):
    ratio = n1/n2
    disc = 1.0 - ratio*ratio*(1.0 - ci*ci)
    if disc < 0:
        rs, rp = 1.0, 1.0
    elif n1 == n2:
        rs, rp = 0.0, 0.0
    else:
        ct = cp.sqrt(disc)
        rs = (n1*ci - n2*ct)/(n1*ci + n2*ct)
        rp = (n2*ci - n1*ct)/(n2*ci + n1*ct)
    if reflection:
        return rs, rp
    return cp.sqrt(cp.maximum(1.0 - rs*rs, 0.0)), cp.sqrt(cp.maximum(1.0 - rp*rp, 0.0))


@jit.rawkernel(device=True)
def Dielectric(a, b, c, x, y, z, nx, ny, nz, u, v, w, n1, n2, reflection):
    ci = cp.minimum(cp.abs(x*nx + y*ny + z*nz), 1.0)
    ampS, ampP = _Amplitudes(ci, n1, n2, reflection)
    sx, sy, sz = Cross(x, y, z, nx, ny, nz)
    if sx*sx + sy*sy + sz*sz <= 1e-24:
        sx, sy, sz = _Axis(x, y, z)
    else:
        sx, sy, sz = Unit(sx, sy, sz)

    siX, siY, piX, piY = _Projection(x, y, z, sx, sy, sz)
    soX, soY, poX, poY = _Projection(u, v, w, sx, sy, sz)
    j00 = ampS*soX*siX + ampP*poX*piX
    j01 = ampS*soX*siY + ampP*poX*piY
    j10 = ampS*soY*siX + ampP*poY*piX
    j11 = ampS*soY*siY + ampP*poY*piY
    return (j00*j00*a + 2*j00*j01*b + j01*j01*c,
            j00*j10*a + (j00*j11 + j01*j10)*b + j01*j11*c,
            j10*j10*a + 2*j10*j11*b + j11*j11*c)


@jit.rawkernel(mode="numpy")
def _Coherency(terms, incident, normal, outgoing, n1, n2, reflection, result):
    i = jit.grid(1)
    if i < terms.shape[0]:
        state = Dielectric(terms[i, 0], terms[i, 1], terms[i, 2],
                           incident[i, 0], incident[i, 1], incident[i, 2],
                           normal[i, 0], normal[i, 1], normal[i, 2],
                           outgoing[i, 0], outgoing[i, 1], outgoing[i, 2],
                           n1[i], n2[i], reflection)
        result[i, 0], result[i, 1], result[i, 2] = state


def DielectricCoherency(terms, incident, normal, outgoing, n_in, n_out, reflection=False):
    """Accept scalar or per-ray indices, like Raytracing.Polarization."""
    count = len(terms)
    n1 = cp.broadcast_to(cp.asarray(n_in), (count,))
    n2 = cp.broadcast_to(cp.asarray(n_out), (count,))
    result = cp.empty_like(terms)
    Launch(_Coherency, count, terms, incident, normal, outgoing, n1, n2, reflection, result)
    return result
