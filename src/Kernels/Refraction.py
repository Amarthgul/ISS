"""Snell refraction with a total-internal-reflection mask per incident ray."""

import cupy as cp
from cupyx import jit

from . import Launch
from .Vectors import Unit


@jit.rawkernel(device=True)
def Snell(x, y, z, nx, ny, nz, n1, n2):
    u, v, w = Unit(x, y, z)
    a, b, c = Unit(nx, ny, nz)
    ratio = n1/n2
    cosine = -(u*a + v*b + w*c)
    disc = 1.0 - ratio*ratio*(1.0 - cosine*cosine)
    scale = ratio*cosine - cp.sqrt(cp.maximum(disc, 0.0))
    return ratio*u + scale*a, ratio*v + scale*b, ratio*w + scale*c, disc < 0


@jit.rawkernel(mode="numpy")
def _Refract(incident, normal, n1, n2, outgoing, tir):
    i = jit.grid(1)
    if i < incident.shape[0]:
        result = Snell(incident[i, 0], incident[i, 1], incident[i, 2],
                       normal[i, 0], normal[i, 1], normal[i, 2], n1[i], n2[i])
        outgoing[i, 0], outgoing[i, 1], outgoing[i, 2], tir[i] = result


def Refract(incident, normal, n1, n2):
    outgoing = cp.empty_like(incident)
    tir = cp.empty(len(incident), dtype=cp.bool_)
    Launch(_Refract, len(incident), incident, normal, n1, n2, outgoing, tir)
    return outgoing[~tir], tir, None
