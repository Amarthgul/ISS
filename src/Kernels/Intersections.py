"""Geometric hits in input order. The caller supplies its aperture policy."""

import cupy as cp
from cupyx import jit

from . import Launch


@jit.rawkernel(device=True)
def SphereRoots(x, y, z, u, v, w, radius):
    # Perpendicular distance avoids subtracting two squared object distances.
    a = u*u + v*v + w*w
    projection = x*u + y*v + z*w
    cx, cy, cz = y*w - z*v, z*u - x*w, x*v - y*u
    disc = a*radius*radius - (cx*cx + cy*cy + cz*cz)
    offset = cp.sqrt(cp.maximum(disc, 0.0))
    return (-offset - projection)/a, (offset - projection)/a, disc


@jit.rawkernel(device=True)
def Point(rays, i, t, points):
    points[i, 0] = rays[i, 0] + t * rays[i, 3]
    points[i, 1] = rays[i, 1] + t * rays[i, 4]
    points[i, 2] = rays[i, 2] + t * rays[i, 5]


@jit.rawkernel(mode="numpy")
def _Plane(rays, vertex, axis, points, valid):
    i = jit.grid(1)
    if i < rays.shape[0]:
        denom = rays[i, 3]*axis[0] + rays[i, 4]*axis[1] + rays[i, 5]*axis[2]
        parallel = cp.abs(denom) <= 1e-8
        t = ((vertex[0] - rays[i, 0])*axis[0] + (vertex[1] - rays[i, 1])*axis[1]
             + (vertex[2] - rays[i, 2])*axis[2]) / (1.0 if parallel else denom)
        valid[i] = not parallel and t >= 0
        Point(rays, i, t, points)


@jit.rawkernel(mode="numpy")
def _Sphere(rays, center, radius, points, hit, valid):
    i = jit.grid(1)
    if i < rays.shape[0]:
        x = rays[i, 0] - center[0]
        y = rays[i, 1] - center[1]
        z = rays[i, 2] - center[2]
        u, v, w = rays[i, 3], rays[i, 4], rays[i, 5]
        near, far, disc = SphereRoots(x, y, z, u, v, w, radius[0])
        hit[i] = disc > 0
        t = near if radius[0]*w > 0 else far
        valid[i] = disc > 0 and far >= 0
        Point(rays, i, t, points)


def PlaneIntersection(rays, vertex, axis, apertureMask):
    points = cp.empty((len(rays), 3))
    valid = cp.empty(len(rays), dtype=cp.bool_)
    Launch(_Plane, len(rays), rays, vertex, axis, points, valid)
    valid &= apertureMask(points)
    points = points[valid]
    return points, cp.zeros(len(points), dtype=cp.bool_), ~valid


def SphericalIntersection(rays, center, radius, apertureMask):
    points = cp.empty((len(rays), 3))
    hit = cp.empty(len(rays), dtype=cp.bool_)
    valid = cp.empty_like(hit)
    Launch(_Sphere, len(rays), rays, center, radius.reshape(1), points, hit, valid)
    valid &= apertureMask(points)
    # The legacy sphere placeholder counts real roots before aperture clipping.
    return points[valid], cp.zeros(int(cp.count_nonzero(hit)), dtype=cp.bool_), ~valid
