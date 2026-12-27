"""Even aspheres using the same signed proxy bracket as EvenAspheric."""

import cupy as cp
from cupyx import jit

from . import Launch
from .Intersections import Point, SphereRoots


@jit.rawkernel(device=True)
def _Proxy(x, y, z, u, v, w, radius):
    near, far, disc = SphereRoots(x, y, z, u, v, w, radius)
    t = far if radius*w < 0 else near
    return t, disc >= 0


@jit.rawkernel(device=True)
def _Residual(rays, i, t, vertexZ, radius, k, coeff):
    x = rays[i, 0] + t*rays[i, 3]
    y = rays[i, 1] + t*rays[i, 4]
    z = rays[i, 2] + t*rays[i, 5]
    r2 = x*x + y*y
    root = cp.sqrt(1.0 - (1.0 + k)*r2/(radius*radius))
    base = r2 / (radius*(1.0 + root))
    sag = 0.0
    power = r2
    for j in range(coeff.size):
        sag += coeff[j]*power
        power *= r2
    return z - (vertexZ + (base + sag))


@jit.rawkernel(device=True)
def _Slope(r, radius, k, coeff):
    r2 = r*r
    root = cp.sqrt(cp.maximum(0.0, 1.0 - (1.0 + k)*r2/(radius*radius)))
    slope = 0.0
    power = r
    for j in range(coeff.size):
        slope += 2.0*(j + 1)*coeff[j]*power
        power *= r2
    return r/(radius*root) + slope


@jit.rawkernel(mode="numpy")
def _Intersect(rays, front, back, proxyRadius, vertex, radius, conic, coeff, points, valid):
    i = jit.grid(1)
    if i >= rays.shape[0]:
        return
    x, y, z = rays[i, 0], rays[i, 1], rays[i, 2]
    u, v, w = rays[i, 3], rays[i, 4], rays[i, 5]
    t1, hit1 = _Proxy(x, y, z - front[2], u, v, w, proxyRadius[0])
    t2, hit2 = _Proxy(x, y, z - back[2], u, v, w, proxyRadius[0])
    lo = cp.minimum(t1, t2)
    hi = cp.maximum(t1, t2)
    if not (hit1 and hit2 and hi > lo):
        return

    z0, R, k = vertex[2], radius[0], conic[0]
    flo = _Residual(rays, i, lo, z0, R, k, coeff)
    fhi = _Residual(rays, i, hi, z0, R, k, coeff)
    if flo*fhi > 0:
        mid = 0.5*(lo + hi)
        fmid = _Residual(rays, i, mid, z0, R, k, coeff)
        if cp.abs(flo) > cp.abs(fhi):
            lo, flo = mid, fmid
        else:
            hi, fhi = mid, fmid
    if not (flo*fhi <= 0):
        return

    # One safeguarded Newton step, followed by six bisections.
    for step in range(7):
        t = 0.5*(lo + hi)
        if step == 0:
            px, py = x + t*u, y + t*v
            r = cp.sqrt(px*px + py*py)
            deriv = w
            if r > 0:
                deriv -= _Slope(r, R, k, coeff)*(px*u + py*v)/r
            if cp.abs(deriv) > 1e-9:
                proposed = t - _Residual(rays, i, t, z0, R, k, coeff)/deriv
                if proposed >= lo and proposed <= hi:
                    t = proposed
        ft = _Residual(rays, i, t, z0, R, k, coeff)
        if flo*ft <= 0:
            hi, fhi = t, ft
        else:
            lo, flo = t, ft

    span = fhi - flo
    root = lo - (hi - lo)*flo/(span if span != 0 else 1.0)
    valid[i] = cp.isfinite(root) and root > 0
    Point(rays, i, root, points)


def AsphericIntersection(rays, front, back, proxyRadius, vertex, radius, conic, coeff, apertureMask):
    points = cp.zeros((len(rays), 3))
    valid = cp.zeros(len(rays), dtype=cp.bool_)
    Launch(_Intersect, len(rays), rays, front, back, proxyRadius.reshape(1),
           vertex, radius.reshape(1), conic.reshape(1), coeff, points, valid)
    valid &= apertureMask(points)
    points = points[valid]
    return points, cp.zeros(len(points), dtype=cp.bool_), ~valid


@jit.rawkernel(mode="numpy")
def _Normal(points, radius, conic, coeff, normals):
    i = jit.grid(1)
    if i < points.shape[0]:
        x, y = points[i, 0], points[i, 1]
        r = cp.sqrt(x*x + y*y)
        slope = _Slope(r, radius[0], conic[0], coeff)
        nx = -slope*(x/cp.maximum(r, 1e-12))
        ny = -slope*(y/cp.maximum(r, 1e-12))
        inv = 1.0/cp.sqrt(nx*nx + ny*ny + 1.0)
        normals[i, 0] = nx*inv
        normals[i, 1] = ny*inv
        normals[i, 2] = inv


def AsphericNormal(points, radius, conic, coeff):
    normals = cp.empty_like(points)
    Launch(_Normal, len(points), points, radius.reshape(1), conic.reshape(1), coeff, normals)
    return normals
