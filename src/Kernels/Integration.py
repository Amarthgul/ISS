"""Channel-based detector coordinates and additive RGB deposition."""

import cupy as cp
from cupyx import jit

from . import Launch


@jit.rawkernel(mode="numpy")
def _Pixels(rays, z, pitch, width, height, pixels, valid):
    i = jit.grid(1)
    if i < rays.shape[0]:
        x = cp.floor(rays[i, 0]/pitch[0] + width*0.5)
        y = cp.floor(rays[i, 1]/pitch[0] + height*0.5)
        onPlane = cp.abs(rays[i, 2] - z[0]) <= 1e-8 + 1e-5*cp.abs(z[0])
        valid[i] = onPlane and x >= 0 and x < width and y >= 0 and y < height
        pixels[i, 0], pixels[i, 1] = cp.int64(x), cp.int64(y)


def DetectorPixels(rays, z, pitch, width, height):
    """Return in-bounds pixel coordinates and the corresponding input mask."""
    pixels = cp.empty((len(rays), 2), dtype=cp.int64)
    valid = cp.empty(len(rays), dtype=cp.bool_)
    Launch(_Pixels, len(rays), rays, cp.asarray(z).reshape(1), pitch.reshape(1),
           width, height, pixels, valid)
    return pixels[valid], valid


@jit.rawkernel(mode="numpy")
def _Deposit(pixels, channels, radiant, image):
    i = jit.grid(1)
    if i < pixels.shape[0]:
        c = channels[i]
        if c >= 0 and c < 3:
            jit.atomic_add(image, (pixels[i, 0], pixels[i, 1], c), radiant[i])


def DepositRGB(pixels, channels, radiant, width, height):
    """Accumulate weighted hits, including repeated hits at the same pixel."""
    image = cp.zeros((width, height, 3))
    Launch(_Deposit, len(pixels), pixels, channels, radiant, image)
    return image
