"""Portable scalar light fields for propagation to a detector without an analyzer."""

from itertools import chain
from pathlib import Path

import numpy as np

import Util.Backend as Backend
from Raytracing.RayBatch import RayBatch


class LightfieldIO:
    """Read/write scalar light fields as .csv or .npz files.

    Each row contains x, y, dx, dy, dz, wavelength (nm), irradiance, channel.
    Irradiance is the ray power weight Cxx + Cyy, matching RayBatch.Radiance
    and the detector without an analyzer. Sum it into the hit pixel's stored
    channel (RayBatch column 11), without redistributing by wavelength.
    Emission sampling and sensor response determine the ray's weight upstream;
    this I/O applies no additional spectral response or direction cosine.

    NPZ contains float32 arrays 'rays' (N, 8) and 'reference_z' (scalar).
    CSV contains the same float32 values as nine-significant-digit text,
    preceded by '# reference_z,<value>' and a commented column header.
    Coordinates retain their input units. Files must use this eight-column
    format; previous seven- or nine-column files must be regenerated.

    Read(path, asRB=False) returns (rays, reference_z) as NumPy arrays for
    direct scalar accumulation. Read(path) returns an (N, 12) RayBatch on
    the configured backend, with Cxx=Cyy=irradiance/2 and Cxy=0. Surface
    index is zero, RGB channel is restored, and there are no AOVs. Polarization and
    original origins are lost: recovered origins lie on the reference plane.
    Export after polarization-dependent optics for scalar refocusing.

    Inputs include the color channel at index 11 and use the configured
    NumPy/CuPy backend and finite values whose
    projection and total power are representable as float32. Paths end in
    .csv or .npz. Empty batches, including RayBatch(None), are supported.
    """

    _COLUMNS = "x,y,dx,dy,dz,wavelength,irradiance,channel"

    @staticmethod
    def Write(raybatch: RayBatch, filePath: str | Path, referenceZ: float) -> Path:
        """Project onto the float32 reference plane and save without mutation.

        Projection is p + ((referenceZ - p.z) / d.z) * d, including negative
        distances. Directions are unchanged. Parallel rays already on the
        plane retain their x/y; parallel rays off the plane cannot be projected.
        """
        path = Path(filePath)
        reference = np.asarray(referenceZ, dtype=np.float32)
        if raybatch.value is None:
            values = np.empty((0, 12))
        elif Backend.backend_name == "cupy":
            values = Backend.backend.asnumpy(raybatch.value[:, :12])
        else:
            values = raybatch.value[:, :12]
        values = np.asarray(values, dtype=np.float64)
        offset = float(reference) - values[:, 2]
        parallel = values[:, 5] == 0
        if np.any(parallel & (offset != 0)):
            raise ValueError("Rays parallel to the reference plane cannot be projected.")
        distance = np.divide(offset, values[:, 5],
                             out=np.zeros_like(offset), where=~parallel)
        rays = np.empty((len(values), 8), dtype=np.float32)
        rays[:, :2] = values[:, :2] + distance[:, None] * values[:, 3:5]
        rays[:, 2:6] = values[:, 3:7]
        rays[:, 6] = values[:, 7] + values[:, 8]
        rays[:, 7] = values[:, 11]

        if path.suffix.lower() == ".npz":
            with path.open("wb") as stream:
                np.savez(stream, rays=rays, reference_z=reference)
        else:
            header = f"reference_z,{float(reference):.9g}\n{LightfieldIO._COLUMNS}"
            np.savetxt(path, rays, delimiter=",", fmt="%.9g", header=header,
                       encoding="utf-8")
        return path

    @staticmethod
    def Read(filePath: str | Path, asRB: bool = True):
        """Return a RayBatch, or (N-by-8 scalar rays, reference_z) if asRB=False."""
        path = Path(filePath)
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                reference = archive["reference_z"]
                rays = archive["rays"]
        else:
            with path.open("r", encoding="utf-8") as stream:
                reference = np.asarray(stream.readline().split(",")[1], dtype=np.float32)
                stream.readline()  # Column header.
                first = stream.readline()
                if first:
                    rays = np.loadtxt(chain((first,), stream), delimiter=",",
                                      dtype=np.float32, ndmin=2)
                else:
                    rays = np.empty((0, 8), dtype=np.float32)

        if not asRB:
            return rays, reference
        values = np.zeros((len(rays), 12), dtype=np.float32)
        values[:, :2] = rays[:, :2]
        values[:, 2] = reference
        values[:, 3:7] = rays[:, 2:6]
        values[:, 7:9] = rays[:, 6:7] * 0.5
        values[:, 11] = rays[:, 7]
        return RayBatch(Backend.backend.asarray(values))
