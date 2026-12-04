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

    Read(path) returns (rays, reference_z) as NumPy arrays. Polarization and
    original origins are lost. Export after polarization-dependent optics.

    Accumulate iterations on one fixed reference plane before saving::

        field = LightfieldIO(referenceZ=10.0)
        field.Append(firstBatch)
        field.Append(secondBatch)
        field.Save("scene.npz")
        rays, reference_z = LightfieldIO.Read("scene.npz")

    Append snapshots each batch into independent float32 CPU storage. Chunks
    remain in memory until the object is discarded. Save retains them for
    subsequent appends or saves. CSV writes chunks directly; NPZ joins them
    once at save time, temporarily requiring another full array in memory.

    Inputs include the color channel at index 11 and use the configured
    NumPy/CuPy backend and finite values whose
    projection and total power are representable as float32. Paths end in
    .csv or .npz. Empty batches, including RayBatch(None), are supported.
    """

    _COLUMNS = "x,y,dx,dy,dz,wavelength,irradiance,channel"

    def __init__(self, referenceZ: float):
        self._reference = np.asarray(referenceZ, dtype=np.float32)
        self._chunks = []

    def Append(self, raybatch: RayBatch):
        """Snapshot rays projected onto the object's fixed reference plane.

        Projection is p + ((referenceZ - p.z) / d.z) * d, including negative
        distances. Directions are unchanged. Parallel rays already on the
        plane retain their x/y; parallel rays off the plane cannot be projected.
        Returns self for chaining. The input batch is not modified or retained.
        """
        if raybatch.value is None:
            values = np.empty((0, 12))
        elif Backend.backend_name == "cupy":
            values = Backend.backend.asnumpy(raybatch.value[:, :12])
        else:
            values = raybatch.value[:, :12]
        values = np.asarray(values, dtype=np.float64)
        offset = float(self._reference) - values[:, 2]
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

        if len(rays):
            self._chunks.append(rays)
        return self

    def Save(self, filePath: str | Path) -> Path:
        """Write all appended rays in order, overwriting the destination."""
        path = Path(filePath)
        if path.suffix.lower() == ".npz":
            rays = (np.concatenate(self._chunks, axis=0) if self._chunks
                    else np.empty((0, 8), dtype=np.float32))
            with path.open("wb") as stream:
                np.savez(stream, rays=rays, reference_z=self._reference)
        else:
            with path.open("w", encoding="utf-8") as stream:
                stream.write(f"# reference_z,{float(self._reference):.9g}\n"
                             f"# {self._COLUMNS}\n")
                for rays in self._chunks:
                    np.savetxt(stream, rays, delimiter=",", fmt="%.9g")
        return path

    @staticmethod
    def Write(raybatch: RayBatch, filePath: str | Path, referenceZ: float) -> Path:
        """Convenience method to append and save a single batch."""
        return LightfieldIO(referenceZ).Append(raybatch).Save(filePath)

    @staticmethod
    def Read(filePath: str | Path):
        """Return (N-by-8 scalar rays, reference_z) as NumPy arrays."""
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

        return rays, reference
