"""Uncompressed, quantized light fields for a detector behind the lens."""

from pathlib import Path
import struct

import numpy as np

import Util.Backend as Backend
from Raytracing.RayBatch import RayBatch


class LightfieldIO:
    """Accumulate rays and save the compact LFQ1 binary format (.lfb).

    Five fields per ray: x, y, dx/dz, dy/dz, irradiance=Cxx+Cyy. Wavelength
    is discarded; RGB is implicit in three consecutive channel blocks.
    Inputs are finite forward rays (dz>0), with channels 0, 1, 2 at column 11.
    Stored power includes upstream sampling/spectral weighting, without any
    extra detector response, cosine factor or exposure normalization.

    All values are little-endian. The 104-byte header is:
      byte 0:  'LFQ1' (four ASCII bytes, including format version)
      byte 4:  three uint32 RGB ray counts
      byte 16: float64 reference_z
      byte 24: five float64 field minima
      byte 64: five float64 quantization steps
    Payload: R, G, B blocks of row-major uint16[N, 5], exactly 10 bytes/ray.
    Decode each field as minimum + integer * step. A constant field has step
    zero. Rounding error is at most half a step before float32 decoding.
    No compression is used. Old CSV/NPZ files require explicit conversion.

    Read returns (rays, reference_z, channelCounts), with float32[N, 5] rays
    grouped by channel. The direction sign and polarization are not retained.
    Quantization bounds span all appended batches, so appending more rays
    and saving again can change previously saved quantized values.

    field = LightfieldIO(referenceZ=10.0)
    field.Append(firstBatch).Append(secondBatch)
    field.Save("scene.lfb")

    Append snapshots independent float32 CPU chunks. Save retains chunks and
    writes them individually, without concatenating the whole field in memory.
    Empty batches, including RayBatch(None), are supported.
    """

    _HEADER = struct.Struct("<4s3Id10d")

    def __init__(self, referenceZ: float):
        self._reference = float(referenceZ)
        self._groups = [[], [], []]

    def Append(self, raybatch: RayBatch):
        """Project a batch to the fixed reference plane; return self."""
        if raybatch.value is None:
            return self
        if Backend.backend_name == "cupy":
            values = Backend.backend.asnumpy(raybatch.value[:, :12])
        else:
            values = raybatch.value[:, :12]
        if not len(values):
            return self
        values = np.asarray(values, dtype=np.float64)
        if np.any(values[:, 5] == 0):
            raise ValueError("Parallel rays cannot be represented by finite slopes.")
        slopes = values[:, 3:5] / values[:, 5:6]
        rays = np.empty((len(values), 5), dtype=np.float32)
        rays[:, :2] = values[:, :2] + (self._reference - values[:, 2:3]) * slopes
        rays[:, 2:4] = slopes
        rays[:, 4] = values[:, 7] + values[:, 8]
        for channel, group in enumerate(self._groups):
            selected = rays[values[:, 11] == channel]
            if len(selected):
                group.append(selected)
        return self

    def Save(self, filePath: str | Path) -> Path:
        """Overwrite filePath with LFQ1 binary data, regardless of extension."""
        counts = [sum(len(chunk) for chunk in group) for group in self._groups]
        chunks = [chunk for group in self._groups for chunk in group]
        if chunks:
            minimum = np.min([chunk.min(axis=0) for chunk in chunks], axis=0).astype(np.float64)
            maximum = np.max([chunk.max(axis=0) for chunk in chunks], axis=0).astype(np.float64)
            step = (maximum - minimum) / 65535
        else:
            minimum = np.zeros(5)
            step = np.zeros(5)
        divisor = np.where(step == 0, 1, step)
        path = Path(filePath)
        with path.open("wb") as stream:
            stream.write(self._HEADER.pack(b"LFQ1", *counts, self._reference, *minimum, *step))
            for chunk in chunks:
                quantized = np.rint((chunk - minimum) / divisor).astype("<u2")
                stream.write(quantized.tobytes())
        return path

    @staticmethod
    def Write(raybatch: RayBatch, filePath: str | Path, referenceZ: float) -> Path:
        """Convenience method to append and save one batch."""
        return LightfieldIO(referenceZ).Append(raybatch).Save(filePath)

    @staticmethod
    def Read(filePath: str | Path):
        """Read LFQ1: return (float32[N,5] rays, reference_z, RGB counts)."""
        with Path(filePath).open("rb") as stream:
            header = LightfieldIO._HEADER.unpack(stream.read(LightfieldIO._HEADER.size))
            counts = np.asarray(header[1:4], dtype=np.uint32)
            minimum, step = np.asarray(header[5:10]), np.asarray(header[10:15])
            quantized = np.fromfile(stream, dtype="<u2", count=int(counts.sum()) * 5).reshape(-1, 5)
        rays = (minimum + quantized * step).astype(np.float32)
        return rays, header[4], counts
