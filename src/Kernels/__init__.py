"""Optional CuPy kernels for double-precision ray batches.

Select the backend before importing simulation modules. CUDA uses these
kernels when cupyx.jit is installed. Use set_backend("CUDA", use_jit=False)
for ordinary CuPy or set_backend("CPU") for NumPy. Only import the numerical
modules when Util.Backend.USE_JIT is true.
"""


def Launch(kernel, count, *args):
    """Run one thread per ray. Fully clipped batches need no launch."""
    if count:
        kernel(((count + 255) // 256,), (256,), args)
