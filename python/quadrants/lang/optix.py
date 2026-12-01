"""OptiX raygen kernels (prototype, CUDA only).

``@qd.kernel(optix=True)`` compiles the kernel's top-level range-for loop into an OptiX ray-generation program
instead of a CUDA kernel, so that its iterations can call ``qd.optix.trace`` and run on the same threads as the RT
cores' traversal. Quadrants does not build or launch the OptiX pipeline: calling such a kernel runs its serial code
as usual and prepares the loop's launch parameters (its RuntimeContext, in device memory), and the caller then
launches its own pipeline, built from ``raygen_ptx(entry)`` and its own hit and miss programs, with
``pipelineLaunchParamsVariableName = PARAMS_NAME``, the parameters at ``last_launch()`` and a launch width of at least
the loop's trip count (iteration i runs at launch index x = i; the others return at once), on the stream the kernel ran
on.

The loop may not hold thread-local reductions, shared memory, barriers or warp operations, and the kernel holds at
most one top-level range-for. The trace op and the launch index come from ``optix_helper.cu``, which includes the OptiX
SDK's headers; build it once with ``build_helper`` and register it with ``set_helper`` before compiling such a kernel.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from quadrants._lib import core as _qd_core
from quadrants.lang import impl, ops
from quadrants.types import primitive_types

# The launch-parameter variable of a raygen module.
PARAMS_NAME = "quadrants_optix_params"
# A raygen's entry is this prefix followed by its task's name.
ENTRY_PREFIX = "__raygen__"
# The helper's source.
HELPER_SOURCE = Path(__file__).with_name("optix_helper.cu")

_helper: str | None = None


def build_helper(optix_include: str | os.PathLike, out: str | os.PathLike, *, clang: str | None = None) -> Path:
    """Compiles ``optix_helper.cu`` against the OptiX SDK headers in ``optix_include`` into LLVM bitcode at ``out``
    with clang (``clang`` or ``$QD_OPTIX_CLANG``, else ``clang++`` on PATH) and the CUDA toolkit at ``$CUDA_HOME``
    (default /usr/local/cuda). The bitcode holds NVIDIA's device code from the SDK headers: keep it out of anything
    you redistribute unless the SDK licence allows it."""
    clang = clang or os.environ.get("QD_OPTIX_CLANG") or shutil.which("clang++")
    if clang is None:
        raise RuntimeError("build_helper needs clang++ (set QD_OPTIX_CLANG)")
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    common = ["-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_75", f"--cuda-path={cuda}"]
    common += ["-Wno-unknown-cuda-version", "-std=c++17", "-O3", f"-I{optix_include}"]
    with tempfile.TemporaryDirectory() as tmp:
        text = Path(tmp) / "optix_helper.ll"
        subprocess.run([clang, *common, "-S", "-emit-llvm", str(HELPER_SOURCE), "-o", str(text)], check=True)
        subprocess.run([clang, "-c", "-emit-llvm", "-x", "ir", str(text), "-o", str(out)], check=True)
    return out


def set_helper(path: str | os.PathLike) -> None:
    """Registers the helper bitcode (``build_helper``) that later ``optix=True`` kernels link."""
    global _helper
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    _helper = str(path)


def helper() -> str:
    """The registered helper bitcode; raises when none is registered."""
    if _helper is None:
        raise RuntimeError("an optix=True kernel needs qd.optix.set_helper(path) first (see qd.optix.build_helper)")
    return _helper


def trace(handle, ox, oy, oz, dx, dy, dz, tmin, tmax, flags):
    """Inside an ``optix=True`` kernel: traces the ray (o, d) over [tmin, tmax) through the traversable ``handle``
    (u64) with OptiX ray ``flags`` (u32), SBT offset 0, stride 1, miss index 0, and returns the f32 distance that the
    pipeline's closest-hit program writes into payload register 0 (``optixGetRayTmax``), or tmax on a miss."""
    f32 = primitive_types.f32
    args = [ops.cast(handle, primitive_types.u64)]
    args += [ops.cast(v, f32) for v in (ox, oy, oz, dx, dy, dz, tmin, tmax)]
    args.append(ops.cast(flags, primitive_types.u32))
    return impl.call_internal("optix_trace_f32", *args, with_runtime_context=False)


def raygen_ptx(entry: str) -> str:
    """The PTX of the module that holds the raygen ``entry`` (from ``last_launch``), for optixModuleCreate."""
    ptx = _qd_core.optix_raygen_ptx(entry)
    if not ptx:
        raise KeyError(entry)
    return ptx.rstrip("\0")


def last_launch() -> tuple[str, int, int]:
    """(entry, params, size) of the raygen launch that the last ``optix=True`` kernel call prepared: its entry
    function, and the device address and byte size of its launch parameters."""
    entry, params, size = _qd_core.optix_last_launch()
    return entry, int(params), int(size)
