"""`@qd.kernel(optix=True)` (prototype): the range-for compiles to an OptiX raygen whose PTX and launch
parameters reach Python, without launching it. The real helper includes the OptiX SDK's headers, which
these tests do not have; they compile a stand-in with the same functions (launch index 0, a trace that
misses) and check the codegen, not OptiX. Launching the raygen needs an OptiX pipeline, which the
caller owns (quadray's route-b branch tests that end to end)."""

import re
import shutil
import subprocess

import pytest

import quadrants as qd

from tests.helpers import test_utils

STAND_IN = r"""
#define __device__ __attribute__((device))
extern "C" __device__ unsigned int optix_launch_index_x() { return 0; }
extern "C" __device__ float optix_trace_f32(unsigned long long handle, float ox, float oy, float oz, float dx,
                                            float dy, float dz, float tmin, float tmax, unsigned int flags) {
  float t;
  asm("mov.f32 %0, %1;" : "=f"(t) : "f"(tmax));
  return t;
}
"""


@pytest.fixture
def stand_in_helper(tmp_path):
    clang = shutil.which("clang++")
    if clang is None:
        pytest.skip("clang++ not found")
    source = tmp_path / "helper.cu"
    source.write_text(STAND_IN)
    out = tmp_path / "helper.bc"
    cuda = ["-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_75", "-nocudainc", "-nocudalib", "-O3"]
    subprocess.run([clang, *cuda, "-emit-llvm", "-c", str(source), "-o", str(out)], check=True)
    qd.optix.set_helper(out)
    return out


@test_utils.test(arch=qd.cuda, offline_cache=False)
def test_optix_raygen_ptx_and_params(stand_in_helper):
    n = 100
    out = qd.ndarray(qd.f32, shape=(n,))

    @qd.kernel(optix=True)
    def fill(handle: qd.u64, out: qd.types.ndarray(dtype=qd.f32, ndim=1)):
        for i in range(out.shape[0]):
            out[i] = qd.optix.trace(handle, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, qd.cast(i, qd.f32), 0)

    out.fill(-1.0)
    fill(0, out)
    entry, params, size = qd.optix.last_launch()
    assert entry.startswith(qd.optix.ENTRY_PREFIX) and entry.endswith("range_for")
    assert params != 0 and size >= 48
    ptx = qd.optix.raygen_ptx(entry)
    assert re.search(rf"\.visible \.entry {entry}\(\)", ptx)
    assert re.search(rf"\.visible \.const \.align 8 \.b8 {qd.optix.PARAMS_NAME}\[{size}\]", ptx)
    # One launch index per iteration: no CUDA thread or block registers, no launch bounds.
    assert "%tid" not in ptx and "%ctaid" not in ptx and ".maxntid" not in ptx
    # The stand-in's float asm operands go through .f32 registers.
    assert re.search(r"\.reg \.f32 %qdf32_\d+;", ptx)
    # The range-for did not run as a CUDA kernel: the array is untouched.
    assert (out.to_numpy() == -1.0).all()


@test_utils.test(arch=qd.cuda, offline_cache=False)
def test_optix_raygen_rejects_two_loops(stand_in_helper):
    a = qd.ndarray(qd.f32, shape=(4,))

    @qd.kernel(optix=True)
    def two(a: qd.types.ndarray(dtype=qd.f32, ndim=1)):
        for i in range(4):
            a[i] = 1.0
        for i in range(4):
            a[i] = 2.0

    with pytest.raises(RuntimeError, match="one top-level range-for"):
        two(a)

