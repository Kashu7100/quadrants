// Device functions that an OptiX raygen kernel (`@qd.kernel(optix=True)`) calls: the launch index and the trace op.
// Quadrants does not ship them compiled: they include NVIDIA's OptiX SDK headers (optix_device.h, which expands
// optixTrace and optixGetLaunchIndex into calls that only the OptiX compiler understands), so the user compiles this
// file against their copy of the SDK with `qd.optix.build_helper` into LLVM bitcode, which the CUDA codegen links into
// the kernel's module (runtime/cuda/optix_raygen.h).

#include <optix_device.h>

static __device__ __forceinline__ unsigned int float_bits(float f) {
  unsigned int u;
  __builtin_memcpy(&u, &f, sizeof(u));
  return u;
}

static __device__ __forceinline__ float bits_float(unsigned int u) {
  float f;
  __builtin_memcpy(&f, &u, sizeof(f));
  return f;
}

// The index of the loop iteration that this raygen thread runs: launch index x (one launch index per iteration).
extern "C" __device__ unsigned int optix_launch_index_x() {
  return optixGetLaunchIndex().x;
}

// optixTrace of one ray with SBT offset 0, stride 1, miss index 0 and one payload register, which starts as tmax and
// which the pipeline's closest-hit program sets to the hit distance (optixGetRayTmax). Returns the payload: the
// closest hit's distance, or tmax when the ray hits nothing in [tmin, tmax).
extern "C" __device__ float optix_trace_f32(unsigned long long handle,
                                            float ox,
                                            float oy,
                                            float oz,
                                            float dx,
                                            float dy,
                                            float dz,
                                            float tmin,
                                            float tmax,
                                            unsigned int flags) {
  unsigned int p0 = float_bits(tmax);
  optixTrace((OptixTraversableHandle)handle, make_float3(ox, oy, oz), make_float3(dx, dy, dz), tmin, tmax, 0.0f,
             OptixVisibilityMask(255), flags, 0u, 1u, 0u, p0);
  return bits_float(p0);
}
