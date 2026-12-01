// OptiX ray-generation tasks (prototype).
//
// A kernel whose `Kernel::optix_helper` names a helper bitcode file (`@qd.kernel(optix=True)`) compiles its range-for
// task into an OptiX raygen program instead of a CUDA kernel:
//   - the entry is `__raygen__<task name>` and takes no parameter; it calls the task function with the address of the
//     `.const` launch-parameter variable `quadrants_optix_params`, which holds the task's RuntimeContext;
//   - the loop index is the OptiX launch index x plus the loop's begin, one launch index per iteration, and indices at
//     or past the loop's end return at once (no grid-stride loop);
//   - the helper bitcode (python/quadrants/lang/optix_helper.cu, compiled against the OptiX SDK headers by the user)
//     defines `optix_launch_index_x` and the `optix_*` internal ops, such as `optix_trace_f32`.
// The JIT compiles each raygen into a PTX module of its own (`get_ptx`), apart from the CUDA module of the kernel's
// other tasks. At launch, the CUDA launcher runs the other tasks as usual and, in place of the raygen task, copies the
// RuntimeContext to a device buffer and records it (`last_launch`); the caller then launches its own OptiX pipeline
// with that buffer as the launch parameters, on the same stream.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace quadrants::lang::optix_raygen {

// The launch-parameter variable (OptixPipelineCompileOptions::pipelineLaunchParamsVariableName).
inline constexpr const char *kParamsName = "quadrants_optix_params";
// The raygen entry of a task is this prefix followed by the task's name.
inline constexpr const char *kEntryPrefix = "__raygen__";

struct Launch {
  std::string entry;            // raygen entry function, `__raygen__<task name>`
  std::uint64_t params{0};      // device address of the task's RuntimeContext
  std::size_t params_size{0};   // its size in bytes
};

// PTX of the module that holds the raygen `entry`, registered by the CUDA JIT; empty when none.
void set_ptx(const std::string &entry, const std::string &ptx);
std::string get_ptx(const std::string &entry);

// The raygen launch that the CUDA launcher prepared last.
void set_last_launch(const Launch &launch);
Launch last_launch();

}  // namespace quadrants::lang::optix_raygen
