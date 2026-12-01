#include "quadrants/runtime/cuda/optix_raygen.h"

#include <mutex>
#include <unordered_map>

namespace quadrants::lang::optix_raygen {

namespace {
std::mutex mutex;
std::unordered_map<std::string, std::string> ptx_by_entry;
Launch last;
}  // namespace

void set_ptx(const std::string &entry, const std::string &ptx) {
  std::lock_guard<std::mutex> lock(mutex);
  ptx_by_entry[entry] = ptx;
}

std::string get_ptx(const std::string &entry) {
  std::lock_guard<std::mutex> lock(mutex);
  auto it = ptx_by_entry.find(entry);
  return it == ptx_by_entry.end() ? std::string() : it->second;
}

void set_last_launch(const Launch &launch) {
  std::lock_guard<std::mutex> lock(mutex);
  last = launch;
}

Launch last_launch() {
  std::lock_guard<std::mutex> lock(mutex);
  return last;
}

}  // namespace quadrants::lang::optix_raygen
