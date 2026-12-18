/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// NVTX injection library (load it with NVTX_INJECTION64_PATH) that times the NVTX ranges whose
// message starts with one of the prefixes given to nvtx_range_timer_watch(). It synchronizes the
// device when such a range opens and closes, so the times cover the GPU work issued inside it.
// See pq_algos_bench.cu for its use.

#include <nvtx3/nvToolsExt.h>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

struct nvtx_range_record {
  const char* name;
  double t0_ms;
  double t1_ms;
};

namespace {

struct open_range {
  bool watched;
  std::string name;
  double t0_ms;
};

std::mutex mutex;
std::vector<std::string> prefixes;
std::deque<std::string> names;
std::vector<nvtx_range_record> records;
thread_local std::vector<open_range> stack;

auto now_ms() -> double
{
  return std::chrono::duration<double, std::milli>(
           std::chrono::steady_clock::now().time_since_epoch())
    .count();
}

auto is_watched(const char* msg) -> bool
{
  std::lock_guard lock(mutex);
  for (auto& p : prefixes) {
    if (std::strncmp(msg, p.c_str(), p.size()) == 0) { return true; }
  }
  return false;
}

auto NVTX_API push_ex(nvtxDomainHandle_t, const nvtxEventAttributes_t* attr) -> int
{
  const char* msg =
    attr != nullptr && attr->messageType == NVTX_MESSAGE_TYPE_ASCII ? attr->message.ascii : "";
  open_range r{is_watched(msg), msg, 0.0};
  if (r.watched) {
    cudaDeviceSynchronize();
    r.t0_ms = now_ms();
  }
  stack.push_back(std::move(r));
  return static_cast<int>(stack.size()) - 1;
}

auto NVTX_API pop(nvtxDomainHandle_t) -> int
{
  if (stack.empty()) { return -1; }
  auto r = std::move(stack.back());
  stack.pop_back();
  if (r.watched) {
    cudaDeviceSynchronize();
    double t1 = now_ms();
    std::lock_guard lock(mutex);
    records.push_back({names.emplace_back(std::move(r.name)).c_str(), r.t0_ms, t1});
  }
  return static_cast<int>(stack.size());
}

}  // namespace

extern "C" {

/** Times the ranges matching the '|'-separated prefixes from now on and drops earlier records. */
void nvtx_range_timer_watch(const char* prefix_list)
{
  std::lock_guard lock(mutex);
  prefixes.clear();
  records.clear();
  names.clear();
  for (const char* s = prefix_list; *s != '\0';) {
    const char* e = std::strchr(s, '|');
    if (e == nullptr) { e = s + std::strlen(s); }
    if (e > s) { prefixes.emplace_back(s, e); }
    s = *e == '|' ? e + 1 : e;
  }
}

/** The ranges closed since the last nvtx_range_timer_watch(), valid until the next one. */
auto nvtx_range_timer_records(size_t* n) -> const nvtx_range_record*
{
  std::lock_guard lock(mutex);
  *n = records.size();
  return records.data();
}

auto InitializeInjectionNvtx2(NvtxGetExportTableFunc_t get_export_table) -> int
{
  auto* callbacks =
    static_cast<const NvtxExportTableCallbacks*>(get_export_table(NVTX_ETID_CALLBACKS));
  NvtxFunctionTable table = nullptr;
  unsigned int size       = 0;
  if (callbacks == nullptr ||
      callbacks->GetModuleFunctionTable(NVTX_CB_MODULE_CORE2, &table, &size) == 0 ||
      size <= NVTX_CBID_CORE2_DomainRangePop) {
    return 0;
  }
  *table[NVTX_CBID_CORE2_DomainRangePushEx] = reinterpret_cast<NvtxFunctionPointer>(push_ex);
  *table[NVTX_CBID_CORE2_DomainRangePop]    = reinterpret_cast<NvtxFunctionPointer>(pop);
  return 1;
}
}
