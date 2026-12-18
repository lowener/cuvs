/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pq_encode_tile.hpp"

#include "pq_encode_planner.hpp"

#include <cuvs/detail/jit_lto/cutile_compat.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::detail {

namespace {

/** The encoders index with int32. */
constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
/** Rows per block of the encoders. */
constexpr int64_t kTileM = 128;
/** Bytes of staged rows and unpacked codes per launch, unless that is fewer than kMinChunkRows. */
constexpr int64_t kChunkBytes   = int64_t{64} << 20;
constexpr int64_t kMinChunkRows = 8192;

/** Calls f with a planner of the encoder of the plan. */
template <typename F>
auto visit_pq_encode_planner(const pq_encode_tile_plan& plan, F&& f)
{
  using tf32 = pq_encode_tf32;
  using x3   = pq_encode_3xtf32;
  if (!plan.wide_codes) {
    using code_t = uint8_t;
    if (plan.three_pass) {
      switch (plan.tile_k) {
        case 2: return f(PqEncodeTilePlanner<x3, code_t, 2, false>{});
        case 4: return f(PqEncodeTilePlanner<x3, code_t, 4, false>{});
        case 8: return f(PqEncodeTilePlanner<x3, code_t, 8, false>{});
      }
    } else if (plan.k_loop) {
      if (plan.tile_k == 32) { return f(PqEncodeTilePlanner<tf32, code_t, 32, true>{}); }
    } else {
      switch (plan.tile_k) {
        case 16: return f(PqEncodeTilePlanner<tf32, code_t, 16, false>{});
        case 32: return f(PqEncodeTilePlanner<tf32, code_t, 32, false>{});
      }
    }
  } else {
    using code_t = uint16_t;
    if (plan.three_pass) {
      switch (plan.tile_k) {
        case 4: return f(PqEncodeTilePlanner<x3, code_t, 4, false>{});
        case 8: return f(PqEncodeTilePlanner<x3, code_t, 8, false>{});
      }
    } else if (plan.k_loop) {
      if (plan.tile_k == 32) { return f(PqEncodeTilePlanner<tf32, code_t, 32, true>{}); }
    } else {
      switch (plan.tile_k) {
        case 16: return f(PqEncodeTilePlanner<tf32, code_t, 16, false>{});
        case 32: return f(PqEncodeTilePlanner<tf32, code_t, 32, false>{});
      }
    }
  }
  RAFT_FAIL("No cuTile PQ encoder for tile_k = %d", plan.tile_k);
}

/**
 * 3xTF32 for subspaces of up to 8 elements, where TF32 rounding picks a center that is not the
 * nearest for up to a few percent of the codes, and TF32 for the longer ones, where 3xTF32 would
 * cost about twice as much.
 */
pq_encode_tile_plan select_pq_encode_tile(uint32_t pq_dim, uint32_t pq_len, uint32_t pq_bits)
{
  pq_encode_tile_plan plan{};
  plan.pq_dim     = pq_dim;
  plan.pq_len     = pq_len;
  plan.pq_bits    = pq_bits;
  plan.wide_codes = pq_bits > 8;
  plan.n_centers =
    std::max<uint32_t>(1u << pq_bits, kPqEncodeTileN * kPqEncodeCenterTiles<uint8_t>);
  if (pq_len <= 8) {
    plan.three_pass = true;
    // Two-column K tiles are several times slower in the loop over a runtime number of center
    // tiles of the wide codes.
    plan.tile_k = pq_len <= 2 && !plan.wide_codes ? 2 : pq_len <= 4 ? 4 : 8;
  } else {
    plan.three_pass = false;
    plan.tile_k     = pq_len <= 16 ? 16 : 32;
    plan.k_loop     = pq_len > 32;
  }
  plan.aligned_inputs = pq_encode_aligned_inputs(plan.tile_k);
  return plan;
}

/** Elements between the subspaces of a row, and between the centers of a codebook, as read by the
 * encoder. */
uint32_t padded_len(const pq_encode_tile_plan& plan)
{
  return plan.aligned_inputs ? raft::round_up_safe<uint32_t>(plan.pq_len, 4) : plan.pq_len;
}

bool is_aligned_16(const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; }

/** x * x as the encoder squares it: from the TF32-rounded value. */
__device__ inline float tf32_square(float x)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  x = nvcuda::wmma::__float_to_tf32(x);
#endif
  return x * x;
}

/**
 * One thread per center of the codebooks of the encoder, see make_pq_encode_tile_codebooks().
 * Copies the center to `centers` with a stride of `stride` elements, if not null.
 */
RAFT_KERNEL prepare_codebooks_kernel(const float* pq_centers,
                                     uint32_t pq_dim,
                                     uint32_t pq_len,
                                     uint32_t n_book,
                                     uint32_t n_centers,
                                     uint32_t stride,
                                     bool three_pass,
                                     float* centers,
                                     float* center_norms)
{
  const uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= uint64_t{pq_dim} * n_centers) { return; }
  const uint64_t j = i / n_centers;
  const uint32_t c = i % n_centers;
  // A dummy center scores -2^125 against any row, which is exact in TF32 and lower than the score
  // x.c - |c|^2 / 2 of the nearest real center unless that center is about 2^62 away.
  float norm = c < n_book ? 0.0f : 0x1p126f;
  for (uint32_t k = 0; k < stride; k++) {
    const float v = c < n_book && k < pq_len ? pq_centers[(j * n_book + c) * pq_len + k] : 0.0f;
    if (centers != nullptr) { centers[i * stride + k] = v; }
    norm += three_pass ? v * v : tf32_square(v);
  }
  center_norms[i] = norm;
}

/**
 * Writes the n_subspaces subspaces of the rows minus their VQ centers, if any, ld elements apart
 * and padded with zeros. Every thread writes VecLen consecutive elements of a subspace. The staged
 * rows must have fewer than 2^32 elements.
 */
template <uint32_t VecLen>
RAFT_KERNEL stage_rows_kernel(const float* dataset,
                              uint32_t n_subspaces,
                              uint32_t pq_dim,
                              uint32_t pq_len,
                              uint32_t ld,
                              const float* vq_centers,
                              const uint32_t* vq_labels,
                              float* staged)
{
  const uint32_t vecs = ld / VecLen;
  const uint32_t i    = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_subspaces * vecs) { return; }
  const uint32_t s     = i / vecs;
  const uint32_t first = (i - s * vecs) * VecLen;
  const float* src     = dataset + uint64_t{s} * pq_len;
  const float* vq      = nullptr;
  if (vq_centers != nullptr) {
    const uint64_t label = vq_labels != nullptr ? vq_labels[s / pq_dim] : 0;
    vq                   = vq_centers + (label * pq_dim + s % pq_dim) * pq_len;
  }
  float v[VecLen];
#pragma unroll
  for (uint32_t q = 0; q < VecLen; q++) {
    const uint32_t k = first + q;
    v[q]             = k < pq_len ? src[k] - (vq != nullptr ? vq[k] : 0.0f) : 0.0f;
  }
  if constexpr (VecLen == 4) {
    reinterpret_cast<float4*>(staged)[i] = make_float4(v[0], v[1], v[2], v[3]);
  } else {
#pragma unroll
    for (uint32_t q = 0; q < VecLen; q++) {
      staged[uint64_t{i} * VecLen + q] = v[q];
    }
  }
}

/**
 * Packs codes [n_rows, pq_dim], with rows ld elements apart, into the pq_bits bitfield of
 * `codes` [n_rows, row_len]. Every thread packs 8 codes of a row, which fill pq_bits whole bytes.
 */
template <typename CodeT>
RAFT_KERNEL pack_codes_kernel(const CodeT* unpacked,
                              uint32_t ld,
                              int64_t n_rows,
                              uint32_t pq_dim,
                              uint32_t pq_bits,
                              uint8_t* codes,
                              uint32_t row_len)
{
  const uint32_t n_groups = raft::div_rounding_up_unsafe<uint32_t>(pq_dim, 8);
  const int64_t i         = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const int64_t row       = i / n_groups;
  const uint32_t first    = (i % n_groups) * 8;
  if (row >= n_rows) { return; }
  uint64_t bits[2] = {0, 0};
  for (uint32_t c = 0; c < 8 && first + c < pq_dim; c++) {
    const uint64_t code = unpacked[row * ld + first + c];
    const uint32_t bit  = c * pq_bits;
    bits[bit / 64] |= code << (bit % 64);
    if (bit % 64 + pq_bits > 64) { bits[1] |= code >> (64 - bit % 64); }
  }
  const uint32_t first_byte = first / 8 * pq_bits;
  const uint32_t end_byte   = std::min<uint32_t>(first_byte + pq_bits, row_len);
  for (uint32_t b = first_byte; b < end_byte; b++) {
    const uint32_t k         = b - first_byte;
    codes[row * row_len + b] = static_cast<uint8_t>(bits[k / 8] >> (8 * (k % 8)));
  }
}

/** An array as the encoder takes it: its pointer, shape, and strides. */
template <int Rank>
struct encoder_array {
  void* ptr;
  int32_t shape[Rank];
  int32_t stride[Rank];
};

/** A row-major array, of which the last dimension is contiguous and padded to ld elements. */
template <typename T, typename... Extents>
auto make_encoder_array(const T* ptr, int64_t ld, Extents... extents)
{
  constexpr int rank = sizeof...(Extents);
  encoder_array<rank> a{const_cast<T*>(ptr), {static_cast<int32_t>(extents)...}, {}};
  a.stride[rank - 1] = 1;
  for (int d = rank - 2; d >= 0; d--) {
    a.stride[d] = d == rank - 2 ? static_cast<int32_t>(ld) : a.stride[d + 1] * a.shape[d + 1];
  }
  return a;
}

void launch_encoder(raft::resources const& res,
                    const pq_encode_tile_plan& plan,
                    int64_t n_rows,
                    const encoder_array<3>& x,
                    const encoder_array<2>& vq,
                    const encoder_array<1>& labels,
                    const encoder_array<3>& centers,
                    const encoder_array<2>& norms,
                    const encoder_array<2>& codes,
                    bool use_vq)
{
  using i32         = int32_t;
  const i32 vq_flag = use_vq ? 1 : 0;
  const auto stream = raft::resource::get_cuda_stream(res);
  visit_pq_encode_planner(plan, [&](auto&& planner) {
    planner.add_entrypoint();
    auto launcher = planner.try_get_launcher();
    RAFT_EXPECTS(launcher != nullptr, "The cuTile PQ encoder is unavailable on this device");
    const int tile_m = planner.tile_config().tile_m;
    dim3 grid(raft::div_rounding_up_safe<int64_t>(n_rows, tile_m),
              raft::div_rounding_up_safe<uint32_t>(plan.pq_dim, kPqEncodeSubspaces),
              1);
    // Every array is passed as its pointer, shape, and strides.
    using kernel_t = void(void*,
                          i32,
                          i32,
                          i32,
                          i32,
                          i32,
                          i32,
                          void*,
                          i32,
                          i32,
                          i32,
                          i32,
                          void*,
                          i32,
                          i32,
                          void*,
                          i32,
                          i32,
                          i32,
                          i32,
                          i32,
                          i32,
                          void*,
                          i32,
                          i32,
                          i32,
                          i32,
                          void*,
                          i32,
                          i32,
                          i32,
                          i32,
                          i32);
    launcher->template dispatch<kernel_t>(stream.get(),
                                          grid,
                                          dim3(1, 1, 1),
                                          0,
                                          x.ptr,
                                          x.shape[0],
                                          x.shape[1],
                                          x.shape[2],
                                          x.stride[0],
                                          x.stride[1],
                                          x.stride[2],
                                          vq.ptr,
                                          vq.shape[0],
                                          vq.shape[1],
                                          vq.stride[0],
                                          vq.stride[1],
                                          labels.ptr,
                                          labels.shape[0],
                                          labels.stride[0],
                                          centers.ptr,
                                          centers.shape[0],
                                          centers.shape[1],
                                          centers.shape[2],
                                          centers.stride[0],
                                          centers.stride[1],
                                          centers.stride[2],
                                          norms.ptr,
                                          norms.shape[0],
                                          norms.shape[1],
                                          norms.stride[0],
                                          norms.stride[1],
                                          codes.ptr,
                                          codes.shape[0],
                                          codes.shape[1],
                                          codes.stride[0],
                                          codes.stride[1],
                                          vq_flag);
    RAFT_CUDA_TRY(cudaGetLastError());
  });
}

}  // namespace

std::optional<pq_encode_tile_plan> plan_pq_encode_tile(uint32_t pq_dim,
                                                       uint32_t pq_len,
                                                       uint32_t pq_bits)
{
  if (!cuvs::detail::jit_lto::cutile_launch_available_on_current_device()) { return std::nullopt; }
  if (pq_dim == 0 || pq_len == 0 || pq_bits < 4 || pq_bits > 16) { return std::nullopt; }
  // More than 2^10 centers on a line are closer together than the rounding of x.c - |c|^2 / 2 can
  // tell apart: 3xTF32 picks a center that is not the nearest for 2% of the codes at 10 bits, and
  // most of them at 16 bits.
  if (pq_len == 1 && pq_bits > 10) { return std::nullopt; }
  const auto plan     = select_pq_encode_tile(pq_dim, pq_len, pq_bits);
  const int64_t row   = int64_t{pq_dim} * padded_len(plan);
  const int64_t codes = raft::round_up_safe<int64_t>(pq_dim, 16);
  if (row * plan.n_centers > kMaxIndex || std::max(row, codes) > kMaxIndex / kTileM) {
    return std::nullopt;
  }
  const bool available = visit_pq_encode_planner(plan, [](auto&& planner) {
    planner.add_entrypoint();
    return planner.try_get_launcher() != nullptr;
  });
  if (!available) { return std::nullopt; }
  return plan;
}

pq_encode_tile_codebooks make_pq_encode_tile_codebooks(raft::resources const& res,
                                                       const pq_encode_tile_plan& plan,
                                                       const float* pq_centers)
{
  const uint32_t n_book = 1u << plan.pq_bits;
  const uint32_t stride = padded_len(plan);
  const bool copy       = plan.n_centers != n_book || stride != plan.pq_len ||
                    (plan.aligned_inputs && !is_aligned_16(pq_centers));
  const auto stream = raft::resource::get_cuda_stream(res);
  // A multiple of 256 centers, so that the copy of the codebooks after the norms is aligned.
  const size_t n = size_t{plan.pq_dim} * plan.n_centers;
  rmm::device_uvector<float> buffer(
    n + (copy ? n * stride : 0), stream, raft::resource::get_large_workspace_resource_ref(res));
  float* norms   = buffer.data();
  float* centers = copy ? buffer.data() + n : nullptr;
  pq_encode_tile_codebooks books{
    plan, std::move(buffer), copy ? centers : pq_centers, stride, norms};
  constexpr uint32_t kBlockSize = 256;
  prepare_codebooks_kernel<<<raft::div_rounding_up_safe<size_t>(n, kBlockSize),
                             kBlockSize,
                             0,
                             stream.get()>>>(pq_centers,
                                             plan.pq_dim,
                                             plan.pq_len,
                                             n_book,
                                             plan.n_centers,
                                             stride,
                                             plan.three_pass,
                                             centers,
                                             norms);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return books;
}

void pq_encode_tile(raft::resources const& res,
                    const pq_encode_tile_codebooks& books,
                    const float* dataset,
                    int64_t n_rows,
                    const float* vq_centers,
                    uint32_t n_vq_centers,
                    const uint32_t* vq_labels,
                    uint8_t* codes)
{
  if (n_rows == 0) { return; }
  const auto& plan      = books.plan;
  const uint32_t pq_dim = plan.pq_dim;
  const uint32_t pq_len = plan.pq_len;
  const int64_t dim     = int64_t{pq_dim} * pq_len;
  const uint32_t ld     = padded_len(plan);
  const bool use_vq     = n_vq_centers > 0;
  // The encoder subtracts the VQ centers from rows it reads in place, and the staging otherwise.
  const bool stage = (plan.aligned_inputs && (pq_len % 4 != 0 || !is_aligned_16(dataset) ||
                                              (use_vq && !is_aligned_16(vq_centers)))) ||
                     (use_vq && n_vq_centers > kMaxIndex / dim);
  const size_t code_size = plan.wide_codes ? sizeof(uint16_t) : sizeof(uint8_t);
  const uint32_t row_len = raft::div_rounding_up_safe<uint32_t>(pq_dim * plan.pq_bits, 8);
  const bool pack    = plan.pq_bits != 8 * code_size || pq_dim % 16 != 0 || !is_aligned_16(codes);
  const uint32_t ldc = pack ? raft::round_up_safe<uint32_t>(pq_dim, 16) : pq_dim;
  const int64_t staged_row = int64_t{pq_dim} * ld;
  const int64_t buffer_bytes =
    (stage ? staged_row * sizeof(float) : 0) + (pack ? ldc * code_size : 0);

  int64_t chunk = n_rows;
  if (buffer_bytes > 0) {
    chunk = std::min(chunk, std::max(kMinChunkRows, kChunkBytes / buffer_bytes));
  }
  chunk = std::min(chunk, kMaxIndex / std::max({dim, staged_row, int64_t{ldc}}));
  if (chunk < n_rows) { chunk = std::max(kTileM, chunk / kTileM * kTileM); }

  const auto stream = raft::resource::get_cuda_stream(res);
  const size_t staged_bytes =
    raft::round_up_safe<size_t>(stage ? chunk * staged_row * sizeof(float) : 0, 16);
  const size_t unpacked_bytes = pack ? chunk * ldc * code_size : 0;
  rmm::device_uvector<uint8_t> buffer(
    staged_bytes + unpacked_bytes, stream, raft::resource::get_workspace_resource_ref(res));
  auto* staged   = reinterpret_cast<float*>(buffer.data());
  auto* unpacked = buffer.data() + staged_bytes;
  const auto centers =
    make_encoder_array(books.centers, books.center_stride, pq_dim, plan.n_centers, pq_len);
  const auto norms = make_encoder_array(books.center_norms, plan.n_centers, pq_dim, plan.n_centers);
  // The staged rows have no VQ centers to subtract.
  const bool vq_in_place = use_vq && !stage;
  const auto vq          = vq_in_place ? make_encoder_array(vq_centers, dim, n_vq_centers, dim)
                                       : make_encoder_array<float>(nullptr, 0, 0, 0);
  constexpr uint32_t kBlockSize = 256;

  for (int64_t first = 0; first < n_rows; first += chunk) {
    const int64_t rows     = std::min(chunk, n_rows - first);
    const float* x         = dataset + first * dim;
    const uint32_t* labels = vq_labels != nullptr ? vq_labels + first : nullptr;
    uint8_t* out           = codes + first * row_len;
    if (stage) {
      const uint32_t n_subspaces = rows * pq_dim;
      const float* vq_ptr        = use_vq ? vq_centers : nullptr;
      auto launch_stage          = [&](auto kernel, uint32_t vec_len) {
        const auto n_threads = int64_t{n_subspaces} * ld / vec_len;
        const auto n_blocks  = raft::div_rounding_up_safe<int64_t>(n_threads, kBlockSize);
        kernel<<<n_blocks, kBlockSize, 0, stream.get()>>>(
          x, n_subspaces, pq_dim, pq_len, ld, vq_ptr, labels, staged);
      };
      if (ld % 4 == 0) {
        launch_stage(stage_rows_kernel<4>, 4);
      } else {
        launch_stage(stage_rows_kernel<1>, 1);
      }
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    launch_encoder(res,
                   plan,
                   rows,
                   stage ? make_encoder_array(staged, ld, rows, pq_dim, pq_len)
                         : make_encoder_array(x, pq_len, rows, pq_dim, pq_len),
                   vq,
                   vq_in_place && labels != nullptr ? make_encoder_array(labels, 1, rows)
                                                    : make_encoder_array<uint32_t>(nullptr, 1, 0),
                   centers,
                   norms,
                   make_encoder_array(pack ? unpacked : out, ldc, rows, pq_dim),
                   vq_in_place);
    if (!pack) { continue; }
    const auto n_threads = rows * raft::div_rounding_up_safe<uint32_t>(pq_dim, 8);
    const auto n_blocks  = raft::div_rounding_up_safe<int64_t>(n_threads, kBlockSize);
    if (plan.wide_codes) {
      pack_codes_kernel<<<n_blocks, kBlockSize, 0, stream.get()>>>(
        reinterpret_cast<const uint16_t*>(unpacked), ldc, rows, pq_dim, plan.pq_bits, out, row_len);
    } else {
      pack_codes_kernel<<<n_blocks, kBlockSize, 0, stream.get()>>>(
        unpacked, ldc, rows, pq_dim, plan.pq_bits, out, row_len);
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

}  // namespace cuvs::neighbors::detail
