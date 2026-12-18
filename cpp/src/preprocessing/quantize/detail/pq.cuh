/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../../neighbors/detail/vpq_dataset.cuh"
#include "pq_codepacking.cuh"  // pq_bits-bitfield

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <raft/core/operators.hpp>
#include <raft/matrix/init.cuh>
#include <raft/util/cudart_utils.hpp>

#include "../../../cluster/kmeans_balanced.cuh"

#include <algorithm>

namespace cuvs::preprocessing::quantize::pq::detail {

// Default balanced k-means iterations when `n_iters` is zero; the batched k-means gets a few more,
// much cheaper, iterations to about match the quality of the per-subspace loop (see pq.hpp).
constexpr uint32_t kDefaultKmeansNIters        = 20;
constexpr uint32_t kDefaultBatchedKmeansNIters = 25;

inline bool use_batched_kmeans(const cuvs::preprocessing::quantize::pq::params& params,
                               int64_t pq_len)
{
  // ponytail: the batched path keeps a subspace's centers in shared memory and its rows in
  // registers, so it covers pq_bits <= 8 and pq_len <= 16 with SizeSorted balanced k-means; larger
  // codebooks, regular k-means and Random donors use the per-subspace loop.
  const auto* kp = std::get_if<cuvs::cluster::kmeans::balanced_params>(&params.kmeans_params);
  return params.use_batched_kmeans && params.use_subspaces && kp != nullptr &&
         !kp->is_packed_binary &&
         kp->donor_selection == cuvs::cluster::kmeans::balanced_donor_selection::SizeSorted &&
         params.pq_bits <= 8 && pq_len <= 16;
}

inline void fill_missing_params_heuristics(cuvs::preprocessing::quantize::pq::params& params,
                                           size_t n_rows,
                                           size_t dim)
{
  if (params.pq_dim == 0) { params.pq_dim = raft::div_rounding_up_safe(dim, size_t{4}); }
  if (params.vq_n_centers == 0) {
    params.vq_n_centers = raft::round_up_safe<uint32_t>(std::sqrt(n_rows), 8);
  }
  auto* kp = std::get_if<cuvs::cluster::kmeans::balanced_params>(&params.kmeans_params);
  if (kp != nullptr && kp->n_iters == 0) {
    kp->n_iters =
      use_batched_kmeans(params, raft::div_rounding_up_safe<int64_t>(dim, params.pq_dim))
        ? kDefaultBatchedKmeansNIters
        : kDefaultKmeansNIters;
  }
}

inline bool is_balanced_kmeans(const cuvs::preprocessing::quantize::pq::params& params)
{
  return std::holds_alternative<cuvs::cluster::kmeans::balanced_params>(params.kmeans_params);
}

inline uint32_t get_kmeans_n_iters(const cuvs::preprocessing::quantize::pq::params& params)
{
  return std::visit(
    [](const auto& kp) -> uint32_t {
      using kmeans_type = std::decay_t<decltype(kp)>;
      if constexpr (std::is_same_v<kmeans_type, cuvs::cluster::kmeans::balanced_params>) {
        return kp.n_iters;
      } else {
        return static_cast<uint32_t>(kp.max_iter);
      }
    },
    params.kmeans_params);
}

inline cuvs::distance::DistanceType get_kmeans_metric(
  const cuvs::preprocessing::quantize::pq::params& params)
{
  return std::visit([](const auto& kp) -> cuvs::distance::DistanceType { return kp.metric; },
                    params.kmeans_params);
}

inline auto to_vpq_params(const cuvs::preprocessing::quantize::pq::params& params)
  -> cuvs::neighbors::vpq_params
{
  auto kmeans_type = is_balanced_kmeans(params) ? cuvs::cluster::kmeans::kmeans_type::KMeansBalanced
                                                : cuvs::cluster::kmeans::kmeans_type::KMeans;
  return cuvs::neighbors::vpq_params{
    .pq_bits                         = params.pq_bits,
    .pq_dim                          = params.pq_dim,
    .vq_n_centers                    = params.vq_n_centers,
    .kmeans_n_iters                  = get_kmeans_n_iters(params),
    .vq_kmeans_trainset_fraction     = 1.0,
    .pq_kmeans_trainset_fraction     = 1.0,
    .pq_kmeans_type                  = kmeans_type,
    .max_train_points_per_pq_code    = params.max_train_points_per_pq_code,
    .max_train_points_per_vq_cluster = params.max_train_points_per_vq_cluster};
}

/*
 * Batched balanced k-means: trains the codebooks of all `pq_dim` subspaces at once, with the same
 * algorithm as `kmeans_balanced::helpers::build_clusters` (labels initialized to `row % n_centers`,
 * EM iterations, SizeSorted rebalancing with the balancing-pullback extra iterations) run
 * independently per subspace. The trainset stays row-major [n_rows, dim]; subspace m is the column
 * slice [m * PqLen, (m + 1) * PqLen). One assign kernel per iteration labels every (row, subspace)
 * against shared-memory centers and accumulates the cluster sums/sizes; one update kernel per
 * iteration computes the centers and rebalances them, one block per subspace.
 */
constexpr uint32_t kBatchedKmeansBlockSize = 256;

template <int PqLen>
constexpr int batched_kmeans_rows_per_thread()
{
  return PqLen == 1 ? 4 : PqLen == 2 ? 8 : PqLen <= 8 ? 4 : 2;
}

// Per center in shared memory: {||c||^2, -2 c_0, ..., -2 c_{PqLen-1}}, padded to float4.
template <int PqLen>
constexpr int batched_kmeans_center_stride()
{
  return (PqLen + 4) / 4 * 4;
}

template <int PqLen>
constexpr size_t batched_kmeans_assign_smem(uint32_t n_centers)
{
  return n_centers * (batched_kmeans_center_stride<PqLen>() + PqLen) * sizeof(float) +
         n_centers * (sizeof(uint32_t) + sizeof(int64_t));
}

template <int PqLen, typename T>
__launch_bounds__(kBatchedKmeansBlockSize) RAFT_KERNEL
  batched_kmeans_assign_kernel(const T* __restrict__ dataset,  // [n_rows, dim]
                               int64_t n_rows,
                               int64_t dim,
                               uint32_t n_centers,
                               const float* __restrict__ centers,     // [pq_dim, n_centers, PqLen]
                               float* __restrict__ sums,              // [pq_dim, n_centers, PqLen]
                               uint32_t* __restrict__ sizes,          // [pq_dim, n_centers]
                               int64_t* __restrict__ donor_rows,      // [pq_dim, n_centers]
                               const uint32_t* __restrict__ n_iters,  // [pq_dim]
                               int iter,  // -1: initial labels `row % n_centers`
                               int64_t rows_per_block)
{
  constexpr int kStride = batched_kmeans_center_stride<PqLen>();
  constexpr int kRows   = batched_kmeans_rows_per_thread<PqLen>();
  const uint32_t m      = blockIdx.x;
  if (iter >= 0 && static_cast<uint32_t>(iter) >= n_iters[m]) { return; }

  extern __shared__ float4 smem_assign[];
  float* s_centers   = reinterpret_cast<float*>(smem_assign);  // [n_centers, kStride]
  float* s_sums      = s_centers + n_centers * kStride;  // [PqLen, n_centers]: no bank conflicts
  auto* s_donors     = reinterpret_cast<int64_t*>(s_sums + n_centers * PqLen);
  uint32_t* s_sizes  = reinterpret_cast<uint32_t*>(s_donors + n_centers);
  const float* c_ptr = centers + size_t{m} * n_centers * PqLen;
  // PqLen == 1 reuses s_centers as [sorted-center midpoints | sorted centers | their indices].
  float* s_sorted = s_centers + n_centers;
  auto* s_order   = reinterpret_cast<uint32_t*>(s_sorted + n_centers);
  for (uint32_t c = threadIdx.x; c < n_centers; c += blockDim.x) {
    if constexpr (PqLen == 1) {
      s_centers[c] = c_ptr[c];
      s_sums[c]    = 0.0f;
    } else {
      float norm = 0.0f;
#pragma unroll
      for (int k = 0; k < kStride - 1; k++) {
        float v = k < PqLen ? c_ptr[c * PqLen + k] : 0.0f;
        norm += v * v;
        s_centers[c * kStride + 1 + k] = -2.0f * v;
        if (k < PqLen) { s_sums[k * n_centers + c] = 0.0f; }
      }
      s_centers[c * kStride] = norm;
    }
    s_sizes[c] = 0;
  }
  __syncthreads();
  if constexpr (PqLen == 1) {
    // ponytail: O(n_centers^2) rank sort per block, fine for n_centers <= 256.
    for (uint32_t c = threadIdx.x; c < n_centers; c += blockDim.x) {
      const float v = s_centers[c];
      uint32_t rank = 0;
      for (uint32_t j = 0; j < n_centers; j++) {
        const float u = s_centers[j];
        rank += u < v || (u == v && j < c);
      }
      s_sorted[rank] = v;
      s_order[rank]  = c;
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i + 1 < n_centers; i += blockDim.x) {
      s_centers[i] = 0.5f * (s_sorted[i] + s_sorted[i + 1]);
    }
    __syncthreads();
  }

  // ponytail: the argmin packs (distance, index) into one int, keeping the distance's sign,
  // exponent and top 23 - pq_bits mantissa bits; closer ties are broken by the lower index.
  const uint32_t index_mask = n_centers - 1;  // n_centers is a power of two
  const int64_t row_begin   = int64_t{blockIdx.y} * rows_per_block;
  const int64_t row_end     = std::min(n_rows, row_begin + rows_per_block);
  const int64_t n_valid     = dim - int64_t{m} * PqLen;  // components past `dim` are zero padding
  for (int64_t base = row_begin + threadIdx.x; base < row_end; base += kRows * blockDim.x) {
    float x[kRows][PqLen];
    float x_norm[kRows];
    int32_t key[kRows];
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      const int64_t row = base + r * blockDim.x;
      const T* x_ptr    = dataset + row * dim + m * PqLen;
      x_norm[r]         = 0.0f;
#pragma unroll
      for (int k = 0; k < PqLen; k++) {
        x[r][k] = row < row_end && k < n_valid ? static_cast<float>(x_ptr[k]) : 0.0f;
        x_norm[r] += x[r][k] * x[r][k];
      }
      key[r] =
        iter < 0 ? static_cast<int32_t>(row % n_centers) : std::numeric_limits<int32_t>::max();
    }
    if constexpr (PqLen == 1) {
      // ponytail: 1-D nearest center by binary search over the fp32 midpoints. A row exactly on a
      // midpoint goes to the upper center and equal centers resolve to the highest index.
      uint32_t pos[kRows] = {};
      for (uint32_t step = (iter >= 0 ? n_centers / 2 : 0); step > 0; step /= 2) {
#pragma unroll
        for (int r = 0; r < kRows; r++) {
          pos[r] += s_centers[pos[r] + step - 1] < x[r][0] ? step : 0;
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (iter >= 0) { key[r] = s_order[pos[r]]; }
      }
    }
    // Two centers per step for the three-way integer min (VIMNMX3 on sm_90).
    for (uint32_t c = 0; c < (PqLen > 1 && iter >= 0 ? n_centers : 0); c += 2) {
      int32_t pair_keys[2][kRows];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        float4 cv[kStride / 4];
#pragma unroll
        for (int k = 0; k < kStride / 4; k++) {
          cv[k] = reinterpret_cast<const float4*>(s_centers + (c + h) * kStride)[k];
        }
        auto cval = [&cv](int i) {
          const float4& v = cv[i / 4];
          return i % 4 == 0 ? v.x : i % 4 == 1 ? v.y : i % 4 == 2 ? v.z : v.w;
        };
#pragma unroll
        for (int r = 0; r < kRows; r++) {
          float d = cval(0) + x_norm[r];
#pragma unroll
          for (int k = 0; k < PqLen; k++) {
            d = fmaf(x[r][k], cval(1 + k), d);
          }
          pair_keys[h][r] = (__float_as_int(d) & ~index_mask) | (c + h);
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        key[r] = __vimin3_s32(key[r], pair_keys[0][r], pair_keys[1][r]);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      const int64_t row    = base + r * blockDim.x;
      const uint32_t label = key[r] & index_mask;
      if (row < row_end) {
#pragma unroll
        for (int k = 0; k < PqLen; k++) {
          atomicAdd(s_sums + k * n_centers + label, x[r][k]);
        }
        atomicAdd(s_sizes + label, 1u);
        s_donors[label] = row;  // any member of the cluster is a valid donor point
      }
    }
  }
  __syncthreads();

  for (uint32_t c = threadIdx.x; c < n_centers; c += blockDim.x) {
    const uint32_t size = s_sizes[c];
    if (size == 0) { continue; }
    const size_t mc = size_t{m} * n_centers + c;
    atomicAdd(sizes + mc, size);
#pragma unroll
    for (int k = 0; k < PqLen; k++) {
      atomicAdd(sums + mc * PqLen + k, s_sums[k * n_centers + c]);
    }
    donor_rows[mc] = s_donors[c];
  }
}

template <typename T>
__launch_bounds__(kBatchedKmeansBlockSize) RAFT_KERNEL
  batched_kmeans_update_kernel(const T* __restrict__ dataset,  // [n_rows, dim]
                               int64_t dim,
                               uint32_t pq_len,
                               uint32_t n_centers,
                               float* __restrict__ centers,   // [pq_dim, n_centers, pq_len]
                               float* __restrict__ sums,      // [pq_dim, n_centers, pq_len]
                               uint32_t* __restrict__ sizes,  // [pq_dim, n_centers]
                               const int64_t* __restrict__ donor_rows,    // [pq_dim, n_centers]
                               uint32_t* __restrict__ n_iters,            // [pq_dim]
                               uint32_t* __restrict__ balancing_counter,  // [pq_dim]
                               int iter,
                               float lower_threshold,
                               float upper_threshold,
                               float centroid_offset)
{
  const uint32_t m = blockIdx.x;
  if (iter >= 0 && static_cast<uint32_t>(iter) >= n_iters[m]) { return; }
  extern __shared__ uint32_t smem_update[];
  uint32_t* s_sizes  = smem_update;              // [n_centers]
  uint32_t* s_sorted = smem_update + n_centers;  // [n_centers]
  float* c_ptr       = centers + size_t{m} * n_centers * pq_len;
  float* sum_ptr     = sums + size_t{m} * n_centers * pq_len;
  uint32_t* size_ptr = sizes + size_t{m} * n_centers;

  // M-step; empty clusters get a zero center as in `calc_centers_and_sizes` (div_checkzero_op).
  for (uint32_t c = threadIdx.x; c < n_centers; c += blockDim.x) {
    const uint32_t size = size_ptr[c];
    s_sizes[c]          = size;
    size_ptr[c]         = 0;
    for (uint32_t k = 0; k < pq_len; k++) {
      c_ptr[c * pq_len + k]   = size == 0 ? 0.0f : sum_ptr[c * pq_len + k] / size;
      sum_ptr[c * pq_len + k] = 0.0f;
    }
  }
  __syncthreads();
  // Rebalance before the next iteration, as `adjust_centers` (SizeSorted) does.
  if (iter < 0 || static_cast<uint32_t>(iter) + 1 >= n_iters[m]) { return; }

  // ponytail: O(n_centers^2) rank sort by (size, index), fine for n_centers <= 256.
  for (uint32_t c = threadIdx.x; c < n_centers; c += blockDim.x) {
    const uint32_t size = s_sizes[c];
    uint32_t rank       = 0;
    for (uint32_t j = 0; j < n_centers; j++) {
      rank += s_sizes[j] < size || (s_sizes[j] == size && j < c);
    }
    s_sorted[rank] = c;
  }
  __syncthreads();

  // Pairs (smallest, largest) needing a move form a prefix of the sorted order, so testing every
  // pair is equivalent to the sequential scan with `break` in `adjust_centers`.
  bool adjusted = false;
  for (uint32_t p = threadIdx.x; p < n_centers / 2; p += blockDim.x) {
    const uint32_t small      = s_sorted[p];
    const uint32_t large      = s_sorted[n_centers - 1 - p];
    const uint32_t small_size = s_sizes[small];
    const uint32_t large_size = s_sizes[large];
    if (large_size == 0 || (static_cast<float>(small_size) >= lower_threshold &&
                            static_cast<float>(large_size) <= upper_threshold)) {
      continue;
    }
    const T* x_ptr = dataset + donor_rows[size_t{m} * n_centers + large] * dim + m * pq_len;
    for (uint32_t k = 0; k < pq_len; k++) {
      const float donor_center = c_ptr[large * pq_len + k];
      const float x = int64_t{m} * pq_len + k < dim ? static_cast<float>(x_ptr[k]) : 0.0f;
      c_ptr[small * pq_len + k] = donor_center + centroid_offset * (x - donor_center);
    }
    adjusted = true;
  }
  if (__syncthreads_or(adjusted) && threadIdx.x == 0) {
    if (balancing_counter[m]++ >= 2) {  // balancing_pullback = 2, as in `build_clusters`
      balancing_counter[m] -= 2;
      n_iters[m]++;
    }
  }
}

template <int PqLen = 1, typename F>
void dispatch_pq_len(int64_t pq_len, F&& f)
{
  if constexpr (PqLen <= 16) {
    if (pq_len == PqLen) { return f(std::integral_constant<int, PqLen>{}); }
    dispatch_pq_len<PqLen + 1>(pq_len, std::forward<F>(f));
  }
}

template <typename T>
void train_pq_subspaces_batched(const raft::resources& res,
                                const cuvs::cluster::kmeans::balanced_params& params,
                                const T* trainset,  // device-accessible [n_rows, dim]
                                int64_t n_rows,
                                int64_t dim,
                                int64_t pq_dim,
                                int64_t pq_len,
                                uint32_t n_centers,
                                float* centers)  // [pq_dim, n_centers, pq_len]
{
  RAFT_EXPECTS(params.balance_lower_tolerance > 0.0f && params.balance_lower_tolerance < 1.0f,
               "Balanced k-means lower balance tolerance must be in the range (0, 1)");
  RAFT_EXPECTS(params.balance_upper_tolerance > 1.0f,
               "Balanced k-means upper balance tolerance must be greater than 1");
  RAFT_EXPECTS(params.centroid_offset > 0.0f && params.centroid_offset <= 1.0f,
               "Balanced k-means centroid offset must be in the range (0, 1]");
  auto stream  = raft::resource::get_cuda_stream(res);
  auto mr      = raft::resource::get_workspace_resource_ref(res);
  const auto n = pq_dim * n_centers;
  auto sums    = raft::make_device_mdarray<float>(res, mr, raft::make_extents<int64_t>(n * pq_len));
  auto sizes   = raft::make_device_mdarray<uint32_t>(res, mr, raft::make_extents<int64_t>(n));
  auto donors  = raft::make_device_mdarray<int64_t>(res, mr, raft::make_extents<int64_t>(n));
  auto n_iters = raft::make_device_mdarray<uint32_t>(res, mr, raft::make_extents<int64_t>(pq_dim));
  auto balancing_counter =
    raft::make_device_mdarray<uint32_t>(res, mr, raft::make_extents<int64_t>(pq_dim));
  raft::matrix::fill(res, sums.view(), 0.0f);
  raft::matrix::fill(res, sizes.view(), 0u);
  raft::matrix::fill(res, n_iters.view(), params.n_iters);
  raft::matrix::fill(res, balancing_counter.view(), 2u);

  const float average = static_cast<float>(n_rows) / static_cast<float>(n_centers);
  dispatch_pq_len(pq_len, [&](auto pq_len_c) {
    constexpr int kPqLen       = decltype(pq_len_c)::value;
    const int64_t rows_per_cta = kBatchedKmeansBlockSize * batched_kmeans_rows_per_thread<kPqLen>();
    // ~8 resident blocks per SM; each block flushes its sums once, so do not split rows further.
    const int64_t n_chunks = std::clamp<int64_t>(
      raft::div_rounding_up_safe<int64_t>(8 * raft::getMultiProcessorCount(), pq_dim),
      1,
      raft::div_rounding_up_safe<int64_t>(n_rows, rows_per_cta));
    const int64_t rows_per_block = raft::div_rounding_up_safe(n_rows, n_chunks);
    const dim3 assign_grid(pq_dim, n_chunks);
    const size_t assign_smem = batched_kmeans_assign_smem<kPqLen>(n_centers);
    const size_t update_smem = 2 * n_centers * sizeof(uint32_t);
    auto run_iteration       = [&](int iter) {
      batched_kmeans_assign_kernel<kPqLen>
        <<<assign_grid, kBatchedKmeansBlockSize, assign_smem, stream.get()>>>(trainset,
                                                                              n_rows,
                                                                              dim,
                                                                              n_centers,
                                                                              centers,
                                                                              sums.data_handle(),
                                                                              sizes.data_handle(),
                                                                              donors.data_handle(),
                                                                              n_iters.data_handle(),
                                                                              iter,
                                                                              rows_per_block);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      batched_kmeans_update_kernel<<<pq_dim, kBatchedKmeansBlockSize, update_smem, stream.get()>>>(
        trainset,
        dim,
        pq_len,
        n_centers,
        centers,
        sums.data_handle(),
        sizes.data_handle(),
        donors.data_handle(),
        n_iters.data_handle(),
        balancing_counter.data_handle(),
        iter,
        average * params.balance_lower_tolerance,
        average * params.balance_upper_tolerance,
        params.centroid_offset);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    };

    run_iteration(-1);
    std::vector<uint32_t> host_n_iters(pq_dim);
    for (int iter = 0;; iter++) {
      // Rebalancing can extend the iterations of a subspace; check only once the base count ran.
      if (static_cast<uint32_t>(iter) >= params.n_iters) {
        raft::update_host(host_n_iters.data(), n_iters.data_handle(), pq_dim, stream);
        raft::resource::sync_stream(res);
        if (static_cast<uint32_t>(iter) >=
            *std::max_element(host_n_iters.begin(), host_n_iters.end())) {
          break;
        }
      }
      run_iteration(iter);
    }
  });
}

template <typename MathT, typename DatasetT>
auto train_pq_subspaces(
  const raft::resources& res,
  const cuvs::preprocessing::quantize::pq::params& params,
  const DatasetT& dataset,
  const raft::device_matrix_view<const MathT, uint32_t, raft::row_major> vq_centers)
  -> raft::device_matrix<MathT, uint32_t, raft::row_major>
{
  using ix_t              = int64_t;
  const ix_t n_rows       = dataset.extent(0);
  const ix_t dim          = dataset.extent(1);
  const ix_t pq_dim       = params.pq_dim;
  const ix_t pq_bits      = params.pq_bits;
  const ix_t pq_n_centers = ix_t{1} << pq_bits;
  const ix_t pq_len       = raft::div_rounding_up_safe(dim, pq_dim);
  const ix_t n_rows_train =
    std::min<ix_t>(n_rows, params.max_train_points_per_pq_code * pq_n_centers);
  RAFT_EXPECTS(
    n_rows_train >= pq_n_centers,
    "The number of training samples must be equal to or greater than the number of PQ centers");
  auto pq_trainset = raft::make_device_matrix<MathT, ix_t, raft::row_major>(res, 0, 0);
  // Subtract VQ centers
  if (!vq_centers.empty()) {
    pq_trainset    = cuvs::util::subsample(res, dataset, n_rows_train);
    auto vq_labels = raft::make_device_vector<uint32_t, ix_t>(res, pq_trainset.extent(0));
    cuvs::neighbors::detail::predict_vq<uint32_t>(
      res, raft::make_const_mdspan(pq_trainset.view()), vq_centers, vq_labels.view());
    raft::linalg::map_offset(
      res,
      pq_trainset.view(),
      [labels = vq_labels.view(), vq_centers, dim] __device__(ix_t off, MathT x) {
        ix_t i = off / dim;
        ix_t j = off % dim;
        return x - vq_centers(labels(i), j);
      },
      raft::make_const_mdspan(pq_trainset.view()));
  }

  auto pq_centers =
    raft::make_device_matrix<MathT, uint32_t, raft::row_major>(res, pq_dim * pq_n_centers, pq_len);
  auto trainset_ptr = !vq_centers.empty() ? pq_trainset.data_handle() : dataset.data_handle();

  if constexpr (std::is_same_v<MathT, float>) {
    if (use_batched_kmeans(params, pq_len)) {
      if (cuvs::spatial::knn::detail::utils::check_pointer_residency(trainset_ptr) ==
          cuvs::spatial::knn::detail::utils::pointer_residency::host_only) {
        pq_trainset = raft::make_device_matrix<MathT, ix_t>(res, n_rows_train, dim);
        raft::copy(pq_trainset.data_handle(),
                   trainset_ptr,
                   n_rows_train * dim,
                   raft::resource::get_cuda_stream(res));
        trainset_ptr = pq_trainset.data_handle();
      }
      train_pq_subspaces_batched(
        res,
        std::get<cuvs::cluster::kmeans::balanced_params>(params.kmeans_params),
        trainset_ptr,
        n_rows_train,
        dim,
        pq_dim,
        pq_len,
        pq_n_centers,
        pq_centers.data_handle());
      return pq_centers;
    }
  }

  // Train PQ centers for each subspace
  auto sub_dataset      = raft::make_device_matrix<MathT, ix_t>(res, n_rows_train, pq_len);
  auto sub_labels       = raft::make_device_vector<uint32_t, ix_t>(res, 0);
  auto pq_cluster_sizes = raft::make_device_vector<uint32_t, ix_t>(res, 0);
  auto device_memory    = raft::resource::get_workspace_resource_ref(res);
  if (is_balanced_kmeans(params)) {
    sub_labels = raft::make_device_mdarray<uint32_t>(
      res, device_memory, raft::make_extents<ix_t>(n_rows_train));
    pq_cluster_sizes = raft::make_device_mdarray<uint32_t>(
      res, device_memory, raft::make_extents<ix_t>(pq_n_centers));
  }

  for (ix_t m = 0; m < pq_dim; m++) {
    // The components of the last subspace(s) past `dim` are zero padding.
    const ix_t width = std::clamp<ix_t>(dim - m * pq_len, 0, pq_len);
    if (width < pq_len) { raft::matrix::fill(res, sub_dataset.view(), MathT{0}); }
    if (width > 0) {
      raft::copy_matrix(sub_dataset.data_handle(),
                        pq_len,
                        trainset_ptr + m * pq_len,
                        dim,
                        width,
                        n_rows_train,
                        raft::resource::get_cuda_stream(res));
    }
    auto pq_centers_subspace_view = raft::make_device_matrix_view<MathT, uint32_t, raft::row_major>(
      pq_centers.data_handle() + m * pq_n_centers * pq_len, pq_n_centers, pq_len);
    cuvs::neighbors::detail::train_pq_centers<MathT, ix_t>(
      res,
      params.kmeans_params,
      raft::make_const_mdspan(sub_dataset.view()),
      pq_centers_subspace_view,
      sub_labels.view(),
      pq_cluster_sizes.view());
  }
  return pq_centers;
}

template <typename DataT, typename MathT, typename AccessorType>
quantizer<MathT> build(
  raft::resources const& res,
  const cuvs::preprocessing::quantize::pq::params params,
  raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, AccessorType> dataset)
{
  auto n_rows = dataset.extent(0);
  auto dim    = dataset.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "preprocessing::quantize::pq::build(%zu, %u, %u, %u)",
    size_t(n_rows),
    dim,
    params.pq_bits,
    params.pq_dim);
  RAFT_EXPECTS(params.pq_bits >= 4 && params.pq_bits <= 16,
               "PQ bits must be within [4, 16], got %u",
               params.pq_bits);
  RAFT_EXPECTS(get_kmeans_metric(params) == cuvs::distance::DistanceType::L2Expanded,
               "KMeans metric must be L2Expanded");
  std::visit(
    [&](auto const& base_kmeans_params) {
      using KP = std::decay_t<decltype(base_kmeans_params)>;
      if constexpr (std::is_same_v<KP, cuvs::cluster::kmeans::params>) {
        RAFT_EXPECTS(base_kmeans_params.init != cuvs::cluster::kmeans::params::InitMethod::Array,
                     "Array initialization is not supported for PQ training");
      }
    },
    params.kmeans_params);
  auto filled_params = params;
  fill_missing_params_heuristics(filled_params, n_rows, dim);
  // pq_dim need not divide dim: the last subspace is zero-padded (see pq.hpp).
  RAFT_EXPECTS(filled_params.pq_dim <= dim,
               "pq_dim (%u) must not exceed the dimension (%zu)",
               filled_params.pq_dim,
               size_t(dim));
  auto vpq_params = to_vpq_params(filled_params);
  // The batched k-means default number of iterations does not apply to VQ.
  if (is_balanced_kmeans(params) && get_kmeans_n_iters(params) == 0) {
    vpq_params.kmeans_n_iters = kDefaultKmeansNIters;
  }
  auto vq_code_book = raft::make_device_matrix<MathT, uint32_t, raft::row_major>(res, 0, 0);
  if (filled_params.use_vq) {
    vq_code_book = cuvs::neighbors::detail::train_vq<MathT>(res, vpq_params, dataset);
  }
  auto empty_codes  = raft::make_device_matrix<uint8_t, int64_t, raft::row_major>(res, 0, 0);
  auto pq_code_book = raft::make_device_matrix<MathT, uint32_t, raft::row_major>(res, 0, 0);
  if (filled_params.use_subspaces) {
    pq_code_book = train_pq_subspaces<MathT>(
      res, filled_params, dataset, raft::make_const_mdspan(vq_code_book.view()));
  } else {
    pq_code_book = cuvs::neighbors::detail::train_pq<MathT>(
      res, filled_params, dataset, raft::make_const_mdspan(vq_code_book.view()));
  }
  return {filled_params,
          cuvs::neighbors::device_vpq_dataset<MathT, int64_t>{
            std::move(empty_codes), {std::move(vq_code_book), std::move(pq_code_book)}}};
}

// Whether vectors of `dim` components fit the quantizer: pq_len = ceil(dim / pq_dim), and the VQ
// centers, if any, are `dim` wide.
template <typename T>
bool has_quantizer_dim(const quantizer<T>& quant, int64_t dim)
{
  const auto books = quant.vpq_codebooks.const_manifest_view();
  return raft::div_rounding_up_safe<int64_t>(dim, quant.params_quantizer.pq_dim) ==
           books.pq_len() &&
         (books.vq_code_book.empty() || books.dim() == dim);
}

template <typename T, typename QuantI, typename AccessorType>
void transform(
  raft::resources const& res,
  const quantizer<T>& quantizer,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, AccessorType> dataset,
  raft::device_matrix_view<QuantI, int64_t> pq_codes_out,
  std::optional<raft::device_vector_view<uint32_t, int64_t>> vq_labels = std::nullopt)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "preprocessing::quantize::pq::transform(%zu, %zu, %zu)",
    size_t(dataset.extent(0)),
    size_t(dataset.extent(1)),
    size_t(pq_codes_out.extent(1)));
  RAFT_EXPECTS(pq_codes_out.extent(0) == dataset.extent(0),
               "Output matrix must have the same number of rows as the input dataset");
  RAFT_EXPECTS(pq_codes_out.extent(1) == get_quantized_dim(quantizer.params_quantizer),
               "Output matrix doesn't have the correct number of columns");
  RAFT_EXPECTS(quantizer.params_quantizer.pq_bits >= 4 && quantizer.params_quantizer.pq_bits <= 16,
               "PQ bits must be within [4, 16]");
  RAFT_EXPECTS(has_quantizer_dim(quantizer, dataset.extent(1)),
               "Dataset dimension is inconsistent with the quantizer's pq_dim and pq_len");
  // Encode dataset
  auto vq_centers     = quantizer.vpq_codebooks.const_manifest_view().vq_code_book;
  auto vq_labels_view = raft::make_device_vector_view<uint32_t, int64_t>(nullptr, 0);
  if (vq_labels.has_value()) { vq_labels_view = vq_labels.value(); }

  if (quantizer.params_quantizer.use_subspaces) {
    cuvs::neighbors::detail::process_and_fill_codes_subspaces<T, int64_t>(
      res,
      to_vpq_params(quantizer.params_quantizer),
      dataset,
      quantizer.vpq_codebooks.const_manifest_view().pq_code_book,
      vq_centers,
      vq_labels_view,
      pq_codes_out);
  } else {
    cuvs::neighbors::detail::process_and_fill_codes<T, int64_t>(
      res,
      to_vpq_params(quantizer.params_quantizer),
      dataset,
      quantizer.vpq_codebooks.const_manifest_view().pq_code_book,
      vq_centers,
      vq_labels_view,
      pq_codes_out);
  }
}

template <uint32_t BlockSize,
          uint32_t SubWarpSize,
          typename CodeT,
          typename DataT,
          typename MathT,
          typename IdxT,
          typename LabelT>
__launch_bounds__(BlockSize) RAFT_KERNEL reconstruct_vectors_kernel(
  raft::device_matrix_view<const uint8_t, IdxT, raft::row_major> codes,
  raft::device_matrix_view<DataT, IdxT, raft::row_major> dataset,
  raft::device_matrix_view<const MathT, uint32_t, raft::row_major> pq_centers,
  raft::device_matrix_view<const DataT, uint32_t, raft::row_major> vq_centers,
  std::optional<raft::device_vector_view<const uint32_t, int64_t>> vq_labels,
  const uint32_t pq_bits,
  const uint32_t pq_dim,
  bool use_subspaces)
{
  const uint32_t n_centers = 1 << pq_bits;
  using subwarp_align      = raft::Pow2<SubWarpSize>;
  const IdxT row_ix = subwarp_align::div(IdxT{threadIdx.x} + IdxT{BlockSize} * IdxT{blockIdx.x});
  if (row_ix >= dataset.extent(0)) { return; }
  uint32_t lane_id = subwarp_align::mod(raft::laneId());

  LabelT vq_label = 0;
  if (vq_labels.has_value()) { vq_label = vq_labels.value()(row_ix); }
  bitfield_view_t code_view{&codes(row_ix, 0), pq_bits};
  for (uint32_t j = lane_id; j < pq_dim; j += SubWarpSize) {
    const CodeT code = code_view[j];
    for (uint32_t k = 0; k < pq_centers.extent(1); k++) {
      const auto col = j * pq_centers.extent(1) + k;
      if (col >= dataset.extent(1)) { break; }  // the zero padding past dim is not output
      const uint32_t pq_subspace_offset = use_subspaces ? n_centers * j : 0;
      if (!vq_centers.empty()) {
        dataset(row_ix, col) = pq_centers(pq_subspace_offset + code, k) + vq_centers(vq_label, col);
      } else {
        dataset(row_ix, col) = pq_centers(pq_subspace_offset + code, k);
      }
    }
  }
}

template <typename DataT, typename MathT, typename IdxT, typename LabelT>
auto reconstruct_vectors(
  const raft::resources& res,
  const params& params,
  raft::device_matrix_view<const uint8_t, IdxT, raft::row_major> codes,
  raft::device_matrix_view<const MathT, uint32_t, raft::row_major> pq_centers,
  raft::device_matrix_view<const DataT, uint32_t, raft::row_major> vq_centers,
  std::optional<raft::device_vector_view<const uint32_t, int64_t>> vq_labels,
  raft::device_matrix_view<DataT, IdxT, raft::row_major> out_vectors,
  bool use_subspaces)
{
  const IdxT n_rows       = out_vectors.extent(0);
  const IdxT dim          = out_vectors.extent(1);
  const IdxT pq_dim       = params.pq_dim;
  const IdxT pq_bits      = params.pq_bits;
  const IdxT pq_n_centers = IdxT{1} << pq_bits;

  auto stream = raft::resource::get_cuda_stream(res);

  constexpr IdxT kBlockSize  = 256;
  const IdxT threads_per_vec = std::min<IdxT>(raft::WarpSize, pq_n_centers);
  dim3 threads(kBlockSize, 1, 1);
  auto kernel = [](uint32_t pq_bits) {
    if (pq_bits == 4) {
      return reconstruct_vectors_kernel<kBlockSize, 16, uint8_t, DataT, MathT, IdxT, LabelT>;
    } else if (pq_bits <= 8) {
      return reconstruct_vectors_kernel<kBlockSize,
                                        raft::WarpSize,
                                        uint8_t,
                                        DataT,
                                        MathT,
                                        IdxT,
                                        LabelT>;
    } else if (pq_bits <= 16) {
      return reconstruct_vectors_kernel<kBlockSize,
                                        raft::WarpSize,
                                        uint16_t,
                                        DataT,
                                        MathT,
                                        IdxT,
                                        LabelT>;
    } else {
      RAFT_FAIL("Invalid pq_bits (%u), the value must be within [4, 16]", pq_bits);
    }
  }(pq_bits);
  dim3 blocks(raft::div_rounding_up_safe<IdxT>(n_rows, kBlockSize / threads_per_vec), 1, 1);
  kernel<<<blocks, threads, 0, stream.get()>>>(
    codes, out_vectors, pq_centers, vq_centers, vq_labels, pq_bits, pq_dim, use_subspaces);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  return codes;
}

template <typename T, typename QuantI = uint8_t>
void inverse_transform(
  raft::resources const& res,
  const quantizer<T>& quant,
  raft::device_matrix_view<const QuantI, int64_t> codes,
  raft::device_matrix_view<T, int64_t> out,
  std::optional<raft::device_vector_view<const uint32_t, int64_t>> vq_labels = std::nullopt)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "preprocessing::quantize::pq::inverse_transform(%zu, %zu, %zu)",
    size_t(codes.extent(0)),
    size_t(codes.extent(1)),
    size_t(out.extent(1)));
  using label_t = uint32_t;
  using idx_t   = int64_t;
  RAFT_EXPECTS(out.extent(0) == codes.extent(0),
               "Output matrix must have the same number of rows as the input codes");
  RAFT_EXPECTS(codes.extent(1) == get_quantized_dim(quant.params_quantizer),
               "Codes matrix doesn't have the correct number of columns");
  RAFT_EXPECTS(quant.params_quantizer.pq_bits >= 4 && quant.params_quantizer.pq_bits <= 16,
               "PQ bits must be within [4, 16]");
  RAFT_EXPECTS(has_quantizer_dim(quant, out.extent(1)),
               "Output dimension is inconsistent with the quantizer's pq_dim and pq_len");
  reconstruct_vectors<T, T, idx_t, label_t>(res,
                                            quant.params_quantizer,
                                            codes,
                                            quant.vpq_codebooks.const_manifest_view().pq_code_book,
                                            quant.vpq_codebooks.const_manifest_view().vq_code_book,
                                            vq_labels,
                                            out,
                                            quant.params_quantizer.use_subspaces);
}

inline auto make_pq_params_from_vpq(const cuvs::neighbors::vpq_params& in_params,
                                    const uint64_t n_rows)
  -> cuvs::preprocessing::quantize::pq::params
{
  const uint32_t pq_n_centers              = 1 << in_params.pq_bits;
  uint32_t max_train_points_per_vq_cluster = in_params.max_train_points_per_vq_cluster;
  if (in_params.vq_n_centers > 0) {
    max_train_points_per_vq_cluster =
      std::min<uint32_t>(max_train_points_per_vq_cluster,
                         n_rows * in_params.vq_kmeans_trainset_fraction / in_params.vq_n_centers);
  }
  return cuvs::preprocessing::quantize::pq::params{
    in_params.pq_bits,
    in_params.pq_dim,
    true,
    true,
    in_params.vq_n_centers,
    in_params.kmeans_n_iters,
    in_params.pq_kmeans_type,
    std::min<uint32_t>(in_params.max_train_points_per_pq_code,
                       n_rows * in_params.pq_kmeans_trainset_fraction / pq_n_centers),
    max_train_points_per_vq_cluster};
}

// The codebooks are trained in `MathT` and stored in `StoreMathT`.
template <typename DatasetT, typename MathT, typename IdxT, typename StoreMathT = MathT>
auto vpq_build(const raft::resources& res,
               const cuvs::neighbors::vpq_params& params,
               const DatasetT& dataset) -> cuvs::neighbors::device_vpq_dataset<StoreMathT, IdxT>
{
  using label_t = uint32_t;
  // Use a heuristic to impute missing parameters.
  auto ps = cuvs::neighbors::detail::fill_missing_params_heuristics(params, dataset);

  auto pq_params = make_pq_params_from_vpq(ps, dataset.extent(0));
  // Train codes
  auto vq_code_book = cuvs::neighbors::detail::train_vq<MathT>(res, ps, dataset);
  auto pq_code_book = cuvs::neighbors::detail::train_pq<MathT>(
    res, pq_params, dataset, raft::make_const_mdspan(vq_code_book.view()));

  // Encode dataset
  const IdxT n_rows       = dataset.extent(0);
  const IdxT codes_rowlen = sizeof(label_t) * (1 + raft::div_rounding_up_safe<IdxT>(
                                                     ps.pq_dim * ps.pq_bits, 8 * sizeof(label_t)));

  auto codes = raft::make_device_matrix<uint8_t, IdxT, raft::row_major>(res, n_rows, codes_rowlen);
  cuvs::neighbors::detail::process_and_fill_codes<MathT, IdxT>(
    res,
    ps,
    dataset,
    raft::make_const_mdspan(pq_code_book.view()),
    raft::make_const_mdspan(vq_code_book.view()),
    raft::make_device_vector_view<label_t, IdxT>(nullptr, 0),
    codes.view(),
    true);

  auto stored_books = [&](auto& book) {
    if constexpr (std::is_same_v<StoreMathT, MathT>) {
      return std::move(book);
    } else {
      auto stored =
        raft::make_device_matrix<StoreMathT, uint32_t>(res, book.extent(0), book.extent(1));
      raft::linalg::map(res,
                        stored.view(),
                        cuvs::spatial::knn::detail::utils::mapping<StoreMathT>{},
                        raft::make_const_mdspan(book.view()));
      return stored;
    }
  };
  return cuvs::neighbors::device_vpq_dataset<StoreMathT, IdxT>{
    std::move(codes), {stored_books(vq_code_book), stored_books(pq_code_book)}};
}

template <typename DatasetT>
auto vpq_build_half(const raft::resources& res,
                    const cuvs::neighbors::vpq_params& params,
                    const DatasetT& dataset) -> cuvs::neighbors::device_vpq_dataset<half, int64_t>
{
  return vpq_build<decltype(dataset), float, int64_t, half>(res, params, dataset);
}
}  // namespace cuvs::preprocessing::quantize::pq::detail
