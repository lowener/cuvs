/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Times cuvs::preprocessing::quantize::pq::build (codebook training) with the per-subspace k-means
// loop (use_batched_kmeans = false) and the batched k-means (default), and reports the quantization
// MSE of transform + inverse_transform over the whole dataset for both.
//
// Build (against the libcuvs in cpp/build):
//   cmake -S examples/cpp -B examples/cpp/build -Dcuvs_ROOT=$PWD/cpp/build \
//     -DCMAKE_CUDA_ARCHITECTURES=90-real -DCMAKE_BUILD_TYPE=Release
//   cmake --build examples/cpp/build --target PQ_TRAIN_BENCH
// Run:
//   examples/cpp/build/PQ_TRAIN_BENCH [n_rows=1000000,100000] [shapes=128x16,...] [pq_bits=8]
//     [kmeans_n_iters=0 (auto)]
//   e.g. PQ_TRAIN_BENCH 1000000 1024x1024,1024x512,1024x256,1024x147 8,4
// A shape is `dim x pq_dim`; pq_dim need not divide dim. peak_mb is the peak RMM allocation inside
// pq::build.

#include <cuvs/preprocessing/quantize/pq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/random/rng.cuh>

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <thrust/functional.h>
#include <thrust/inner_product.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace pq = cuvs::preprocessing::quantize::pq;

template <typename T>
std::vector<T> parse_list(const char* s, std::vector<T> dflt)
{
  if (s == nullptr) { return dflt; }
  std::vector<T> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if constexpr (std::is_same_v<T, std::pair<int, int>>) {
      auto x = item.find('x');
      out.emplace_back(std::stoi(item.substr(0, x)), std::stoi(item.substr(x + 1)));
    } else {
      out.push_back(static_cast<T>(std::stoll(item)));
    }
  }
  return out;
}

int main(int argc, char** argv)
{
  rmm::mr::pool_memory_resource pool_mr(rmm::mr::get_current_device_resource_ref(),
                                        size_t{8} << 30);
  rmm::mr::statistics_resource_adaptor stats_mr(pool_mr);
  rmm::mr::set_current_device_resource(stats_mr);
  raft::device_resources res;

  auto n_rows_list = parse_list<int64_t>(argc > 1 ? argv[1] : nullptr, {1000000, 100000});
  auto shapes      = parse_list<std::pair<int, int>>(
    argc > 2 ? argv[2] : nullptr,
    {{128, 16}, {128, 32}, {128, 64}, {768, 96}, {768, 192}, {768, 384}});
  auto pq_bits_list   = parse_list<uint32_t>(argc > 3 ? argv[3] : nullptr, {8});
  constexpr int kRuns = 5;

  std::printf(
    "n_rows,dim,pq_dim,pq_len,pq_bits,n_train,mode,n_iters,median_ms,min_ms,mse,peak_mb\n");
  for (auto n_rows : n_rows_list) {
    for (auto [dim, pq_dim] : shapes) {
      auto data = raft::make_device_matrix<float, int64_t>(res, n_rows, dim);
      raft::random::RngState rng(1234ULL);
      raft::random::uniform(res, rng, data.data_handle(), data.size(), 0.0f, 1.0f);
      auto data_view = raft::make_const_mdspan(data.view());
      for (auto pq_bits : pq_bits_list) {
        pq::params params;
        params.pq_bits = pq_bits;
        params.pq_dim  = pq_dim;
        if (argc > 4) {
          std::get<cuvs::cluster::kmeans::balanced_params>(params.kmeans_params).n_iters =
            std::atoi(argv[4]);
        }
        const int64_t n_train =
          std::min<int64_t>(n_rows, int64_t{params.max_train_points_per_pq_code} << pq_bits);
        for (bool batched : {false, true}) {
          params.use_batched_kmeans = batched;
          std::vector<double> times;
          size_t peak    = 0;
          auto quantizer = pq::build(res, params, data_view);  // warmup
          for (int r = 0; r < kRuns; r++) {
            raft::resource::sync_stream(res);
            stats_mr.push_counters();
            auto t0   = std::chrono::steady_clock::now();
            quantizer = pq::build(res, params, data_view);
            raft::resource::sync_stream(res);
            times.push_back(
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count());
            peak = std::max<size_t>(peak, stats_mr.pop_counters().first.peak);
          }
          std::sort(times.begin(), times.end());

          auto codes =
            raft::make_device_matrix<uint8_t, int64_t>(res, n_rows, pq::get_quantized_dim(params));
          pq::transform(res, quantizer, data_view, codes.view());
          auto recon = raft::make_device_matrix<float, int64_t>(res, n_rows, dim);
          pq::inverse_transform(
            res, quantizer, raft::make_const_mdspan(codes.view()), recon.view());
          double sse = thrust::inner_product(raft::resource::get_thrust_policy(res),
                                             data.data_handle(),
                                             data.data_handle() + data.size(),
                                             recon.data_handle(),
                                             0.0,
                                             thrust::plus<double>{},
                                             [] __device__(float a, float b) -> double {
                                               double d = double(a) - double(b);
                                               return d * d;
                                             });
          std::printf("%ld,%d,%d,%d,%u,%ld,%s,%u,%.2f,%.2f,%.6g,%.1f\n",
                      n_rows,
                      dim,
                      pq_dim,
                      (dim + pq_dim - 1) / pq_dim,
                      pq_bits,
                      n_train,
                      batched ? "batched" : "loop",
                      std::get<cuvs::cluster::kmeans::balanced_params>(
                        quantizer.params_quantizer.kmeans_params)
                        .n_iters,
                      times[kRuns / 2],
                      times[0],
                      sse / double(data.size()),
                      peak / 1048576.0);
          std::fflush(stdout);
        }
      }
    }
  }
  return 0;
}
