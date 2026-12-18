/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Build time, PQ codebook training time and recall@10 of the cuVS algorithms that train PQ
// codebooks:
//   scann   - experimental::scann::build; trains its codebooks with pq::build on leaf residuals.
//   cagra_q - cagra::build + make_vpq_dataset, searched as a device_pq_index. VPQ trains VQ and one
//             PQ codebook shared by all subspaces in vpq_dataset.cuh, not through pq::build.
//   pq      - preprocessing::quantize::pq::build + transform, i.e. the PQ API itself.
// build_ms is the whole build (cagra_q: graph build + make_vpq_dataset; pq: build + transform of
// all rows). pq_train_ms is the PQ codebook training inside it, timed from NVTX ranges by
// libnvtx_range_timer.so (libcuvs must be built with -DCUVS_NVTX=ON): pq::build's range for scann
// and, for cagra_q, from the end of the VQ k-means to the end of the last PQ k-means step (the
// predict/adjust_centers ranges with 2^pq_bits clusters). Recall@10 is against exact brute force
// on the original vectors; scann has no GPU search and pq no index, so for those it is an
// exhaustive search over the decoded vectors, which bounds what their search can reach.
//
// Compile the same source against each libcuvs to compare (e.g. upstream vs a branch):
//   cmake -S examples/cpp -B <out> -Dcuvs_ROOT=<cuvs>/cpp/build \
//     -DCMAKE_CUDA_ARCHITECTURES=90-real -DCMAKE_BUILD_TYPE=Release
//   cmake --build <out> --target PQ_ALGOS_BENCH nvtx_range_timer
// Run:
//   NVTX_INJECTION64_PATH=<out>/libnvtx_range_timer.so <out>/PQ_ALGOS_BENCH <algo> <data> \
//     [pq_lens=0] [runs=3]
//   data:    blobs:<n_rows>x<dim> (raft make_blobs, 1000 clusters, 10000 more rows as queries)
//            or fvecs:<base.fvecs>:<query.fvecs>
//   pq_lens: comma-separated PQ subvector lengths, 0 = the algorithm's default
// The configurations measured for the batched PQ k-means change:
//   PQ_ALGOS_BENCH scann   blobs:1000000x1024 0,1,2,4
//   PQ_ALGOS_BENCH cagra_q blobs:1000000x1024 0,2,8
//   PQ_ALGOS_BENCH pq      blobs:1000000x1024 1,2,4,7
//   the same with fvecs:gist_base.fvecs:gist_query.fvecs (GIST1M, 960-d) instead of blobs, and
//   PQ_ALGOS_BENCH <algo>  fvecs:sift_base.fvecs:sift_query.fvecs 0  (SIFT1M, 128-d)
// Every build runs once as warmup and then `runs` times; times are medians. Against a libcuvs with
// pq::params::use_batched_kmeans, `pq` also reports the per-subspace k-means loop (mode=loop); one
// that needs dim % pq_dim == 0 gets the columns zero-padded by the bench (mode=ext_pad).

#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/scann.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/linalg/map.cuh>
#include <raft/random/make_blobs.cuh>

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <thrust/functional.h>
#include <thrust/inner_product.h>

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace bf    = cuvs::neighbors::brute_force;
namespace cagra = cuvs::neighbors::cagra;
namespace pq    = cuvs::preprocessing::quantize::pq;
namespace scann = cuvs::neighbors::experimental::scann;

using matrix_view     = raft::device_matrix_view<const float, int64_t>;
constexpr int64_t kK  = 10;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Templates, so that the same source also compiles against a libcuvs without the field.
template <typename P>
constexpr bool has_batched_kmeans = requires(P p) { p.use_batched_kmeans; };
constexpr bool kHasBatchedKmeans  = has_batched_kmeans<pq::params>;

template <typename P>
void set_batched_kmeans(P& p, bool on)
{
  if constexpr (has_batched_kmeans<P>) { p.use_batched_kmeans = on; }
}

struct nvtx_range_record {  // as exported by libnvtx_range_timer.so
  const char* name;
  double t0_ms;
  double t1_ms;
};

struct range_time {
  std::string name;
  double t0_ms;
  double t1_ms;
};

/** Times NVTX ranges through libnvtx_range_timer.so when it is the NVTX injection library. */
struct nvtx_timer {
  void (*watch)(const char*)                   = nullptr;
  const nvtx_range_record* (*records)(size_t*) = nullptr;

  nvtx_timer()
  {
    const char* path = std::getenv("NVTX_INJECTION64_PATH");
    void* lib        = path != nullptr ? dlopen(path, RTLD_NOW) : nullptr;
    if (lib == nullptr) { return; }
    watch   = reinterpret_cast<decltype(watch)>(dlsym(lib, "nvtx_range_timer_watch"));
    records = reinterpret_cast<decltype(records)>(dlsym(lib, "nvtx_range_timer_records"));
  }
  void start(const char* prefix_list) const
  {
    if (watch != nullptr) { watch(prefix_list); }
  }
  auto stop() const -> std::vector<range_time>
  {
    std::vector<range_time> out;
    if (watch == nullptr || records == nullptr) { return out; }
    size_t n = 0;
    auto* r  = records(&n);
    for (size_t i = 0; i < n; i++) {
      out.push_back({r[i].name, r[i].t0_ms, r[i].t1_ms});
    }
    watch("");
    return out;
  }
};

struct dataset {
  std::string name;
  int64_t n_rows;
  int64_t n_queries;
  int64_t dim;
  raft::device_matrix<float, int64_t> rows;  // base rows followed by the queries
  raft::host_matrix<int64_t, int64_t> gt;

  auto base() const -> matrix_view
  {
    return raft::make_device_matrix_view<const float, int64_t>(rows.data_handle(), n_rows, dim);
  }
  auto queries() const -> matrix_view
  {
    return raft::make_device_matrix_view<const float, int64_t>(
      rows.data_handle() + n_rows * dim, n_queries, dim);
  }
};

template <typename F>
auto time_ms(F&& f) -> double
{
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
  auto t0 = std::chrono::steady_clock::now();
  f();
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

auto median(std::vector<double> v) -> double
{
  if (v.empty()) { return kNaN; }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

auto knn(raft::resources const& res, matrix_view base, matrix_view queries)
  -> raft::device_matrix<int64_t, int64_t>
{
  auto index     = bf::build(res, bf::index_params{}, base);
  auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, queries.extent(0), kK);
  auto distances = raft::make_device_matrix<float, int64_t>(res, queries.extent(0), kK);
  bf::search(res, bf::search_params{}, index, queries, neighbors.view(), distances.view());
  return neighbors;
}

template <typename IdxT>
auto recall(raft::resources const& res,
            raft::device_matrix_view<const IdxT, int64_t> found,
            const dataset& data) -> double
{
  std::vector<IdxT> h(found.size());
  raft::copy(h.data(), found.data_handle(), h.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  int64_t hits = 0;
  for (int64_t q = 0; q < data.n_queries; q++) {
    for (int64_t i = 0; i < kK; i++) {
      for (int64_t j = 0; j < kK; j++) {
        hits += static_cast<int64_t>(h[q * kK + i]) == data.gt(q, j);
      }
    }
  }
  return double(hits) / double(data.n_queries * kK);
}

/** Copies `src` into `cols` columns, dropping or zero-filling the columns beyond its width. */
auto resize_cols(raft::resources const& res, matrix_view src, int64_t cols)
  -> raft::device_matrix<float, int64_t>
{
  auto dst            = raft::make_device_matrix<float, int64_t>(res, src.extent(0), cols);
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  RAFT_CUDA_TRY(cudaMemsetAsync(dst.data_handle(), 0, dst.size() * sizeof(float), stream));
  RAFT_CUDA_TRY(cudaMemcpy2DAsync(dst.data_handle(),
                                  cols * sizeof(float),
                                  src.data_handle(),
                                  src.extent(1) * sizeof(float),
                                  std::min(cols, src.extent(1)) * sizeof(float),
                                  src.extent(0),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
  return dst;
}

/** Recall@10 of an exhaustive search over `decoded` rows, and their MSE to the original rows. */
auto decoded_quality(raft::resources const& res, matrix_view decoded, const dataset& data)
  -> std::pair<double, double>
{
  auto found = knn(res, decoded, data.queries());
  double sse = thrust::inner_product(raft::resource::get_thrust_policy(res),
                                     data.base().data_handle(),
                                     data.base().data_handle() + data.base().size(),
                                     decoded.data_handle(),
                                     0.0,
                                     thrust::plus<double>{},
                                     [] __device__(float a, float b) -> double {
                                       double d = double(a) - double(b);
                                       return d * d;
                                     });
  return {recall(res, raft::make_const_mdspan(found.view()), data),
          sse / double(data.base().size())};
}

auto read_fvecs(const std::string& path, int64_t& n, int64_t& dim) -> std::vector<float>
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  int32_t d = 0;
  f.read(reinterpret_cast<char*>(&d), sizeof(d));
  f.seekg(0, std::ios::end);
  n   = static_cast<int64_t>(f.tellg()) / (sizeof(int32_t) + d * sizeof(float));
  dim = d;
  std::vector<float> out(n * dim);
  f.seekg(0);
  for (int64_t i = 0; i < n; i++) {
    f.seekg(sizeof(int32_t), std::ios::cur);
    f.read(reinterpret_cast<char*>(out.data() + i * dim), dim * sizeof(float));
  }
  return out;
}

auto load(raft::resources const& res, const std::string& spec) -> dataset
{
  int64_t n_rows = 0, n_queries = 0, dim = 0;
  std::optional<raft::device_matrix<float, int64_t>> rows;
  if (spec.rfind("blobs:", 0) == 0) {
    auto x    = spec.find('x');
    n_rows    = std::stoll(spec.substr(6, x - 6));
    dim       = std::stoll(spec.substr(x + 1));
    n_queries = 10000;
    rows.emplace(raft::make_device_matrix<float, int64_t>(res, n_rows + n_queries, dim));
    auto labels = raft::make_device_vector<int64_t, int64_t>(res, n_rows + n_queries);
    raft::random::make_blobs(res, rows->view(), labels.view(), int64_t{1000});
  } else if (spec.rfind("fvecs:", 0) == 0) {
    auto colon   = spec.find(':', 6);
    int64_t qdim = 0;
    auto base    = read_fvecs(spec.substr(6, colon - 6), n_rows, dim);
    auto queries = read_fvecs(spec.substr(colon + 1), n_queries, qdim);
    if (qdim != dim) { throw std::runtime_error("query and base dims differ"); }
    rows.emplace(raft::make_device_matrix<float, int64_t>(res, n_rows + n_queries, dim));
    auto stream = raft::resource::get_cuda_stream(res);
    raft::copy(rows->data_handle(), base.data(), base.size(), stream);
    raft::copy(rows->data_handle() + base.size(), queries.data(), queries.size(), stream);
    raft::resource::sync_stream(res);
  } else {
    throw std::runtime_error("unknown data spec " + spec);
  }
  dataset data{
    spec, n_rows, n_queries, dim, std::move(*rows), raft::make_host_matrix<int64_t, int64_t>(0, 0)};
  auto gt = knn(res, data.base(), data.queries());
  data.gt = raft::make_host_matrix<int64_t, int64_t>(n_queries, kK);
  raft::copy(
    data.gt.data_handle(), gt.data_handle(), gt.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return data;
}

void print_row(const char* algo,
               const dataset& data,
               uint32_t pq_dim,
               const char* mode,
               uint32_t n_iters,
               double build_ms,
               double pq_train_ms,
               double graph_ms,
               double recall10,
               double mse)
{
  std::printf("%s,%s,%s,%ld,%ld,%u,%u,%s,%u,%.1f,%.1f,%.1f,%.4f,%.6g\n",
              kHasBatchedKmeans ? "batched" : "upstream",
              algo,
              data.name.c_str(),
              data.n_rows,
              data.dim,
              static_cast<uint32_t>((data.dim + pq_dim - 1) / pq_dim),
              pq_dim,
              mode,
              n_iters,
              build_ms,
              pq_train_ms,
              graph_ms,
              recall10,
              mse);
  std::fflush(stdout);
}

void run_scann(raft::resources const& res,
               const dataset& data,
               const nvtx_timer& timer,
               const std::vector<int>& pq_lens,
               int runs)
{
  for (int pq_len : pq_lens) {
    scann::index_params ip;
    if (pq_len > 0) { ip.pq_dim = pq_len; }
    std::vector<double> build_ms, train_ms;
    std::optional<scann::index<float, int64_t>> idx;
    for (int r = 0; r <= runs; r++) {
      idx.reset();
      timer.start("preprocessing::quantize::pq::build(");
      double ms = time_ms([&] { idx.emplace(scann::build(res, ip, data.base())); });
      double pq = 0;
      for (auto& t : timer.stop()) {
        pq += t.t1_ms - t.t0_ms;
      }
      if (r == 0) { continue; }
      build_ms.push_back(ms);
      train_ms.push_back(timer.watch != nullptr ? pq : kNaN);
    }

    // x_hat[row, d] = centers[labels[row], d] + codebook[code[row, d / pq_len], d]
    const int64_t n_subspaces = data.dim / ip.pq_dim;
    auto codes = raft::make_device_matrix<uint8_t, int64_t>(res, data.n_rows, n_subspaces);
    raft::copy(codes.data_handle(),
               idx->quantized_residuals().data_handle(),
               codes.size(),
               raft::resource::get_cuda_stream(res));
    auto decoded = raft::make_device_matrix<float, int64_t>(res, data.n_rows, data.dim);
    auto codes_v = codes.view();
    auto book_v  = idx->pq_codebook();
    auto centers = idx->centers();
    auto labels  = idx->labels();
    int64_t dim  = data.dim;
    int64_t sub  = ip.pq_dim;
    raft::linalg::map_offset(res, decoded.view(), [=] __device__(size_t i) {
      int64_t row = static_cast<int64_t>(i) / dim;
      int64_t d   = static_cast<int64_t>(i) % dim;
      return centers(labels(row), d) + book_v(codes_v(row, d / sub), d);
    });
    auto [rec, mse] = decoded_quality(res, raft::make_const_mdspan(decoded.view()), data);
    print_row("scann",
              data,
              n_subspaces,
              "default",
              ip.pq_train_iters,
              median(build_ms),
              median(train_ms),
              kNaN,
              rec,
              mse);
  }
}

/** PQ training inside vpq_build: from the end of the VQ k-means (the only build_hierarchical) to
 * the end of the last PQ k-means step, which is the only one with 2^pq_bits clusters. */
auto vpq_pq_train_ms(const std::vector<range_time>& ranges, uint32_t pq_bits) -> double
{
  const std::string pq_suffix = ", " + std::to_string(1u << pq_bits) + ")";
  double vq_end = kNaN, pq_end = kNaN;
  for (auto& t : ranges) {
    if (t.name.rfind("build_hierarchical(", 0) == 0) {
      vq_end = t.t1_ms;
    } else if (t.name.size() > pq_suffix.size() &&
               t.name.compare(t.name.size() - pq_suffix.size(), pq_suffix.size(), pq_suffix) == 0) {
      pq_end = t.t1_ms;
    }
  }
  return pq_end - vq_end;
}

void run_cagra_q(raft::resources const& res,
                 const dataset& data,
                 const nvtx_timer& timer,
                 const std::vector<int>& pq_lens,
                 int runs)
{
  cagra::index_params ip;
  auto padded = cuvs::neighbors::make_device_padded_dataset_view(res, data.base());
  std::vector<std::vector<double>> build_ms(pq_lens.size()), train_ms(pq_lens.size());
  std::vector<double> graph_build_ms;
  std::vector<double> recalls(pq_lens.size());
  for (int r = 0; r <= runs; r++) {
    std::optional<cagra::device_padded_index<float, uint32_t>> graph;
    double graph_ms = time_ms([&] { graph.emplace(cagra::build(res, ip, padded)); });
    if (r > 0) { graph_build_ms.push_back(graph_ms); }
    for (size_t i = 0; i < pq_lens.size(); i++) {
      cuvs::neighbors::vpq_params vp;
      if (pq_lens[i] > 0) { vp.pq_dim = data.dim / pq_lens[i]; }
      std::optional<cuvs::neighbors::device_vpq_dataset<half, int64_t>> vpq;
      timer.start("build_hierarchical(|predict(|adjust_centers(");
      double vpq_ms = time_ms([&] { vpq.emplace(pq::make_vpq_dataset(res, vp, data.base())); });
      double pq     = vpq_pq_train_ms(timer.stop(), vp.pq_bits);
      if (r == 0) { continue; }
      build_ms[i].push_back(graph_ms + vpq_ms);
      train_ms[i].push_back(pq);
      if (r < runs) { continue; }
      cagra::device_pq_index<float, uint32_t, half> index(
        res, cuvs::distance::DistanceType::L2Expanded, vpq->view(), graph->graph());
      auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, data.n_queries, kK);
      auto distances = raft::make_device_matrix<float, int64_t>(res, data.n_queries, kK);
      cagra::search(
        res, cagra::search_params{}, index, data.queries(), neighbors.view(), distances.view());
      recalls[i] = recall(res, raft::make_const_mdspan(neighbors.view()), data);
    }
  }
  for (size_t i = 0; i < pq_lens.size(); i++) {
    cuvs::neighbors::vpq_params vp;
    uint32_t pq_dim = pq_lens[i] > 0 ? data.dim / pq_lens[i] : (data.dim + 3) / 4;
    print_row("cagra_q",
              data,
              pq_dim,
              "default",
              vp.kmeans_n_iters,
              median(build_ms[i]),
              median(train_ms[i]),
              median(graph_build_ms),
              recalls[i],
              kNaN);
  }
}

void run_pq(raft::resources const& res,
            const dataset& data,
            const std::vector<int>& pq_lens,
            int runs)
{
  for (int pq_len : pq_lens) {
    for (bool loop : {false, true}) {
      if (loop && !kHasBatchedKmeans) { continue; }
      pq::params p;
      if (pq_len > 0) { p.pq_dim = (data.dim + pq_len - 1) / pq_len; }
      set_batched_kmeans(p, !loop);
      const char* mode = loop ? "loop" : "default";

      auto src = data.base();
      std::optional<raft::device_matrix<float, int64_t>> padded;
      auto build = [&] { return pq::build(res, p, src); };
      std::optional<decltype(build())> quantizer;
      try {
        quantizer.emplace(build());  // warmup
      } catch (const std::exception&) {
        padded.emplace(resize_cols(res, src, int64_t{p.pq_dim} * pq_len));
        src  = raft::make_const_mdspan(padded->view());
        mode = "ext_pad";
        quantizer.emplace(build());
      }
      auto codes = raft::make_device_matrix<uint8_t, int64_t>(
        res, data.n_rows, pq::get_quantized_dim(quantizer->params_quantizer));
      std::vector<double> build_ms, train_ms;
      for (int r = 0; r <= runs; r++) {
        double train  = time_ms([&] { quantizer.emplace(build()); });
        double encode = time_ms([&] { pq::transform(res, *quantizer, src, codes.view()); });
        if (r == 0) { continue; }
        build_ms.push_back(train + encode);
        train_ms.push_back(train);
      }

      auto decoded = raft::make_device_matrix<float, int64_t>(res, data.n_rows, src.extent(1));
      pq::inverse_transform(res, *quantizer, raft::make_const_mdspan(codes.view()), decoded.view());
      if (padded) { decoded = resize_cols(res, raft::make_const_mdspan(decoded.view()), data.dim); }
      auto [rec, mse] = decoded_quality(res, raft::make_const_mdspan(decoded.view()), data);
      auto& kp =
        std::get<cuvs::cluster::kmeans::balanced_params>(quantizer->params_quantizer.kmeans_params);
      print_row("pq",
                data,
                quantizer->params_quantizer.pq_dim,
                mode,
                kp.n_iters,
                median(build_ms),
                median(train_ms),
                kNaN,
                rec,
                mse);
    }
  }
}

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s scann|cagra_q|pq <data> [pq_lens=0] [runs=3]\n", argv[0]);
    return 1;
  }
  const std::string algo = argv[1];
  std::vector<int> pq_lens;
  std::stringstream ss(argc > 3 ? argv[3] : "0");
  for (std::string item; std::getline(ss, item, ',');) {
    pq_lens.push_back(std::stoi(item));
  }
  const int runs = argc > 4 ? std::atoi(argv[4]) : 3;

  rmm::mr::pool_memory_resource pool_mr(rmm::mr::get_current_device_resource_ref(),
                                        size_t{16} << 30);
  rmm::mr::set_current_device_resource(pool_mr);
  raft::device_resources res;
  nvtx_timer timer;
  auto data = load(res, argv[2]);

  std::printf(
    "lib,algo,data,n_rows,dim,pq_len,pq_dim,mode,n_iters,build_ms,pq_train_ms,graph_ms,recall10,"
    "mse\n");
  if (algo == "scann") {
    run_scann(res, data, timer, pq_lens, runs);
  } else if (algo == "cagra_q") {
    run_cagra_q(res, data, timer, pq_lens, runs);
  } else if (algo == "pq") {
    run_pq(res, data, pq_lens, runs);
  } else {
    std::fprintf(stderr, "unknown algorithm %s\n", algo.c_str());
    return 1;
  }
  return 0;
}
