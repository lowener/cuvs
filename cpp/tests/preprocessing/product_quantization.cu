/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"
#include <chrono>
#include <cuvs/detail/jit_lto/cutile_compat.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <cuvs/stats/trustworthiness_score.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/matrix/gather.cuh>
#include <raft/matrix/init.cuh>
#include <raft/random/make_blobs.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/managed_memory_resource.hpp>

#if CUVS_CUTILE_ENABLED
#include "../../src/neighbors/detail/pq_encode/cutile/pq_encode_tile.hpp"
#endif

namespace cuvs::preprocessing::quantize::pq {

template <typename T>
struct ProductQuantizationInputs {
  int n_samples;                                      // Number of samples in the dataset
  int n_features;                                     // Number of features in the dataset
  uint32_t pq_bits;                                   // PQ bits
  uint32_t pq_dim;                                    // PQ dimension
  cuvs::cluster::kmeans::kmeans_type pq_kmeans_type;  // PQ kmeans type
  uint32_t n_vq_centers;                              // Number of VQ centers
  bool use_vq;                                        // Whether to use VQ
  bool use_subspaces;                                 // Whether to use subspaces
  bool host_dataset;                                  // Whether to use host dataset
  uint64_t seed;                                      // Random seed
};

template <typename T>
std::ostream& operator<<(std::ostream& os, const ProductQuantizationInputs<T>& inputs)
{
  return os << "n_samples:" << inputs.n_samples << " n_features:" << inputs.n_features
            << " pq_bits:" << inputs.pq_bits << " pq_dim:" << inputs.pq_dim
            << " pq_kmeans_type:" << (int)inputs.pq_kmeans_type
            << " n_vq_centers:" << inputs.n_vq_centers << " use_vq:" << inputs.use_vq
            << " host_dataset:" << inputs.host_dataset << " seed:" << inputs.seed;
}

template <typename T>
void compare_vectors_l2(const raft::resources& res,
                        T a,
                        T b,
                        double compression_ratio,
                        double eps,
                        bool print_data = false)
{
  auto n_rows = a.extent(0);
  auto dim    = a.extent(1);
  rmm::mr::managed_memory_resource managed_memory;
  auto dist =
    raft::make_device_mdarray<double>(res, managed_memory, raft::make_extents<uint32_t>(n_rows));
  raft::linalg::map_offset(res, dist.view(), [a, b, dim] __device__(uint32_t i) {
    double d = 0.0f;
    for (uint32_t j = 0; j < dim; j++) {
      double t = static_cast<float>(a(i, j)) - static_cast<float>(b(i, j));
      d += t * t;
    }
    return sqrt(d / double(dim));
  });
  raft::resource::sync_stream(res);
  double mean_dist = 0.0;
  for (uint32_t i = 0; i < n_rows; i++) {
    double d = dist(i);
    if ((print_data && i < 5) || (dim > 5 && (d > 1.2 * eps * std::pow(2.0, compression_ratio)))) {
      auto dim_print = std::min<uint32_t>(dim, 10);
      raft::print_vector("original", a.data_handle() + i * dim, dim_print, std::cout);
      raft::print_vector("reconstructed", b.data_handle() + i * dim, dim_print, std::cout);
      std::cout << "dist: " << d << std::endl;
    }
    mean_dist += d;
    // The theoretical estimate of the error is hard to come up with,
    // the estimate below is based on experimentation + curse of dimensionality
    if (dim > 5) {
      ASSERT_LE(d, 1.2 * eps * std::pow(2.0, compression_ratio))
        << " (ix = " << i << ", eps = " << eps << ", compression_ratio = " << compression_ratio
        << ")";
    }
  }
  mean_dist /= n_rows;
  if (print_data) {
    std::cout << "mean_dist: " << mean_dist << ", compression_ratio = " << compression_ratio
              << std::endl;
  }
}

/** Number of subspace codes, of a quantizer with subspaces, that are not the nearest center. */
template <typename T>
uint64_t count_codes_not_nearest(const raft::resources& res,
                                 const cuvs::preprocessing::quantize::pq::quantizer<T>& quantizer,
                                 raft::device_matrix_view<const T, int64_t> dataset,
                                 raft::device_matrix_view<const uint8_t, int64_t> codes,
                                 const uint32_t* vq_labels)
{
  const auto& config       = quantizer.params_quantizer;
  const int64_t n_rows     = dataset.extent(0);
  const uint32_t pq_bits   = config.pq_bits;
  const uint32_t pq_dim    = config.pq_dim;
  const uint32_t pq_len    = dataset.extent(1) / pq_dim;
  const uint32_t n_centers = 1u << pq_bits;
  auto pq_book             = quantizer.vpq_codebooks.const_manifest_view().pq_code_book;
  auto vq_book             = quantizer.vpq_codebooks.const_manifest_view().vq_code_book;

  auto n_not_nearest = raft::make_device_vector<uint32_t, int64_t>(res, n_rows);
  raft::linalg::map_offset(res, n_not_nearest.view(), [=] __device__(int64_t i) {
    uint32_t count = 0;
    for (uint32_t j = 0; j < pq_dim; j++) {
      const uint32_t bit   = j * pq_bits;
      const uint32_t shift = bit % 8;
      const uint8_t* bytes = &codes(i, bit / 8);
      uint32_t packed      = bytes[0];
      if (shift + pq_bits > 8) { packed |= uint32_t(bytes[1]) << 8; }
      if (shift + pq_bits > 16) { packed |= uint32_t(bytes[2]) << 16; }
      const uint32_t code = (packed >> shift) & (n_centers - 1);

      auto x = [&](uint32_t k) {
        double v = static_cast<double>(dataset(i, j * pq_len + k));
        if (vq_labels != nullptr) {
          v -= static_cast<double>(vq_book(vq_labels[i], j * pq_len + k));
        }
        return v;
      };
      double x_norm = 0;
      for (uint32_t k = 0; k < pq_len; k++) {
        x_norm += x(k) * x(k);
      }
      auto dist_and_norm = [&](uint32_t c, double& c_norm) {
        double d = 0;
        c_norm   = 0;
        for (uint32_t k = 0; k < pq_len; k++) {
          const double y = static_cast<double>(pq_book(j * n_centers + c, k));
          d += (x(k) - y) * (x(k) - y);
          c_norm += y * y;
        }
        return d;
      };
      double chosen_norm, best_norm = 0;
      const double chosen = dist_and_norm(code, chosen_norm);
      double best         = chosen;
      for (uint32_t c = 0; c < n_centers; c++) {
        double c_norm;
        const double d = dist_and_norm(c, c_norm);
        if (d < best) {
          best      = d;
          best_norm = c_norm;
        }
      }
      // The encoders may compute the expanded form |x|^2 + |y|^2 - 2xy from TF32-rounded inputs,
      // which moves every distance by up to 2^-9 (|x|^2 + |y|^2).
      if (chosen - best > 0x1p-9 * (2 * x_norm + chosen_norm + best_norm)) { count++; }
    }
    return count;
  });
  auto h_not_nearest = raft::make_host_vector<uint32_t, int64_t>(n_rows);
  raft::copy(h_not_nearest.data_handle(),
             n_not_nearest.data_handle(),
             n_rows,
             raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  uint64_t total = 0;
  for (int64_t i = 0; i < n_rows; i++) {
    total += h_not_nearest(i);
  }
  return total;
}

template <typename T>
class ProductQuantizationTest : public ::testing::TestWithParam<ProductQuantizationInputs<T>> {
 public:
  ProductQuantizationTest()
    : params_(::testing::TestWithParam<ProductQuantizationInputs<T>>::GetParam()),
      stream(raft::resource::get_cuda_stream(handle).get()),
      dataset_(raft::make_device_matrix<T, int64_t, raft::row_major>(
        handle, params_.n_samples, params_.n_features)),
      dataset_host_(
        raft::make_host_matrix<T, int64_t, raft::row_major>(params_.n_samples, params_.n_features)),
      n_samples_(params_.n_samples),
      n_features_(params_.n_features)
  {
  }

 protected:
  void SetUp() override
  {
    if constexpr (std::is_same_v<T, half>) {
      raft::random::RngState r(params_.seed);
      raft::random::uniform(
        handle, r, dataset_.data_handle(), n_samples_ * n_features_, T(0.1), T(2.0));
    } else {
      auto labels_ = raft::make_device_vector<int64_t, int64_t>(handle, n_samples_);
      raft::random::make_blobs<T, int64_t, raft::row_major>(
        handle,
        dataset_.view(),
        labels_.view(),
        5,                      // Number of clusters
        std::nullopt,           // Generate random centers
        std::nullopt,           // Use scalar std
        static_cast<T>(1.0),    // Cluster std
        true,                   // Shuffle
        static_cast<T>(-10.0),  // Center box min
        static_cast<T>(10.0),   // Center box max
        params_.seed);          // Random seed
    }
    raft::copy(
      dataset_host_.data_handle(), dataset_.data_handle(), n_samples_ * n_features_, stream);
  }

  void TearDown() override {}

  void check_reconstruction(const cuvs::preprocessing::quantize::pq::quantizer<T>& quantizer,
                            raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
                            std::optional<raft::device_vector_view<uint32_t, int64_t>> vq_labels,
                            double compression_ratio,
                            uint32_t n_take)
  {
    auto dim = n_features_;

    if (n_take == 0) { return; }

    n_take = std::min<uint32_t>(n_take, codes.extent(0));

    auto rec_data  = raft::make_device_matrix<T, int64_t>(handle, n_take, dim);
    auto orig_data = raft::make_device_matrix_view<T, int64_t>(dataset_.data_handle(), n_take, dim);

    std::optional<raft::device_vector_view<const uint32_t, int64_t>> vq_labels_view = std::nullopt;
    if (vq_labels) { vq_labels_view = raft::make_const_mdspan(vq_labels.value()); }
    inverse_transform(handle,
                      quantizer,
                      raft::device_matrix_view<const uint8_t, int64_t>(
                        codes.data_handle(), n_take, codes.extent(1)),
                      rec_data.view(),
                      vq_labels_view);

    compare_vectors_l2(handle, orig_data, rec_data.view(), compression_ratio, 0.04, false);
  }

  /** Checks that every subspace of every row is encoded with its nearest center, up to rounding. */
  void check_nearest_centers(const cuvs::preprocessing::quantize::pq::quantizer<T>& quantizer,
                             raft::device_matrix_view<const uint8_t, int64_t> codes,
                             std::optional<raft::device_vector_view<uint32_t, int64_t>> vq_labels)
  {
    if (!quantizer.params_quantizer.use_subspaces) { return; }
    const uint32_t* labels   = vq_labels ? vq_labels->data_handle() : nullptr;
    const auto n_not_nearest = count_codes_not_nearest(
      handle, quantizer, raft::make_const_mdspan(dataset_.view()), codes, labels);
    ASSERT_EQ(n_not_nearest, 0u) << "codes that are not the nearest center, out of "
                                 << uint64_t(n_samples_) * quantizer.params_quantizer.pq_dim;
  }

  void testProductQuantizationFromDataset()
  {
    using LabelT                = uint32_t;
    using kmeans_params_variant = cuvs::preprocessing::quantize::pq::kmeans_params_variant;
    kmeans_params_variant kmeans_params =
      (params_.pq_kmeans_type == cuvs::cluster::kmeans::kmeans_type::KMeansBalanced)
        ? kmeans_params_variant(cuvs::cluster::kmeans::balanced_params{.n_iters = 25})
        : kmeans_params_variant(
            cuvs::cluster::kmeans::params{.n_clusters = 1 << params_.pq_bits,
                                          .init = cuvs::cluster::kmeans::params::InitMethod::Random,
                                          .max_iter = 25});
    config_ = cuvs::preprocessing::quantize::pq::params(params_.pq_bits,
                                                        params_.pq_dim,
                                                        params_.use_subspaces,
                                                        params_.use_vq,
                                                        params_.n_vq_centers,
                                                        kmeans_params,
                                                        256,
                                                        1024);
    raft::resource::sync_stream(handle);

    if (n_samples_ < (1 << params_.pq_bits)) {
      EXPECT_THROW(build(handle, config_, raft::make_const_mdspan(dataset_host_.view())),
                   raft::logic_error);
      return;
    }

    auto pq = params_.host_dataset
                ? build(handle, config_, raft::make_const_mdspan(dataset_host_.view()))
                : build(handle, config_, raft::make_const_mdspan(dataset_.view()));

    auto n_encoded_cols = get_quantized_dim(pq.params_quantizer);
    auto d_quantized_output =
      raft::make_device_matrix<uint8_t, int64_t>(handle, n_samples_, n_encoded_cols);
    auto d_vq_labels = raft::make_device_vector<uint32_t, int64_t>(handle, 0);
    std::optional<raft::device_vector_view<uint32_t, int64_t>> d_vq_labels_view = std::nullopt;
    if (params_.use_vq) {
      d_vq_labels      = raft::make_device_vector<uint32_t, int64_t>(handle, n_samples_);
      d_vq_labels_view = d_vq_labels.view();
    }

    if (params_.host_dataset) {
      transform(handle,
                pq,
                raft::make_const_mdspan(dataset_host_.view()),
                d_quantized_output.view(),
                d_vq_labels_view);
    } else {
      transform(handle,
                pq,
                raft::make_const_mdspan(dataset_.view()),
                d_quantized_output.view(),
                d_vq_labels_view);
    }

    // 1. Verify that the quantized output is not all zeros
    {
      auto h_quantized_output =
        raft::make_host_matrix<uint8_t, int, raft::col_major>(n_samples_, n_encoded_cols);
      raft::update_host(h_quantized_output.data_handle(),
                        d_quantized_output.data_handle(),
                        n_samples_ * n_encoded_cols,
                        stream);
      raft::resource::sync_stream(handle, stream);

      bool all_zeros       = true;
      auto n_vecs_to_check = std::min(n_samples_, 50);

      for (int i = 0; (i < n_vecs_to_check * h_quantized_output.extent(1)) && all_zeros; i++) {
        if (h_quantized_output.data_handle()[i] != 0) { all_zeros = false; }
      }
      ASSERT_FALSE(all_zeros) << "Quantized output contains all zeros";
    }

    // 2. Verify that the quantized output is consistent with the input
    double compression_ratio =
      static_cast<double>(n_features_ * 8) /
      static_cast<double>(pq.params_quantizer.pq_dim * pq.params_quantizer.pq_bits);

    check_reconstruction(pq, d_quantized_output.view(), d_vq_labels_view, compression_ratio, 500);

    // 3. Verify that every subspace is encoded with its nearest center
    check_nearest_centers(pq, raft::make_const_mdspan(d_quantized_output.view()), d_vq_labels_view);
  }

 private:
  raft::resources handle;
  cudaStream_t stream;

  ProductQuantizationInputs<T> params_;
  int n_samples_;
  int n_features_;

  raft::device_matrix<T, int64_t, raft::row_major> dataset_;
  raft::host_matrix<T, int64_t, raft::row_major> dataset_host_;
  params config_;
};

TEST(ProductQuantizationTestF, Parameters)
{
  raft::resources handle;
  int pq_bits        = 8;
  int pq_dim         = 0;
  bool use_subspaces = true;
  bool use_vq        = false;
  int n_vq_centers   = 0;
  auto dataset_host  = raft::make_host_matrix<float, int64_t>(100, 64);
  // Test classical kmeans parameters
  using kmeans_params_variant         = cuvs::preprocessing::quantize::pq::kmeans_params_variant;
  kmeans_params_variant kmeans_params = kmeans_params_variant(
    cuvs::cluster::kmeans::params{.n_clusters = 1 << pq_bits,
                                  .init       = cuvs::cluster::kmeans::params::InitMethod::Random,
                                  .max_iter   = 75});
  auto pq_params = cuvs::preprocessing::quantize::pq::params(
    pq_bits, pq_dim, use_subspaces, use_vq, n_vq_centers, kmeans_params);
  EXPECT_EQ(pq_params.pq_bits, pq_bits);
  EXPECT_EQ(std::get<cuvs::cluster::kmeans::params>(pq_params.kmeans_params).init,
            cuvs::cluster::kmeans::params::InitMethod::Random);
  EXPECT_EQ(std::get<cuvs::cluster::kmeans::params>(pq_params.kmeans_params).max_iter, 75);

  // Test balanced kmeans parameters
  pq_params = cuvs::preprocessing::quantize::pq::params(
    pq_bits,
    pq_dim,
    use_subspaces,
    use_vq,
    n_vq_centers,
    kmeans_params_variant(cuvs::cluster::kmeans::balanced_params{.n_iters = 76}));
  EXPECT_EQ(std::get<cuvs::cluster::kmeans::balanced_params>(pq_params.kmeans_params).n_iters, 76);

  // Test simplified constructor
  pq_params =
    cuvs::preprocessing::quantize::pq::params(pq_bits,
                                              pq_dim,
                                              use_subspaces,
                                              use_vq,
                                              n_vq_centers,
                                              77,
                                              cuvs::cluster::kmeans::kmeans_type::KMeansBalanced);
  EXPECT_EQ(std::get<cuvs::cluster::kmeans::balanced_params>(pq_params.kmeans_params).n_iters, 77);

  // Test invalid initialization (Array kmeans init)
  pq_params.kmeans_params = kmeans_params_variant(
    cuvs::cluster::kmeans::params{.n_clusters = 1 << pq_bits,
                                  .init       = cuvs::cluster::kmeans::params::InitMethod::Array,
                                  .max_iter   = 75});
  EXPECT_THROW(build(handle, pq_params, raft::make_const_mdspan(dataset_host.view())),
               raft::logic_error);

  // Test invalid initialization (metric)
  auto my_balanced_params   = cuvs::cluster::kmeans::balanced_params{};
  my_balanced_params.metric = cuvs::distance::DistanceType::JaccardExpanded;
  pq_params.kmeans_params   = kmeans_params_variant(my_balanced_params);
  EXPECT_THROW(build(handle, pq_params, raft::make_const_mdspan(dataset_host.view())),
               raft::logic_error);
}

TEST(ProductQuantizationTestF, MakeVpqDatasetFromHost)
{
  raft::resources handle;
  constexpr int64_t n_rows = 64;
  constexpr int64_t dim    = 16;
  auto dataset             = raft::make_host_matrix<float, int64_t>(n_rows, dim);
  for (std::size_t i = 0; i < dataset.size(); ++i) {
    dataset.data_handle()[i] = static_cast<float>(i % 31) / 31.0f;
  }

  cuvs::neighbors::vpq_params params{
    .pq_bits = 4, .pq_dim = 4, .vq_n_centers = 1, .kmeans_n_iters = 2};
  auto vpq = make_vpq_dataset(handle, params, raft::make_const_mdspan(dataset.view()));
  raft::resource::sync_stream(handle);

  EXPECT_EQ(vpq.n_rows(), n_rows);
  EXPECT_EQ(vpq.dim(), dim);
  EXPECT_NE(vpq.data_const_view().data_handle(), nullptr);
}

TEST(ProductQuantizationTestF, MakeVpqDatasetFromPaddedView)
{
  raft::resources handle;
  constexpr int64_t n_rows = 64;
  constexpr int64_t dim    = 16;
  constexpr int64_t stride = 24;  // row pitch wider than the logical width

  auto host_rows = raft::make_host_matrix<float, int64_t>(n_rows, stride);
  for (int64_t i = 0; i < n_rows; i++) {
    for (int64_t j = 0; j < stride; j++) {
      // The padding is far away from the payload: quantizing it would be plainly visible.
      host_rows(i, j) = j < dim ? static_cast<float>((i * dim + j) % 31) / 31.0f : 1e3f;
    }
  }
  auto device_rows = raft::make_device_matrix<float, int64_t>(handle, n_rows, stride);
  raft::copy(device_rows.data_handle(),
             host_rows.data_handle(),
             host_rows.size(),
             raft::resource::get_cuda_stream(handle));
  auto padded = raft::make_device_strided_matrix_view<const float, int64_t, raft::row_major>(
    device_rows.data_handle(), n_rows, dim, stride);

  cuvs::neighbors::vpq_params params{
    .pq_bits = 4, .pq_dim = 4, .vq_n_centers = 1, .kmeans_n_iters = 2};
  auto vpq = make_vpq_dataset(handle, params, padded);
  raft::resource::sync_stream(handle);

  EXPECT_EQ(vpq.n_rows(), n_rows);
  EXPECT_EQ(vpq.dim(), dim);
  EXPECT_NE(vpq.data_const_view().data_handle(), nullptr);
}

#if CUVS_CUTILE_ENABLED
/**
 * Every device with cuTile kernels encodes with cuTile, rather than falling back to SIMT, except
 * for one-element subspaces with more than 2^10 centers.
 */
TEST(ProductQuantizationTestF, CuTileEncoderAvailable)
{
  if (!cuvs::detail::jit_lto::cutile_launch_available_on_current_device()) {
    GTEST_SKIP() << "No cuTile kernels for this device";
  }
  for (uint32_t pq_bits : {4u, 7u, 8u, 9u, 10u, 11u, 12u, 16u}) {
    for (uint32_t pq_len : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u, 17u, 32u, 33u, 64u}) {
      const bool expected = pq_len > 1 || pq_bits <= 10;
      EXPECT_EQ(cuvs::neighbors::detail::plan_pq_encode_tile(16, pq_len, pq_bits).has_value(),
                expected)
        << "pq_len " << pq_len << ", pq_bits " << pq_bits;
    }
  }
}

/**
 * The cuTile encoder writes the same codes whether it reads the rows, VQ centers, and codebooks in
 * place or through padded copies, and whether it writes the codes in place or packs them.
 */
TEST(ProductQuantizationTestF, CuTileEncoderLayouts)
{
  namespace detail = cuvs::neighbors::detail;
  if (!cuvs::detail::jit_lto::cutile_launch_available_on_current_device()) {
    GTEST_SKIP() << "No cuTile kernels for this device";
  }
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::random::RngState rng(42);
  constexpr int64_t n_rows = 1000;
  constexpr uint32_t n_vq  = 3;
  std::vector<uint32_t> h_labels(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    h_labels[i] = (i * 7) % n_vq;
  }
  rmm::device_uvector<uint32_t> labels(n_rows, stream);
  raft::copy(labels.data(), h_labels.data(), n_rows, stream);

  struct encoder_shape {
    uint32_t pq_dim, pq_len, pq_bits;
  };
  for (auto [pq_dim, pq_len, pq_bits] : std::vector<encoder_shape>{
         {16, 2, 8}, {16, 4, 8}, {20, 7, 6}, {32, 12, 10}, {4, 4, 16}, {16, 36, 8}}) {
    SCOPED_TRACE(testing::Message()
                 << "pq_dim " << pq_dim << ", pq_len " << pq_len << ", pq_bits " << pq_bits);
    auto plan = detail::plan_pq_encode_tile(pq_dim, pq_len, pq_bits);
    ASSERT_TRUE(plan.has_value());
    const int64_t dim     = int64_t{pq_dim} * pq_len;
    const int64_t row_len = (int64_t{pq_dim} * pq_bits + 7) / 8;
    const size_t book_len = (size_t{pq_dim} << pq_bits) * pq_len;

    // The copies hold the same values one element past a 16-byte boundary.
    auto make_input = [&](size_t n, float lo, float hi) {
      std::pair arrays{rmm::device_uvector<float>(n, stream),
                       rmm::device_uvector<float>(n + 1, stream)};
      raft::random::uniform(handle, rng, arrays.first.data(), n, lo, hi);
      raft::copy(arrays.second.data() + 1, arrays.first.data(), n, stream);
      return arrays;
    };
    auto [data, data_shifted] = make_input(n_rows * dim, -1.0f, 1.0f);
    auto [vq, vq_shifted]     = make_input(n_vq * dim, -0.5f, 0.5f);
    auto [book, book_shifted] = make_input(book_len, -1.0f, 1.0f);

    const auto books = detail::make_pq_encode_tile_codebooks(handle, *plan, book.data());
    const auto books_shifted =
      detail::make_pq_encode_tile_codebooks(handle, *plan, book_shifted.data() + 1);
    rmm::device_uvector<uint8_t> codes(n_rows * row_len, stream);
    rmm::device_uvector<uint8_t> codes_shifted(n_rows * row_len + 1, stream);
    for (bool with_labels : {true, false}) {
      const uint32_t* vq_labels = with_labels ? labels.data() : nullptr;
      detail::pq_encode_tile(
        handle, books, data.data(), n_rows, vq.data(), n_vq, vq_labels, codes.data());
      detail::pq_encode_tile(handle,
                             books_shifted,
                             data_shifted.data() + 1,
                             n_rows,
                             vq_shifted.data() + 1,
                             n_vq,
                             vq_labels,
                             codes_shifted.data() + 1);
      ASSERT_TRUE(devArrMatch(
        codes.data(), codes_shifted.data() + 1, codes.size(), Compare<uint8_t>(), stream.get()))
        << "with_labels " << with_labels;
    }
  }
}
#endif

auto uniform_host_dataset(raft::resources const& handle, int64_t n_rows, int64_t dim)
{
  auto dataset = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
  raft::random::RngState rng(42ULL);
  raft::random::uniform(handle, rng, dataset.data_handle(), dataset.size(), 0.0f, 1.0f);
  auto host_dataset = raft::make_host_matrix<float, int64_t>(n_rows, dim);
  raft::copy(host_dataset.data_handle(),
             dataset.data_handle(),
             dataset.size(),
             raft::resource::get_cuda_stream(handle));
  raft::resource::sync_stream(handle);
  return host_dataset;
}

// Builds a quantizer from `dataset`, then returns the MSE of transform + inverse_transform over the
// first `dim` columns. Checks that inverse_transform writes its whole output and nothing past it.
double reconstruction_mse(raft::resources const& handle,
                          const params& ps,
                          raft::host_matrix_view<const float, int64_t> dataset,
                          int64_t dim)
{
  auto stream         = raft::resource::get_cuda_stream(handle);
  const int64_t n     = dataset.extent(0);
  const int64_t width = dataset.extent(1);
  auto d_dataset      = raft::make_device_matrix<float, int64_t>(handle, n, width);
  raft::copy(d_dataset.data_handle(), dataset.data_handle(), dataset.size(), stream);
  auto q = build(handle, ps, dataset);
  auto codes =
    raft::make_device_matrix<uint8_t, int64_t>(handle, n, get_quantized_dim(q.params_quantizer));
  auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, ps.use_vq ? n : 0);
  std::optional<raft::device_vector_view<uint32_t, int64_t>> labels_out      = std::nullopt;
  std::optional<raft::device_vector_view<const uint32_t, int64_t>> labels_in = std::nullopt;
  if (ps.use_vq) {
    labels_out = labels.view();
    labels_in  = raft::make_const_mdspan(labels.view());
  }
  transform(handle, q, raft::make_const_mdspan(d_dataset.view()), codes.view(), labels_out);

  constexpr int64_t kGuard  = 64;  // past the last row
  constexpr float kSentinel = -12345.0f;
  auto recon                = raft::make_device_vector<float, int64_t>(handle, n * width + kGuard);
  raft::matrix::fill(handle, recon.view(), kSentinel);
  inverse_transform(handle,
                    q,
                    raft::make_const_mdspan(codes.view()),
                    raft::make_device_matrix_view<float, int64_t>(recon.data_handle(), n, width),
                    labels_in);
  std::vector<float> h_recon(recon.size());
  raft::copy(h_recon.data(), recon.data_handle(), recon.size(), stream);
  raft::resource::sync_stream(handle);
  EXPECT_EQ(std::count(h_recon.begin(), h_recon.begin() + n * width, kSentinel), 0);
  EXPECT_EQ(std::count(h_recon.begin() + n * width, h_recon.end(), kSentinel), kGuard);

  double sse = 0.0;
  for (int64_t i = 0; i < n; i++) {
    for (int64_t j = 0; j < dim; j++) {
      double d = dataset(i, j) - h_recon[i * width + j];
      sse += d * d;
    }
  }
  return sse / double(n * dim);
}

// The batched subspace k-means (default) must quantize as well as the per-subspace loop, with the
// default number of iterations of each.
TEST(ProductQuantizationTestF, BatchedKmeansMatchesLoop)
{
  raft::resources handle;
  struct config {
    int64_t n_rows;
    int64_t dim;
    uint32_t pq_dim;
    uint32_t pq_bits;
    bool use_vq;
  };
  for (auto c : {config{20000, 64, 16, 8, false},
                 config{6000, 48, 16, 4, true},
                 config{20000, 112, 16, 8, false},    // pq_len 7
                 config{20000, 32, 32, 8, false}}) {  // pq_len 1: 1-D binary-search assign
    auto dataset = uniform_host_dataset(handle, c.n_rows, c.dim);
    params ps;
    ps.pq_bits      = c.pq_bits;
    ps.pq_dim       = c.pq_dim;
    ps.use_vq       = c.use_vq;
    ps.vq_n_centers = c.use_vq ? 8 : 0;
    auto mse        = [&](bool batched) {
      ps.use_batched_kmeans = batched;
      return reconstruction_mse(handle, ps, raft::make_const_mdspan(dataset.view()), c.dim);
    };
    const double loop_mse    = mse(false);
    const double batched_mse = mse(true);
    // Float atomics make the batched k-means nondeterministic: up to +0.8% over 130 runs.
    EXPECT_LT(batched_mse, 1.025 * loop_mse)
      << "pq_dim " << c.pq_dim << ", pq_bits " << c.pq_bits << ", use_vq " << c.use_vq;
  }
}

// pq_dim need not divide dim: the last subspace is zero-padded, which must quantize exactly like
// data with the zero columns appended.
TEST(ProductQuantizationTestF, NonDivisibleDim)
{
  raft::resources handle;
  constexpr int64_t kRows = 20000;
  struct config {
    int64_t dim;
    uint32_t pq_dim;
    uint32_t pq_bits;
    bool use_subspaces;
    bool batched;
    bool use_vq;
  };
  for (auto c : {config{26, 4, 8, true, true, false},  // pq_len 7
                 config{26, 4, 8, true, false, false},
                 config{26, 4, 4, true, true, false},
                 config{26, 4, 4, true, false, false},
                 config{26, 4, 8, false, false, false},
                 config{26, 4, 4, false, false, false},
                 config{10, 6, 8, true, true, false},  // pq_len 2: the last subspace is all padding
                 config{10, 6, 8, true, false, false},
                 config{10, 6, 8, false, false, false},
                 config{50, 8, 8, true, true, true}}) {  // pq_len 7 with VQ
    const int64_t pq_len = raft::div_rounding_up_safe<int64_t>(c.dim, c.pq_dim);
    auto dataset         = uniform_host_dataset(handle, kRows, c.dim);
    auto padded          = raft::make_host_matrix<float, int64_t>(kRows, c.pq_dim * pq_len);
    for (int64_t i = 0; i < kRows; i++) {
      for (int64_t j = 0; j < padded.extent(1); j++) {
        padded(i, j) = j < c.dim ? dataset(i, j) : 0.0f;
      }
    }
    params ps;
    ps.pq_bits            = c.pq_bits;
    ps.pq_dim             = c.pq_dim;
    ps.use_subspaces      = c.use_subspaces;
    ps.use_batched_kmeans = c.batched;
    ps.use_vq             = c.use_vq;
    ps.vq_n_centers       = c.use_vq ? 8 : 0;
    const double mse =
      reconstruction_mse(handle, ps, raft::make_const_mdspan(dataset.view()), c.dim);
    const double padded_mse =
      reconstruction_mse(handle, ps, raft::make_const_mdspan(padded.view()), c.dim);
    // k-means is not bit-reproducible; over 130 runs the batched k-means differed by up to 1.6%
    // and the loop by up to 0.3%.
    EXPECT_NEAR(mse, padded_mse, (c.batched ? 0.05 : 0.01) * padded_mse)
      << "dim " << c.dim << ", pq_dim " << c.pq_dim << ", pq_bits " << c.pq_bits
      << ", use_subspaces " << c.use_subspaces << ", batched " << c.batched << ", use_vq "
      << c.use_vq;
  }

  params ps;
  ps.pq_dim    = 27;  // more subspaces than dimensions
  auto dataset = uniform_host_dataset(handle, kRows, 26);
  EXPECT_THROW(build(handle, ps, raft::make_const_mdspan(dataset.view())), raft::logic_error);
}

// Define test cases with different parameters
template <typename T>
const std::vector<ProductQuantizationInputs<T>> inputs = {
  // Extreme cases
  {1, 64, 4, 8, cuvs::cluster::kmeans::kmeans_type::KMeansBalanced, 0, true, false, false, 42ULL},
  {512, 1, 8, 1, cuvs::cluster::kmeans::kmeans_type::KMeansBalanced, 0, true, true, false, 42ULL},
  {4096,
   1024,
   10,
   4,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   false,
   false,
   42ULL},
  {20, 2, 4, 1, cuvs::cluster::kmeans::kmeans_type::KMeansBalanced, 0, false, true, false, 42ULL},
  {200, 8, 7, 2, cuvs::cluster::kmeans::kmeans_type::KMeans, 2, false, true, false, 42ULL},
  {299,
   3000,
   8,
   64,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  // Small dataset
  {100,
   64,
   4,
   8,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   false,
   false,
   42ULL},

  // Small dataset with bigger dims
  {100,
   90,
   6,
   10,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   false,
   true,
   42ULL},
  {300, 128, 7, 32, cuvs::cluster::kmeans::kmeans_type::KMeansBalanced, 0, true, true, true, 42ULL},

  // Medium dataset
  {500, 40, 5, 8, cuvs::cluster::kmeans::kmeans_type::KMeans, 0, false, false, false, 42ULL},
  {500, 60, 6, 6, cuvs::cluster::kmeans::kmeans_type::KMeansBalanced, 4, true, true, true, 42ULL},
  {500, 128, 5, 8, cuvs::cluster::kmeans::kmeans_type::KMeans, 0, true, false, false, 42ULL},

  // Larger dataset
  {1000, 320, 8, 64, cuvs::cluster::kmeans::kmeans_type::KMeans, 0, true, true, false, 42ULL},
  {1000,
   384,
   8,
   64,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   true,
   true,
   false,
   42ULL},
  {1000,
   40,
   4,
   10,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   false,
   false,
   42ULL},
  {3000, 1024, 4, 32, cuvs::cluster::kmeans::kmeans_type::KMeans, 0, false, false, false, 42ULL},
  {1000,
   2048,
   4,
   128,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   true,
   true,
   false,
   42ULL},

  // Long subspaces and large codebooks
  {2000,
   256,
   5,
   8,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  {3000,
   512,
   6,
   8,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   10,
   true,
   true,
   true,
   42ULL},
  {20000,
   256,
   10,
   16,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  {5000,
   352,
   11,
   11,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   4,
   true,
   true,
   false,
   42ULL},
  {70000,
   64,
   8,
   8,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  // Subspaces that the cuTile encoder reads through padded copies, with the VQ centers subtracted
  {20000,
   96,
   10,
   16,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  {10000,
   64,
   12,
   32,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  {3000, 21, 8, 3, cuvs::cluster::kmeans::kmeans_type::KMeansBalanced, 6, true, true, true, 42ULL},
  {2000,
   330,
   7,
   10,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   5,
   true,
   true,
   false,
   42ULL},
  // Subspaces of two elements, which the cuTile encoder reads in place
  {1000,
   50,
   4,
   25,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   8,
   true,
   true,
   false,
   42ULL},
  // More than one batch
  {140000,
   64,
   8,
   4,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  {140000,
   60,
   9,
   4,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   8,
   true,
   true,
   true,
   42ULL},

  // Benchmark datasets
  {50000,
   1024,
   8,
   128,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   0,
   false,
   true,
   false,
   42ULL},
  {50000,
   2048,
   8,
   128,
   cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
   10,
   true,
   true,
   true,
   42ULL}};

typedef ProductQuantizationTest<float> ProductQuantizationTestF;
TEST_P(ProductQuantizationTestF, Result) { this->testProductQuantizationFromDataset(); }

INSTANTIATE_TEST_CASE_P(ProductQuantizationTests,
                        ProductQuantizationTestF,
                        ::testing::ValuesIn(inputs<float>));

}  // namespace cuvs::preprocessing::quantize::pq
