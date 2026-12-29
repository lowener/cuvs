/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/dataset/type.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/integer_utils.hpp>

#include <cstdint>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace preprocessing::quantize::osq {

/**
 * @defgroup osq-preprocessing Optimized Scalar Quantizer utilities
 * @{
 */

/**
 * Storage layout of OSQ quantized component codes in each dataset row.
 * packed_1b: Each dimension is quantized to a single bit and packed into bytes. Reflects
 * Lucene's OptimizedScalarQuantizer.packAsBinary.
 * transposed_2b: Each dimension is quantized to 2 bits, stored as 2 bitplanes.
 * Reflects Lucene's OptimizedScalarQuantizer.transposeDibit. SIMT popc path only
 * (paired with a transposed_4b or packed_1b operand);
 * transposed_4b: Each dimension is quantized to 4 bits, optimized for bitwise operations.
 * Reflects Lucene's OptimizedScalarQuantizer.transposeHalfByte. the first bit of
 * every dimension is in the first set dimensions bits, or (dimensions/8)
 * bytes. The second, third, and fourth bits are in the second, third, and
 * fourth set of dimensions bits, respectively. Format used for queries.
 * packed_4b: Each dimension is quantized to 4 bits, two values are packed into each output
 * byte.
 * packed_7b: Each dimension is quantized to 7 bits and treated as a signed value.
 * packed_8b: Each dimension is quantized to 8 bits and treated as an unsigned value.
 */
enum class osq_code_layout {
  packed_1b,
  transposed_2b,
  transposed_4b,
  packed_4b,
  packed_7b,
  packed_8b,
};

/**
 * Bit width of a layout.
 */
constexpr auto get_bit_width(osq_code_layout layout) noexcept -> uint32_t
{
  switch (layout) {
    case osq_code_layout::packed_1b: return 1;
    case osq_code_layout::transposed_2b: return 2;
    case osq_code_layout::transposed_4b:
    case osq_code_layout::packed_4b: return 4;
    case osq_code_layout::packed_7b: return 7;
    case osq_code_layout::packed_8b: return 8;
  }
  return 0;
}

/** Bytes one row of @p dim components occupies once encoded in @p layout. */
constexpr auto get_encoded_row_length(uint32_t dim, osq_code_layout layout) noexcept -> uint32_t
{
  switch (layout) {
    case osq_code_layout::packed_1b: return raft::div_rounding_up_safe(dim, 8u);
    case osq_code_layout::transposed_2b: return 2 * raft::div_rounding_up_safe(dim, 8u);
    case osq_code_layout::transposed_4b: return 4 * raft::div_rounding_up_safe(dim, 8u);
    case osq_code_layout::packed_4b: return raft::div_rounding_up_safe(dim, 2u);
    case osq_code_layout::packed_7b: return dim;
    case osq_code_layout::packed_8b: return dim;
  }
  return 0;
}

/**
 * @brief Non-owning view of an OSQ quantizer.
 *
 * The view owns neither the centroid nor its norm, so the quantizer it was taken from has to
 * outlive it.
 *
 * @tparam T data element type; const for a read-only view
 */
template <typename T>
struct quantizer_view {
  using norm_type = std::conditional_t<std::is_const_v<T>, const float, float>;

  /** Centroid shared by every row; rows are encoded relative to it. */
  raft::device_vector_view<T, int64_t> centroid;
  /** Squared L2 norm of the centroid, ||c||^2. */
  // NOTE: a scalar mdspan has a static extent, so it has no default constructor of its own.
  raft::device_scalar_view<norm_type, int64_t> centroid_norm_sq{static_cast<norm_type*>(nullptr)};
  /** Code layout of the encoded rows. */
  osq_code_layout layout{osq_code_layout::packed_1b};
  /** Metric the per-row additional corrections are computed for. */
  cuvs::distance::DistanceType metric{cuvs::distance::DistanceType::L2Expanded};

  [[nodiscard]] constexpr auto dim() const noexcept -> uint32_t
  {
    return static_cast<uint32_t>(centroid.extent(0));
  }

  /** A mutable view decays to the read-only one, the way an mdspan does. */
  template <typename U>
  operator quantizer_view<U>() const noexcept  // NOLINT(google-explicit-constructor)
    requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
  {
    return quantizer_view<U>{
      raft::make_const_mdspan(centroid), raft::make_const_mdspan(centroid_norm_sq), layout, metric};
  }
};

/**
 * @brief Optimized Scalar Quantizer (OSQ) is a vector-quantization approach used in Apache Lucene
 * and Elasticsearch. It builds on ideas introduced in RaBitQ
 * ([Gao and Long](https://arxiv.org/pdf/2405.12497), [Gao et
 * al.](https://arxiv.org/pdf/2409.09913)): residual codes around a centroid, corrective factors,
 * and efficient bitwise comparison of codes at different bit widths. Lucene implements this as
 * `OptimizedScalarQuantizer` with packed and bit-plane layouts.
 *
 * OSQ in cuVS is designed to be compatible with the Lucene/Elasticsearch dataset: a single shared
 * centroid, no random rotation, and OSQ codes.
 *
 * RaBitQ and OSQ in cuVS both compress centroid-relative vectors to low-bit codes and retain
 * additional per-vector information so search is better than naïve sign-bit comparison. They differ
 * in transformation and scale representation. RaBitQ commonly separates residual magnitude from
 * direction, then applies a random orthogonal rotation before binary coding; OSQ uses per-vector
 * scalar intervals to interpret the compressed residual codes.
 *
 * The quantizer is the manifest of a `device_osq_dataset`: it states how the rows of the
 * dataset are encoded. Two datasets encoding the same rows in different layouts against the same
 * centroid form the document and query sides of an asymmetric distance.
 *
 * @tparam T data element type
 */
template <typename T>
struct quantizer {
  static_assert(!std::is_const_v<T>, "An owning quantizer cannot hold const elements.");

  using view_type       = quantizer_view<T>;
  using const_view_type = quantizer_view<const T>;

  /** Centroid shared by every row; rows are encoded relative to it. */
  raft::device_vector<T, int64_t> centroid;
  /** Squared L2 norm of the centroid, ||c||^2. */
  raft::device_scalar<float, int64_t> centroid_norm_sq;
  /** Code layout of the encoded rows. */
  osq_code_layout layout{osq_code_layout::packed_1b};
  /** Metric the per-row additional corrections are computed for. */
  cuvs::distance::DistanceType metric{cuvs::distance::DistanceType::L2Expanded};

  quantizer(raft::resources const& res,
            uint32_t dim,
            osq_code_layout layout              = osq_code_layout::packed_1b,
            cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
    : centroid{raft::make_device_vector<T, int64_t>(res, static_cast<int64_t>(dim))},
      centroid_norm_sq{raft::make_device_scalar<float, int64_t>(res)},
      layout{layout},
      metric{metric}
  {
  }

  [[nodiscard]] auto dim() const noexcept -> uint32_t
  {
    return static_cast<uint32_t>(centroid.extent(0));
  }
  [[nodiscard]] auto view() noexcept -> view_type
  {
    return view_type{centroid.view(), centroid_norm_sq.view(), layout, metric};
  }
  [[nodiscard]] auto view() const noexcept -> const_view_type
  {
    return const_view_type{centroid.view(), centroid_norm_sq.view(), layout, metric};
  }
};

/**
 * layout: The code layout of the encoded rows.
 * metric: Used for selecting the per-row additional correction: ||x - c||^2 for L2, x.c otherwise.
 * lambda: Relative interval weight of the quantization error against the norm-preserving term of
 * the loss.
 * iters: Coordinate descent iterations per row.
 */
struct params {
  osq_code_layout layout              = osq_code_layout::packed_1b;
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  float lambda                        = 0.1f;
  int iters                           = 5;
};

/**
 * The data of an OSQ dataset: the rows encoded in the layout of its quantizer.
 *
 * It holds arrays for an owning dataset and spans for a view of it.
 *
 * @tparam CodesT the type of the code matrix [n_rows, the encoded row length]
 * @tparam VectorT the type of the per-row vectors [n_rows]
 * @tparam SumsT the type of the per-row code sums [n_rows]
 */
template <typename CodesT, typename VectorT, typename SumsT>
struct osq_encoding {
  /** Encoded rows, `get_encoded_row_length(dim, layout)` bytes per row. */
  CodesT codes;
  /** Per-row lower bound of the quantization interval, relative to the centroid. */
  VectorT lower_intervals;
  /** Per-row upper bound of the quantization interval, relative to the centroid. */
  VectorT upper_intervals;
  /** Per-row correction: ||x - c||^2 for L2 metrics, x.c otherwise. */
  VectorT additional_corrections;
  /** Per-row sum of the codes. */
  SumsT quantized_component_sums;
  /** Per-row step between consecutive codes: (upper - lower) / (2^bits - 1). */
  VectorT dequant_delta;
  /** Per-row dequant_delta * quantized_component_sums. */
  VectorT dequant_sum_delta;
  /** Per-row squared norm in the original (un-centered) vector space, ||x||^2. */
  VectorT row_norm;

  /** The spans over the arrays. */
  [[nodiscard]] auto view() noexcept
  {
    return osq_encoding<typename CodesT::view_type,
                        typename VectorT::view_type,
                        typename SumsT::view_type>{codes.view(),
                                                   lower_intervals.view(),
                                                   upper_intervals.view(),
                                                   additional_corrections.view(),
                                                   quantized_component_sums.view(),
                                                   dequant_delta.view(),
                                                   dequant_sum_delta.view(),
                                                   row_norm.view()};
  }

  /** The read-only spans over the arrays. */
  [[nodiscard]] auto view() const noexcept
  {
    return osq_encoding<typename CodesT::const_view_type,
                        typename VectorT::const_view_type,
                        typename SumsT::const_view_type>{codes.view(),
                                                         lower_intervals.view(),
                                                         upper_intervals.view(),
                                                         additional_corrections.view(),
                                                         quantized_component_sums.view(),
                                                         dequant_delta.view(),
                                                         dequant_sum_delta.view(),
                                                         row_norm.view()};
  }
};

/**
 * @brief OSQ dataset specification: device-side, as the kernels read the codes in the device
 * memory, with `float` per-row terms, as the kernels use.
 *
 * The manifest is the OSQ quantizer that produced the codes (the centroid is stored in the value
 * type of the dataset), so the logical dimension never has to be guessed from the padded byte
 * width of the encoded rows: the quantizer knows it.
 */
struct osq_spec {
  using code_type   = uint8_t;
  using math_type   = float;
  using sum_type    = int32_t;
  using codes_type  = raft::device_matrix<code_type, int64_t>;
  using vector_type = raft::device_vector<math_type, int64_t>;
  using sums_type   = raft::device_vector<sum_type, int64_t>;

  using data_type            = osq_encoding<codes_type, vector_type, sums_type>;
  using data_view_type       = osq_encoding<typename codes_type::view_type,
                                            typename vector_type::view_type,
                                            typename sums_type::view_type>;
  using const_data_view_type = osq_encoding<typename codes_type::const_view_type,
                                            typename vector_type::const_view_type,
                                            typename sums_type::const_view_type>;
  template <typename T, typename IdxT>
  struct apply {
    static constexpr bool is_device_accessible = true;
    using value_type                           = std::remove_const_t<T>;
    using index_type                           = std::remove_const_t<IdxT>;
    using code_type                            = osq_spec::code_type;
    using math_type                            = osq_spec::math_type;
    using data_type                            = osq_spec::data_type;
    using data_view_type                       = osq_spec::data_view_type;
    using const_data_view_type                 = osq_spec::const_data_view_type;

    using manifest_type            = quantizer<value_type>;
    using manifest_view_type       = quantizer_view<value_type>;
    using const_manifest_view_type = quantizer_view<const value_type>;

    [[nodiscard]] static auto get_data_view(data_type& d) noexcept -> data_view_type
    {
      return d.view();
    }
    [[nodiscard]] static auto get_data_const_view(const data_type& d) noexcept
      -> const_data_view_type
    {
      return d.view();
    }
    [[nodiscard]] static auto get_data_const_view(data_view_type d) noexcept -> const_data_view_type
    {
      return {raft::make_const_mdspan(d.codes),
              raft::make_const_mdspan(d.lower_intervals),
              raft::make_const_mdspan(d.upper_intervals),
              raft::make_const_mdspan(d.additional_corrections),
              raft::make_const_mdspan(d.quantized_component_sums),
              raft::make_const_mdspan(d.dequant_delta),
              raft::make_const_mdspan(d.dequant_sum_delta),
              raft::make_const_mdspan(d.row_norm)};
    }

    [[nodiscard]] static auto get_manifest_view(manifest_type& m) noexcept -> manifest_view_type
    {
      return m.view();
    }
    [[nodiscard]] static auto get_manifest_const_view(const manifest_type& m) noexcept
      -> const_manifest_view_type
    {
      return m.view();
    }
    [[nodiscard]] static auto get_manifest_const_view(manifest_view_type m) noexcept
      -> const_manifest_view_type
    {
      return m;
    }

    // NOTE: the shape accessors take the data in either form - the storage an owning dataset holds,
    // or the view a `dataset_view` holds.
    [[nodiscard]] static constexpr auto get_n_rows(const auto& d) noexcept -> index_type
    {
      return static_cast<index_type>(d.codes.extent(0));
    }
    // NOTE: the dimension is the quantizer's; the encoded rows only know their byte length.
    [[nodiscard]] static constexpr auto get_dim(const auto&, const auto& manifest) noexcept
      -> uint32_t
    {
      return manifest.dim();
    }
  };
};

template <typename T, typename IdxT>
using osq_dataset = cuvs::dataset<T, IdxT, osq_spec>;
/** OSQ is a device-side dataset: the kernels read the codes in the device memory. */
template <typename T, typename IdxT>
using device_osq_dataset = osq_dataset<T, IdxT>;
template <typename T, typename IdxT>
using device_osq_dataset_view = typename device_osq_dataset<T, IdxT>::view_type;
/** The read-only view of a device OSQ dataset, which the indexes built from it take. */
template <typename T, typename IdxT>
using device_osq_dataset_const_view = typename device_osq_dataset<T, IdxT>::const_view_type;

/**
 * @brief Encodes a dataset into a new OSQ dataset: allocates it, builds its quantizer from the
 * rows of @p dense_dataset, and encodes them in `params.layout`.
 *
 * The two sides of an asymmetric distance are two calls on the same rows with different layouts.
 * Each call computes its own centroid, which may differ between the calls in the last bits.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::osq::params params;
 * auto osq_dataset =
 *   cuvs::preprocessing::quantize::osq::make_device_osq_dataset(handle, params, dense_dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configuration for OSQ encoding, e.g. layout, metric, lambda, iters
 * @param[in] dense_dataset a row-major matrix view on device
 *
 * @return the encoded OSQ dataset
 */
device_osq_dataset<float, int64_t> make_device_osq_dataset(
  raft::resources const& res,
  const params params,
  raft::device_matrix_view<const float, int64_t> dense_dataset);

/**
 * @brief Allocates an OSQ dataset of the shape `transform` writes, leaving its contents
 * uninitialized.
 *
 * The rows are allocated in `params.layout`. The quantizer records `params.layout` and
 * `params.metric`, and holds room for a centroid of @p dim components.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::osq::params params;
 * auto osq_dataset =
 *   cuvs::preprocessing::quantize::osq::allocate_device_osq_dataset(handle, params, n_rows, dim);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configuration for OSQ encoding; only layout and metric are used
 * @param[in] n_rows number of rows
 * @param[in] dim number of components of each row before encoding
 *
 * @return an uninitialized OSQ dataset
 */
device_osq_dataset<float, int64_t> allocate_device_osq_dataset(raft::resources const& res,
                                                               const params params,
                                                               int64_t n_rows,
                                                               uint32_t dim);

/**
 * @brief Builds an OSQ quantizer from a dataset: computes the centroid shared by every row, and its
 * squared norm, into @p quantizer.
 *
 * The quantizer is typically the manifest of an OSQ dataset from `allocate_device_osq_dataset`.
 * Its dimension has to match the one of @p dense_dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::osq::params params;
 * auto osq_dataset = cuvs::preprocessing::quantize::osq::allocate_device_osq_dataset(
 *   handle, params, dense_dataset.extent(0), dense_dataset.extent(1));
 * cuvs::preprocessing::quantize::osq::build(handle, dense_dataset, osq_dataset.manifest_view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] dense_dataset a row-major matrix view on device
 * @param[out] quantizer a view of the OSQ quantizer to write the centroid into
 */
void build(raft::resources const& res,
           raft::device_matrix_view<const float, int64_t> dense_dataset,
           quantizer_view<float> quantizer);

/**
 * @brief Encodes a dataset into an OSQ dataset, against the centroid in the manifest of the OSQ
 * dataset.
 *
 * The output receives the rows encoded in the layout of its quantizer. The manifest of @p out has
 * to hold the quantizer already, from a previous call to `build`, and its layout and metric have
 * to be the ones of @p params.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::osq::params params;
 * auto osq_dataset = cuvs::preprocessing::quantize::osq::allocate_device_osq_dataset(
 *   handle, params, dense_dataset.extent(0), dense_dataset.extent(1));
 * cuvs::preprocessing::quantize::osq::build(handle, dense_dataset, osq_dataset.manifest_view());
 * cuvs::preprocessing::quantize::osq::transform(handle, params, dense_dataset, osq_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configuration for OSQ encoding, e.g. layout, metric, lambda, iters
 * @param[in] dense_dataset a row-major matrix view on device
 * @param[inout] out a view of the OSQ dataset whose manifest holds the quantizer, to write the
 * encoding into
 */
void transform(raft::resources const& res,
               const params params,
               raft::device_matrix_view<const float, int64_t> dense_dataset,
               device_osq_dataset_view<float, int64_t> out);

/** @} */  // end of osq group

namespace helpers {
/**
 * Derives dequant_delta from lower/upper_intervals and the layout's code width, and
 * dequant_sum_delta from that delta and quantized_component_sums.
 */
void resolve_dequant_factors(
  raft::resources const& res,
  raft::device_vector_view<float, int64_t> dequant_delta,
  raft::device_vector_view<float, int64_t> dequant_sum_delta,
  raft::device_vector_view<const float, int64_t> lower_intervals,
  raft::device_vector_view<const float, int64_t> upper_intervals,
  raft::device_vector_view<const int32_t, int64_t> quantized_component_sums,
  osq_code_layout layout);
}  // namespace helpers

}  // namespace preprocessing::quantize::osq
}  // namespace CUVS_EXPORT cuvs
