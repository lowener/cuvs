/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/preprocessing/quantize/osq.h>
#include <cuvs/preprocessing/quantize/osq.hpp>

#include "../../core/exceptions.hpp"
#include "../../core/interop.hpp"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/interruptible.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <utility>

namespace {

/**
 * What a quantizer view handle refers to: the caller's rows, encoded in one layout, read as an OSQ
 * dataset; `cuvsDatasetMakeOsqView` pairs two of them for an asymmetric distance.
 */
template <typename T>
using quantizer_view_handle_t =
  cuvs::preprocessing::quantize::osq::device_osq_dataset_const_view<T, int64_t>;

template <typename T>
void destroy_quantizer_view(void* ptr)
{
  std::unique_ptr<quantizer_view_handle_t<T>> view{
    reinterpret_cast<quantizer_view_handle_t<T>*>(ptr)};
  RAFT_CUDA_TRY_NO_THROW(
    cudaFree(const_cast<float*>(view->manifest_view().centroid_norm_sq.data_handle())));
}

auto to_cpp_layout(cuvsOsqCodeLayout_t layout)
  -> cuvs::preprocessing::quantize::osq::osq_code_layout
{
  using layout_t = cuvs::preprocessing::quantize::osq::osq_code_layout;
  switch (layout) {
    case CUVS_OSQ_CODE_LAYOUT_PACKED_1B: return layout_t::packed_1b;
    case CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_2B: return layout_t::transposed_2b;
    case CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_4B: return layout_t::transposed_4b;
    case CUVS_OSQ_CODE_LAYOUT_PACKED_4B: return layout_t::packed_4b;
    case CUVS_OSQ_CODE_LAYOUT_PACKED_7B: return layout_t::packed_7b;
    case CUVS_OSQ_CODE_LAYOUT_PACKED_8B: return layout_t::packed_8b;
  }
  RAFT_FAIL("Invalid OSQ code layout %d", static_cast<int>(layout));
}

template <typename T>
void destroy_owned(void* ptr)
{
  delete reinterpret_cast<T*>(ptr);
}

auto to_cpp_params(cuvsOsqQuantizerParams const& params)
  -> cuvs::preprocessing::quantize::osq::params
{
  return cuvs::preprocessing::quantize::osq::params{
    to_cpp_layout(params.layout),
    static_cast<cuvs::distance::DistanceType>(params.metric),
    params.lambda,
    params.iters};
}

auto float_dataset_from_dlpack(DLManagedTensor* dataset_tensor, const char* caller)
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  RAFT_EXPECTS(dataset_tensor != nullptr, "%s: null dataset", caller);
  const auto& dataset = dataset_tensor->dl_tensor;
  RAFT_EXPECTS(dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32,
               "%s: unsupported dataset dtype: code=%d, bits=%d",
               caller,
               dataset.dtype.code,
               dataset.dtype.bits);
  RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(dataset),
               "%s: dataset must be accessible on device memory",
               caller);
  return cuvs::core::from_dlpack<raft::device_matrix_view<const float, int64_t, raft::row_major>>(
    dataset_tensor);
}

/** Centroid of a quantizer from cuvsOsqQuantizerBuild, or of a float32 quantizer view. */
auto get_cpp_centroid_view(cuvsOsqQuantizer_t quantizer)
  -> cuvs::preprocessing::quantize::osq::quantizer_view<const float>
{
  RAFT_EXPECTS(quantizer != nullptr && quantizer->addr != 0,
               "cuvsOsqQuantizerTransform: null quantizer");
  RAFT_EXPECTS(quantizer->dtype.code == kDLFloat && quantizer->dtype.bits == 32,
               "cuvsOsqQuantizerTransform: unsupported centroid dtype: code=%d, bits=%d",
               quantizer->dtype.code,
               quantizer->dtype.bits);
  if (quantizer->is_owning) {
    return std::as_const(*reinterpret_cast<cuvs::preprocessing::quantize::osq::quantizer<float>*>(
                           quantizer->addr))
      .view();
  }
  return reinterpret_cast<quantizer_view_handle_t<float>*>(quantizer->addr)->manifest_view();
}

template <typename T>
auto make_cpp_quantizer_view(
  DLManagedTensor* codes_tensor,
  DLManagedTensor* lower_intervals_tensor,
  DLManagedTensor* upper_intervals_tensor,
  DLManagedTensor* additional_corrections_tensor,
  DLManagedTensor* quantized_component_sums_tensor,
  DLManagedTensor* centroid_tensor,
  DLManagedTensor* dequant_delta_tensor,
  DLManagedTensor* dequant_sum_delta_tensor,
  DLManagedTensor* row_norm_tensor,
  cuvsOsqCodeLayout_t c_layout,
  cuvsDistanceType metric,
  raft::device_scalar_view<const float, int64_t> centroid_norm_sq)
  -> quantizer_view_handle_t<T>
{
  using view_t          = quantizer_view_handle_t<T>;
  using codes_view_t    = raft::device_matrix_view<const uint8_t, int64_t>;
  using float_view_t    = raft::device_vector_view<const float, int64_t>;
  using int_view_t      = raft::device_vector_view<const int32_t, int64_t>;
  using centroid_view_t = raft::device_vector_view<const T, int64_t>;

  auto codes       = cuvs::core::from_dlpack<codes_view_t>(codes_tensor);
  auto lower       = cuvs::core::from_dlpack<float_view_t>(lower_intervals_tensor);
  auto upper       = cuvs::core::from_dlpack<float_view_t>(upper_intervals_tensor);
  auto corrections = cuvs::core::from_dlpack<float_view_t>(additional_corrections_tensor);
  auto sums        = cuvs::core::from_dlpack<int_view_t>(quantized_component_sums_tensor);
  auto centroid    = cuvs::core::from_dlpack<centroid_view_t>(centroid_tensor);
  auto delta       = cuvs::core::from_dlpack<float_view_t>(dequant_delta_tensor);
  auto sum_delta   = cuvs::core::from_dlpack<float_view_t>(dequant_sum_delta_tensor);
  auto row_norm    = cuvs::core::from_dlpack<float_view_t>(row_norm_tensor);
  auto layout      = to_cpp_layout(c_layout);

  const auto n_rows = codes.extent(0);
  const auto dim    = static_cast<uint32_t>(centroid.extent(0));
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "cuvsOsqQuantizerCreateView: quantizer must not be empty");
  RAFT_EXPECTS(
    codes.extent(1) ==
      static_cast<int64_t>(cuvs::preprocessing::quantize::osq::get_encoded_row_length(dim, layout)),
    "cuvsOsqQuantizerCreateView: code row length does not match the dimension and layout");
  RAFT_EXPECTS(
    lower.extent(0) == n_rows && upper.extent(0) == n_rows && corrections.extent(0) == n_rows &&
      sums.extent(0) == n_rows && delta.extent(0) == n_rows && sum_delta.extent(0) == n_rows &&
      row_norm.extent(0) == n_rows,
    "cuvsOsqQuantizerCreateView: every correction vector must contain one value per row");

  return view_t{
    typename view_t::data_view_type{
      codes, lower, upper, corrections, sums, delta, sum_delta, row_norm},
    typename view_t::manifest_view_type{
      centroid, centroid_norm_sq, layout, static_cast<cuvs::distance::DistanceType>(metric)}};
}

template <typename T>
void make_and_bind_quantizer_view(
  cuvsOsqQuantizer_t* output,
  DLDataType dtype,
  DLManagedTensor* codes,
  DLManagedTensor* lower_intervals,
  DLManagedTensor* upper_intervals,
  DLManagedTensor* additional_corrections,
  DLManagedTensor* quantized_component_sums,
  DLManagedTensor* centroid,
  DLManagedTensor* dequant_delta,
  DLManagedTensor* dequant_sum_delta,
  DLManagedTensor* row_norm,
  cuvsOsqCodeLayout_t layout,
  cuvsDistanceType metric,
  float centroid_norm_sq)
{
  // The norm arrives by value, transfer it to device memory
  float* device_norm_sq = nullptr;
  RAFT_CUDA_TRY(cudaMalloc(&device_norm_sq, sizeof(float)));
  try {
    // The C API doesn't take a stream, so construct one to copy the norm to device memory
    // This is a temporary workaround until the C API takes a stream.
    const cuda::stream_ref stream{cudaStream_t{}};
    raft::copy(device_norm_sq, &centroid_norm_sq, 1, stream);
    raft::interruptible::synchronize(stream);

    auto view = std::make_unique<quantizer_view_handle_t<T>>(make_cpp_quantizer_view<T>(
      codes,
      lower_intervals,
      upper_intervals,
      additional_corrections,
      quantized_component_sums,
      centroid,
      dequant_delta,
      dequant_sum_delta,
      row_norm,
      layout,
      metric,
      raft::make_device_scalar_view<const float, int64_t>(device_norm_sq)));

    auto handle          = std::make_unique<cuvsOsqQuantizer>();
    handle->addr         = reinterpret_cast<uintptr_t>(view.release());
    handle->destroy_addr = &destroy_quantizer_view<T>;
    handle->dtype        = dtype;
    handle->is_owning    = false;
    *output              = handle.release();
  } catch (...) {
    RAFT_CUDA_TRY_NO_THROW(cudaFree(device_norm_sq));
    throw;
  }
}

}  // namespace

extern "C" cuvsError_t cuvsOsqQuantizerCreateView(
  DLManagedTensor* codes,
  DLManagedTensor* lower_intervals,
  DLManagedTensor* upper_intervals,
  DLManagedTensor* additional_corrections,
  DLManagedTensor* quantized_component_sums,
  DLManagedTensor* centroid,
  DLManagedTensor* dequant_delta,
  DLManagedTensor* dequant_sum_delta,
  DLManagedTensor* row_norm,
  cuvsOsqCodeLayout_t layout,
  cuvsDistanceType metric,
  float centroid_norm_sq,
  cuvsOsqQuantizer_t* quantizer)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(quantizer != nullptr, "cuvsOsqQuantizerCreateView: null output");
    *quantizer = nullptr;
    RAFT_EXPECTS(codes != nullptr && lower_intervals != nullptr && upper_intervals != nullptr &&
                   additional_corrections != nullptr && quantized_component_sums != nullptr &&
                   centroid != nullptr && dequant_delta != nullptr &&
                   dequant_sum_delta != nullptr && row_norm != nullptr,
                 "cuvsOsqQuantizerCreateView: null tensor");
    auto dtype = centroid->dl_tensor.dtype;
    if (dtype.code == kDLFloat && dtype.bits == 32) {
      make_and_bind_quantizer_view<float>(quantizer,
                                          dtype,
                                          codes,
                                          lower_intervals,
                                          upper_intervals,
                                          additional_corrections,
                                          quantized_component_sums,
                                          centroid,
                                          dequant_delta,
                                          dequant_sum_delta,
                                          row_norm,
                                          layout,
                                          metric,
                                          centroid_norm_sq);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      make_and_bind_quantizer_view<half>(quantizer,
                                         dtype,
                                         codes,
                                         lower_intervals,
                                         upper_intervals,
                                         additional_corrections,
                                         quantized_component_sums,
                                         centroid,
                                         dequant_delta,
                                         dequant_sum_delta,
                                         row_norm,
                                         layout,
                                         metric,
                                         centroid_norm_sq);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      make_and_bind_quantizer_view<int8_t>(quantizer,
                                           dtype,
                                           codes,
                                           lower_intervals,
                                           upper_intervals,
                                           additional_corrections,
                                           quantized_component_sums,
                                           centroid,
                                           dequant_delta,
                                           dequant_sum_delta,
                                           row_norm,
                                           layout,
                                           metric,
                                           centroid_norm_sq);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      make_and_bind_quantizer_view<uint8_t>(quantizer,
                                            dtype,
                                            codes,
                                            lower_intervals,
                                            upper_intervals,
                                            additional_corrections,
                                            quantized_component_sums,
                                            centroid,
                                            dequant_delta,
                                            dequant_sum_delta,
                                            row_norm,
                                            layout,
                                            metric,
                                            centroid_norm_sq);
    } else {
      RAFT_FAIL("cuvsOsqQuantizerCreateView: unsupported centroid dtype: code=%d, bits=%d",
                dtype.code,
                dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsOsqQuantizerParamsCreate(cuvsOsqQuantizerParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(params != nullptr, "cuvsOsqQuantizerParamsCreate: null output");
    *params = new cuvsOsqQuantizerParams{
      .layout = CUVS_OSQ_CODE_LAYOUT_PACKED_1B, .metric = L2Expanded, .lambda = 0.1f, .iters = 5};
  });
}

extern "C" cuvsError_t cuvsOsqQuantizerParamsDestroy(cuvsOsqQuantizerParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsOsqQuantizerBuild(cuvsResources_t res,
                                             DLManagedTensor* dataset,
                                             cuvsOsqQuantizer_t* quantizer)
{
  return cuvs::core::translate_exceptions([=] {
    using quantizer_t = cuvs::preprocessing::quantize::osq::quantizer<float>;
    RAFT_EXPECTS(quantizer != nullptr, "cuvsOsqQuantizerBuild: null output");
    *quantizer = nullptr;
    RAFT_EXPECTS(res != 0, "cuvsOsqQuantizerBuild: null resources handle");
    auto* res_ptr          = reinterpret_cast<raft::resources*>(res);
    const auto cpp_dataset = float_dataset_from_dlpack(dataset, "cuvsOsqQuantizerBuild");
    auto built =
      std::make_unique<quantizer_t>(*res_ptr, static_cast<uint32_t>(cpp_dataset.extent(1)));
    cuvs::preprocessing::quantize::osq::build(*res_ptr, cpp_dataset, built->view());

    auto handle          = std::make_unique<cuvsOsqQuantizer>();
    handle->addr         = reinterpret_cast<uintptr_t>(built.release());
    handle->destroy_addr = &destroy_owned<quantizer_t>;
    handle->dtype        = DLDataType{kDLFloat, 32, 1};
    handle->is_owning    = true;
    *quantizer           = handle.release();
  });
}

extern "C" cuvsError_t cuvsOsqQuantizerTransform(cuvsResources_t res,
                                                 cuvsOsqQuantizerParams_t params,
                                                 cuvsOsqQuantizer_t quantizer,
                                                 DLManagedTensor* dataset,
                                                 cuvsDataset_t* osq_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    using dataset_t = cuvs::preprocessing::quantize::osq::device_osq_dataset<float, int64_t>;
    RAFT_EXPECTS(osq_dataset != nullptr, "cuvsOsqQuantizerTransform: null output");
    *osq_dataset = nullptr;
    RAFT_EXPECTS(params != nullptr, "cuvsOsqQuantizerTransform: null params");
    RAFT_EXPECTS(res != 0, "cuvsOsqQuantizerTransform: null resources handle");
    auto* res_ptr            = reinterpret_cast<raft::resources*>(res);
    const auto cpp_params    = to_cpp_params(*params);
    const auto cpp_quantizer = get_cpp_centroid_view(quantizer);
    const auto cpp_dataset   = float_dataset_from_dlpack(dataset, "cuvsOsqQuantizerTransform");
    auto encoded = std::make_unique<dataset_t>(
      cuvs::preprocessing::quantize::osq::allocate_device_osq_dataset(
        *res_ptr, cpp_params, cpp_dataset.extent(0), cpp_quantizer.dim()));
    const auto manifest = encoded->manifest_view();
    const auto stream   = raft::resource::get_cuda_stream(*res_ptr);
    raft::copy(manifest.centroid.data_handle(),
               cpp_quantizer.centroid.data_handle(),
               cpp_quantizer.dim(),
               stream);
    raft::copy(manifest.centroid_norm_sq.data_handle(),
               cpp_quantizer.centroid_norm_sq.data_handle(),
               1,
               stream);
    cuvs::preprocessing::quantize::osq::transform(
      *res_ptr, cpp_params, cpp_dataset, encoded->view());

    auto handle          = std::make_unique<cuvsDataset>();
    handle->addr         = reinterpret_cast<uintptr_t>(encoded.release());
    handle->destroy_addr = &destroy_owned<dataset_t>;
    handle->dtype        = DLDataType{kDLFloat, 32, 1};
    handle->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
    handle->layout       = CUVS_DATASET_LAYOUT_OSQ;
    handle->is_owning    = true;
    *osq_dataset         = handle.release();
  });
}

extern "C" cuvsError_t cuvsOsqQuantizerDestroy(cuvsOsqQuantizer_t quantizer)
{
  return cuvs::core::translate_exceptions([=] {
    if (quantizer == nullptr) { return; }
    if (quantizer->destroy_addr != nullptr && quantizer->addr != 0) {
      quantizer->destroy_addr(reinterpret_cast<void*>(quantizer->addr));
    }
    delete quantizer;
  });
}
