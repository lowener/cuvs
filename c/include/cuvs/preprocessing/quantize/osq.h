/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/c_api.h>
#include <cuvs/core/dataset.h>
#include <cuvs/distance/distance.h>

#include <dlpack/dlpack.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup preprocessing_c_osq C API for Optimized Scalar Quantizer datasets
 * @{
 */

/**
 * Storage layout of OSQ quantized component codes in each dataset row.
 * CUVS_OSQ_CODE_LAYOUT_PACKED_1B: Each dimension is quantized to a single bit and packed into bytes. Reflects
 * Lucene's OptimizedScalarQuantizer.packAsBinary.
 * CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_2B: Each dimension is quantized to 2 bits, stored as 2 bitplanes.
 * Reflects Lucene's OptimizedScalarQuantizer.transposeDibit. SIMT popc path only
 * (paired with a transposed_4b or packed_1b operand);
 * CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_4B: Each dimension is quantized to 4 bits, optimized for bitwise operations.
 * Reflects Lucene's OptimizedScalarQuantizer.transposeHalfByte. the first bit of
 * every dimension is in the first set dimensions bits, or (dimensions/8)
 * bytes. The second, third, and fourth bits are in the second, third, and
 * fourth set of dimensions bits, respectively. Format used for queries.
 * CUVS_OSQ_CODE_LAYOUT_PACKED_4B: Each dimension is quantized to 4 bits, two values are packed into each output
 * byte.
 * CUVS_OSQ_CODE_LAYOUT_PACKED_7B: Each dimension is quantized to 7 bits and treated as a signed value.
 * CUVS_OSQ_CODE_LAYOUT_PACKED_8B: Each dimension is quantized to 8 bits and treated as an unsigned value.
 */
typedef enum {
  CUVS_OSQ_CODE_LAYOUT_PACKED_1B = 0,
  CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_2B,
  CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_4B,
  CUVS_OSQ_CODE_LAYOUT_PACKED_4B,
  CUVS_OSQ_CODE_LAYOUT_PACKED_7B,
  CUVS_OSQ_CODE_LAYOUT_PACKED_8B
} cuvsOsqCodeLayout_t;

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
 */
typedef struct cuvsOsqQuantizer {
  uintptr_t addr;
  void (*destroy_addr)(void*);
  DLDataType dtype;
  bool is_owning;
} cuvsOsqQuantizer;
typedef cuvsOsqQuantizer* cuvsOsqQuantizer_t;

/**
 * @brief Create an OSQ quantizer view from caller-owned device tensors.
 *
 * Tensors are not copied and must remain valid while a derived dataset is in use.
 * `centroid_norm_sq` is copied to device memory owned by the quantizer handle, and datasets and
 * indexes derived from the handle refer to that copy. The handle must therefore not be destroyed
 * while any dataset or index derived from it is in use.
 *
 * @code{.c}
 * cuvsOsqQuantizer_t quantizer;
 * cuvsOsqQuantizerCreateView(&codes, &lower, &upper, &corrections, &sums, &centroid, &delta,
 *                            &sum_delta, &row_norm, CUVS_OSQ_CODE_LAYOUT_PACKED_1B, InnerProduct,
 *                            centroid_norm_sq, &quantizer);
 * cuvsDataset_t dataset;
 * cuvsDatasetMakeOsqView(res, &quantizer, 1, &dataset);
 * cuvsCagraIndex_t index;
 * cuvsCagraIndexCreate(&index);
 * cuvsCagraBuild(res, index_params, dataset, index);  // builds a graph-only index
 * // Attach a device padded or PQ dataset before searching.
 * cuvsCagraUpdateDataset(res, search_dataset, index);
 * cuvsCagraSearch(res, search_params, index, &queries, &neighbors, &distances, filter);
 * cuvsCagraIndexDestroy(index);
 * cuvsDatasetDestroy(dataset);         // destroy derived datasets and indexes first,
 * cuvsOsqQuantizerDestroy(quantizer);  // then the quantizer, then the tensors
 * @endcode
 *
 * @param[in] codes uint8 device matrix containing encoded rows
 * @param[in] lower_intervals float32 device vector with one lower interval per row
 * @param[in] upper_intervals float32 device vector with one upper interval per row
 * @param[in] additional_corrections float32 device vector with one correction per row
 * @param[in] quantized_component_sums int32 device vector with one component sum per row
 * @param[in] centroid device vector containing the dataset centroid
 * @param[in] dequant_delta float32 device vector with one dequantization delta per row
 * @param[in] dequant_sum_delta float32 device vector with one delta-times-sum value per row
 * @param[in] row_norm float32 device vector with one original-space squared norm per row
 * @param[in] layout encoded code layout
 * @param[in] metric distance metric associated with the encoded dataset
 * @param[in] centroid_norm_sq squared norm of the centroid
 * @param[out] quantizer newly allocated non-owning quantizer handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsOsqQuantizerCreateView(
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
  cuvsOsqQuantizer_t* quantizer);

/**
 * @brief Destroy an OSQ quantizer without destroying its caller-owned tensors.
 *
 * Frees the quantizer's device copy of `centroid_norm_sq`. Datasets and indexes derived from the
 * quantizer must be destroyed first.
 *
 * @param[in] quantizer quantizer handle to destroy
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsOsqQuantizerDestroy(cuvsOsqQuantizer_t quantizer);

/**
 * @brief Create a non-owning device OSQ dataset view.
 *
 * Accepts one symmetric quantizer or two compatible asymmetric quantizers. Both asymmetric
 * quantizers must encode the same rows, in the same order, against the same centroid. The dataset,
 * and any index built from it, refers to the quantizers' data, so the quantizer handles must
 * outlive them.
 *
 * @param[in] res cuVS resources
 * @param[in] quantizers array containing one or two OSQ quantizer handles
 * @param[in] num_quantizers number of elements in `quantizers`
 * @param[out] dataset newly allocated non-owning OSQ dataset handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsDatasetMakeOsqView(cuvsResources_t res,
                                               cuvsOsqQuantizer_t* quantizers,
                                               size_t num_quantizers,
                                               cuvsDataset_t* dataset);

/**
 * @brief Parameters for encoding a dataset with `cuvsOsqQuantizerTransform`.
 */
struct cuvsOsqQuantizerParams {
  /** Code layout of the encoded rows. */
  cuvsOsqCodeLayout_t layout;
  /** Selects the per-row additional correction: ||x - c||^2 for L2, x.c otherwise. */
  cuvsDistanceType metric;
  /**
   * Relative interval weight of the quantization error against the norm-preserving term of the
   * loss.
   */
  float lambda;
  /** Coordinate descent iterations per row. */
  int iters;
};

typedef struct cuvsOsqQuantizerParams* cuvsOsqQuantizerParams_t;

/**
 * @brief Allocate OSQ quantizer params, and populate with default values
 *
 * Defaults: `CUVS_OSQ_CODE_LAYOUT_PACKED_1B`, `L2Expanded`, `lambda` 0.1 and 5 `iters`.
 *
 * @param[out] params cuvsOsqQuantizerParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsOsqQuantizerParamsCreate(cuvsOsqQuantizerParams_t* params);

/**
 * @brief De-allocate OSQ quantizer params
 *
 * @param[in] params cuvsOsqQuantizerParams_t to de-allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsOsqQuantizerParamsDestroy(cuvsOsqQuantizerParams_t params);

/**
 * @brief Build an OSQ quantizer from a dataset: computes the centroid shared by every row.
 *
 * The returned handle owns the centroid and its squared norm, and only serves to encode datasets
 * with `cuvsOsqQuantizerTransform`: it holds no encoded rows, so `cuvsDatasetMakeOsqView` rejects
 * it. Destroy it with `cuvsOsqQuantizerDestroy`.
 *
 * @code{.c}
 * cuvsOsqQuantizerParams_t params;
 * cuvsOsqQuantizerParamsCreate(&params);
 * cuvsOsqQuantizer_t quantizer;
 * cuvsOsqQuantizerBuild(res, &dataset, &quantizer);
 * cuvsDataset_t osq_dataset;
 * cuvsOsqQuantizerTransform(res, params, quantizer, &dataset, &osq_dataset);
 * cuvsOsqQuantizerDestroy(quantizer);  // `osq_dataset` holds its own copy of the centroid
 * cuvsCagraBuild(res, index_params, osq_dataset, index);
 * @endcode
 *
 * @param[in] res cuVS resources
 * @param[in] dataset float32 row-major device matrix
 * @param[out] quantizer newly allocated owning quantizer handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsOsqQuantizerBuild(cuvsResources_t res,
                                              DLManagedTensor* dataset,
                                              cuvsOsqQuantizer_t* quantizer);

/**
 * @brief Encode a dataset against the centroid of an OSQ quantizer into an owning OSQ dataset.
 *
 * The dataset holds the rows encoded in `params->layout` and its own copy of the centroid, so it
 * does not depend on `quantizer` or `dataset` once returned. `quantizer` is either built by
 * `cuvsOsqQuantizerBuild`, or a float32 view from `cuvsOsqQuantizerCreateView`, whose centroid is
 * then reused. Destroy the result with `cuvsDatasetDestroy`.
 *
 * @param[in] res cuVS resources
 * @param[in] params encoding parameters
 * @param[in] quantizer OSQ quantizer whose centroid the rows are encoded against
 * @param[in] in_dataset float32 row-major device matrix with the quantizer's dimension
 * @param[out] osq_dataset newly allocated owning `CUVS_DATASET_LAYOUT_OSQ` device dataset handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsOsqQuantizerTransform(cuvsResources_t res,
                                                  cuvsOsqQuantizerParams_t params,
                                                  cuvsOsqQuantizer_t quantizer,
                                                  DLManagedTensor* in_dataset,
                                                  cuvsDataset_t* osq_dataset);

/** @} */

#ifdef __cplusplus
}
#endif
