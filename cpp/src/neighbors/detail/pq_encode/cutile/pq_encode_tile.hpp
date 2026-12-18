/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <optional>

namespace cuvs::neighbors::detail {

/**
 * A cuTile PQ encoder, which finds the nearest center of every subspace of every row in one launch.
 */
struct pq_encode_tile_plan {
  uint32_t pq_dim;
  uint32_t pq_len;
  uint32_t pq_bits;
  /** 3xTF32 rather than TF32 MMA, which is about as accurate as FP32. */
  bool three_pass;
  /** uint16_t rather than uint8_t codes. */
  bool wide_codes;
  int tile_k;
  /** Whether the subspaces are longer than tile_k. */
  bool k_loop;
  /**
   * Whether the encoder needs 16-byte aligned subspaces, VQ centers, and codebook centers. Rows
   * that are not are staged through a padded buffer.
   */
  bool aligned_inputs;
  /** Number of centers per codebook that the encoder reads: 2^pq_bits, padded to at least 256. */
  uint32_t n_centers;
};

/** The codebooks laid out for an encoder. */
struct pq_encode_tile_codebooks {
  pq_encode_tile_plan plan;
  /** The center norms, then a copy of the codebooks unless the encoder reads the originals. */
  rmm::device_uvector<float> buffer;
  /** [pq_dim, plan.n_centers, pq_len] codebooks, with center_stride elements between centers. */
  const float* centers;
  uint32_t center_stride;
  /** [pq_dim, plan.n_centers] squared norms of the centers. */
  const float* center_norms;
};

/** The cuTile encoder of rows of pq_dim * pq_len floats into pq_bits codes, if the current device
 * has one. */
CUVS_EXPORT std::optional<pq_encode_tile_plan> plan_pq_encode_tile(uint32_t pq_dim,
                                                                   uint32_t pq_len,
                                                                   uint32_t pq_bits);

/**
 * Lays out the codebooks for the encoder.
 *
 * @param pq_centers [pq_dim * 2^pq_bits, pq_len] codebooks, which must outlive the result
 */
CUVS_EXPORT pq_encode_tile_codebooks make_pq_encode_tile_codebooks(raft::resources const& res,
                                                                   const pq_encode_tile_plan& plan,
                                                                   const float* pq_centers);

/**
 * Encodes n_rows rows of the dataset.
 *
 * @param dataset [n_rows, pq_dim * pq_len]
 * @param vq_centers [n_vq_centers, pq_dim * pq_len] centers subtracted from the rows, if
 *   n_vq_centers > 0
 * @param vq_labels [n_rows] the VQ center of every row, or null for center 0
 * @param codes [n_rows, ceil(pq_dim * pq_bits / 8)] codes, packed as by bitfield_view_t
 */
CUVS_EXPORT void pq_encode_tile(raft::resources const& res,
                                const pq_encode_tile_codebooks& books,
                                const float* dataset,
                                int64_t n_rows,
                                const float* vq_centers,
                                uint32_t n_vq_centers,
                                const uint32_t* vq_labels,
                                uint8_t* codes);

}  // namespace cuvs::neighbors::detail
