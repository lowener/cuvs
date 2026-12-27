/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gpipnn.cuh"
#include <cuvs/neighbors/gpipnn.hpp>

#include <cstdint>
#include <string>

namespace cuvs::neighbors::experimental::gpipnn {

void serialize(raft::resources const& res,
               const std::string& file_prefix,
               raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
               raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
               bool include_dataset,
               bool sector_aligned)
{
  cuvs::neighbors::experimental::gpipnn::serialize<float>(
    res, file_prefix, dataset, graph, include_dataset, sector_aligned);
}

void serialize(raft::resources const& res,
               const std::string& file_prefix,
               raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
               raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
               bool include_dataset,
               bool sector_aligned)
{
  cuvs::neighbors::experimental::gpipnn::serialize<half>(
    res, file_prefix, dataset, graph, include_dataset, sector_aligned);
}

void serialize(raft::resources const& res,
               const std::string& file_prefix,
               raft::device_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
               raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
               bool include_dataset,
               bool sector_aligned)
{
  cuvs::neighbors::experimental::gpipnn::serialize<int8_t>(
    res, file_prefix, dataset, graph, include_dataset, sector_aligned);
}

void serialize(raft::resources const& res,
               const std::string& file_prefix,
               raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
               raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
               bool include_dataset,
               bool sector_aligned)
{
  cuvs::neighbors::experimental::gpipnn::serialize<uint8_t>(
    res, file_prefix, dataset, graph, include_dataset, sector_aligned);
}

}  // namespace cuvs::neighbors::experimental::gpipnn
