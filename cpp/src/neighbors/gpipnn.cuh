/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/gpipnn/gpipnn_build.cuh"
#include "detail/gpipnn/gpipnn_serialize.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <string>

namespace cuvs::neighbors::experimental::gpipnn {

template <typename DataT>
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph)
{
  detail::build_graph<DataT>(res, params, dataset, graph);
}

template <typename DataT>
void serialize(raft::resources const& res,
               const std::string& file_prefix,
               raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
               raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
               bool include_dataset,
               bool sector_aligned)
{
  detail::serialize<DataT>(res, file_prefix, dataset, graph, include_dataset, sector_aligned);
}

}  // namespace cuvs::neighbors::experimental::gpipnn
