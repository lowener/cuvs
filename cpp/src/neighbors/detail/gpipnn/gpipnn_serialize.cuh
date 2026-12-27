/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../vamana/vamana_serialize.cuh"

#include <cuvs/neighbors/gpipnn.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/reduce.cuh>

#include <thrust/extrema.h>

#include <cstdint>
#include <string>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/** Widens an element to double, going through float so that half has one conversion to take. */
struct to_double_op {
  template <typename T>
  __device__ auto operator()(T x, int64_t) const -> double
  {
    return static_cast<double>(static_cast<float>(x));
  }
};

/** Squared difference between an element and the matching coordinate of the centroid. */
struct centroid_sq_diff_op {
  const double* centroid;

  template <typename T>
  __device__ auto operator()(T x, int64_t col) const -> float
  {
    const float d = static_cast<float>(x) - static_cast<float>(centroid[col]);
    return d * d;
  }
};

/**
 * Row nearest the dataset's centroid under L2, which is the entry point DiskANN picks for a graph
 * it did not build itself.
 *
 * The centroid is summed in double, since a float sum over many rows loses the low digits the
 * mean depends on. Equally near rows resolve to the lowest id.
 */
template <typename T>
auto nearest_to_centroid(raft::resources const& res,
                         raft::device_matrix_view<const T, int64_t, raft::row_major> dataset)
  -> uint32_t
{
  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);

  auto centroid = raft::make_device_vector<double, int64_t>(res, dim);
  raft::linalg::reduce<raft::Apply::ALONG_COLUMNS>(
    res,
    dataset,
    centroid.view(),
    0.0,
    false,
    to_double_op{},
    raft::add_op{},
    raft::div_const_op<double>{static_cast<double>(n_rows)});

  auto sq_dists = raft::make_device_vector<float, int64_t>(res, n_rows);
  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    res, dataset, sq_dists.view(), 0.0f, false, centroid_sq_diff_op{centroid.data_handle()});

  const float* first = sq_dists.data_handle();
  const float* nearest =
    thrust::min_element(raft::resource::get_thrust_policy(res), first, first + n_rows);
  return static_cast<uint32_t>(nearest - first);
}

/**
 * Saves a GPiPNN graph in the DiskANN format, through the writers `vamana::serialize` uses.
 *
 * See cuvs::neighbors::experimental::gpipnn::serialize.
 */
template <typename T>
void serialize(raft::resources const& res,
               const std::string& file_prefix,
               raft::device_matrix_view<const T, int64_t, raft::row_major> dataset,
               raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
               bool include_dataset,
               bool sector_aligned)
{
  namespace vamana_detail = cuvs::neighbors::vamana::detail;

  RAFT_EXPECTS(dataset.extent(0) > 0, "gpipnn: cannot serialize an empty dataset");
  RAFT_EXPECTS(graph.extent(0) == dataset.extent(0),
               "gpipnn: the graph has %ld rows but the dataset has %ld",
               static_cast<long>(graph.extent(0)),
               static_cast<long>(dataset.extent(0)));

  const uint32_t start = nearest_to_centroid(res, dataset);

  auto h_graph = raft::make_host_matrix<uint32_t, int64_t>(graph.extent(0), graph.extent(1));
  raft::copy(res, h_graph.view(), graph);
  raft::resource::sync_stream(res);

  if (sector_aligned) {
    // Suffix matches what DiskANN's build_disk_index writes.
    const std::string index_file_name = file_prefix + "_disk.index";
    cuvs::util::kvikio_ofstream index_of(index_file_name);
    vamana_detail::serialize_sector_aligned<T, uint32_t>(res, h_graph, dataset, start, index_of);
    index_of.close();
    RAFT_EXPECTS(index_of, "Error writing output %s", index_file_name.c_str());
  } else {
    vamana_detail::serialize_graph<uint32_t>(h_graph, start, file_prefix);
  }

  if (include_dataset) { vamana_detail::serialize_dataset<T>(res, dataset, file_prefix + ".data"); }
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
