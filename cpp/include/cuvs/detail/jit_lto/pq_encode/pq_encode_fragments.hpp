/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

namespace cuvs::neighbors::detail {

struct pq_encode_tf32 {};
struct pq_encode_3xtf32 {};

template <typename PrecisionTag, typename CodeT, int TileK, bool KLoop, typename ArchTag>
struct fragment_tag_pq_encode_cubin {
  static constexpr int cc_major = ArchTag::cc_major;
  static constexpr int cc_minor = ArchTag::cc_minor;
};

}  // namespace cuvs::neighbors::detail
