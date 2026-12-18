/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/detail/jit_lto/TileAlgorithmPlanner.hpp>
#include <cuvs/detail/jit_lto/cutile_arch_tags.hpp>
#include <cuvs/detail/jit_lto/pq_encode/pq_encode_fragments.hpp>

#include <cstdint>
#include <string>
#include <type_traits>

namespace cuvs::neighbors::detail {

/** Centers per MMA tile and subspaces per block of every exported encoder. */
inline constexpr int kPqEncodeTileN     = 128;
inline constexpr int kPqEncodeSubspaces = 16;

/** The 8-bit encoders run over a compile-time number of center tiles, the 16-bit ones do not. */
template <typename CodeT>
inline constexpr int kPqEncodeCenterTiles = std::is_same_v<CodeT, uint8_t> ? 2 : 0;

/**
 * Whether the encoder with this K tile needs 16-byte aligned rows of the subspaces, the VQ centers,
 * and the codebooks. Every encoder needs 16-byte aligned rows of codes and center norms.
 *
 * Must stay in sync with aligned_inputs() in pq_encode_kernel.py.
 */
constexpr bool pq_encode_aligned_inputs(int tile_k) { return tile_k >= 4; }

/** Must stay in sync with kernel_symbol() in pq_encode_kernel.py. */
template <typename PrecisionTag, typename CodeT, int TileK, bool KLoop>
std::string pq_encode_kernel_entrypoint()
{
  constexpr int center_tiles = kPqEncodeCenterTiles<CodeT>;
  std::string symbol         = "pq_encode_";
  symbol += std::is_same_v<PrecisionTag, pq_encode_3xtf32> ? "3xtf32" : "tf32";
  symbol += std::is_same_v<CodeT, uint8_t> ? "_uint8" : "_uint16";
  symbol += "_n" + std::to_string(kPqEncodeTileN);
  symbol += "_k" + std::to_string(TileK) + (KLoop ? "x" : "");
  symbol += "_s" + std::to_string(kPqEncodeSubspaces);
  symbol += center_tiles > 0 ? "_nt" + std::to_string(center_tiles) : std::string("_ntx");
  symbol += pq_encode_aligned_inputs(TileK) ? "_a16" : "_a4";
  return symbol;
}

template <typename PrecisionTag, typename CodeT, int TileK, bool KLoop>
struct PqEncodeTilePlanner : cuvs::detail::jit_lto::TileAlgorithmPlanner {
  inline static cuvs::detail::jit_lto::TileLauncherCache launcher_cache{};

  PqEncodeTilePlanner()
    : TileAlgorithmPlanner(pq_encode_kernel_entrypoint<PrecisionTag, CodeT, TileK, KLoop>(),
                           launcher_cache)
  {
  }

  void add_entrypoint()
  {
    namespace jit = cuvs::detail::jit_lto;
    add_fragment<jit::cutile_arch_8_0>();
    add_fragment<jit::cutile_arch_8_6>();
    add_fragment<jit::cutile_arch_9_0>();
    add_fragment<jit::cutile_arch_10_0>();
#if CUVS_CUTILE_SM103_ENABLED
    add_fragment<jit::cutile_arch_10_3>();
#endif
#if CUVS_CUTILE_SM107_ENABLED
    add_fragment<jit::cutile_arch_10_7>();
#endif
    add_fragment<jit::cutile_arch_12_0>();
  }

 private:
  template <typename ArchTag>
  void add_fragment()
  {
    this->add_static_fragment<
      fragment_tag_pq_encode_cubin<PrecisionTag, CodeT, TileK, KLoop, ArchTag>>();
  }
};

}  // namespace cuvs::neighbors::detail
