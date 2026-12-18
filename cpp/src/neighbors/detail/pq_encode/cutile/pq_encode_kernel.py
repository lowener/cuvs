# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuTile PQ encoder: the nearest center of every subspace of every row, in one launch.

Block (i, j) encodes rows [i * tile_m, (i + 1) * tile_m) on subspaces
[j * subspaces, (j + 1) * subspaces). Each subspace is matched against its codebook with tensor-core
MMA, maximizing x.c - |c|^2 / 2 over the centers c, and the codes of the block are stored as one
[tile_m, subspaces] tile.
"""

from __future__ import annotations

import inspect

import cuda.tile as ct

PRECISIONS = ("tf32", "3xtf32")
CODE_TYPES = ("uint8", "uint16")

ZERO = ct.PaddingMode.ZERO
LOWEST = -3.4e38


def _supports_rounding_mode() -> bool:
    """cuda-tile >= 1.6 has RoundingMode.RA and astype(..., rounding_mode=...)."""
    return hasattr(getattr(ct, "RoundingMode", None), "RA") and (
        "rounding_mode" in inspect.signature(ct.astype).parameters
    )


def _tf32_rounding_mode(gpu_code: str):
    """sm_8x has no hardware round-to-nearest-even conversion to TF32, see fused_1nn_kernel.py."""
    if gpu_code.startswith("sm_8") and _supports_rounding_mode():
        return ct.RoundingMode.RA
    return None


def make_kernel(
    precision: str,
    code_type: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    subspaces: int,
    center_tiles: int,
    *,
    k_loop: bool = False,
    gpu_code: str = "sm_80",
    occupancy: int | None = None,
    tf32_rounding: bool = True,
):
    """Builds the encoder.

    Parameters
    ----------
    precision
        "tf32" multiplies TF32-rounded operands. "3xtf32" splits both operands into high and low
        TF32 parts, and adds hi*hi + hi*lo + lo*hi in a single MMA over the concatenation
        [x_hi, x_hi, x_lo, 1] . [c_hi; c_lo; c_hi; -|c|^2 / 2], which is about as accurate as FP32
        and also folds the center norms into the MMA.
    code_type
        dtype of the codes.
    tile_m
        Rows per block.
    tile_n
        Centers per tile; the codebook size must be a multiple of it.
    tile_k
        Padded subspace length. Without k_loop pq_len must not exceed it.
    subspaces
        Subspaces per block.
    center_tiles
        Number of center tiles if known at compile time, 0 otherwise. A loop with a runtime trip
        count over few center tiles is several times slower.
    k_loop
        Loop over the subspace in tile_k steps, for pq_len > tile_k ("tf32" only).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}")
    if code_type not in CODE_TYPES:
        raise ValueError(f"Unsupported code type {code_type!r}")
    if precision == "3xtf32" and (tile_k < 2 or k_loop):
        raise ValueError(
            "3xtf32 needs a single K tile with two columns for the center norms"
        )

    three_pass = precision == "3xtf32"
    code_dtype = ct.uint8 if code_type == "uint8" else ct.uint16
    rmode = _tf32_rounding_mode(gpu_code) if tf32_rounding else None
    tm, tn, tk, S, NT = tile_m, tile_n, tile_k, subspaces, center_tiles

    if rmode is None:

        def to_tf32(tile):
            return ct.astype(tile, ct.tfloat32)

    else:

        def to_tf32(tile):
            return ct.astype(tile, ct.tfloat32, rounding_mode=rmode)

    def split(tile):
        hi = to_tf32(tile)
        return hi, to_tf32(tile - ct.astype(hi, ct.float32))

    def max_op(a_score, a_idx, b_score, b_idx):
        cond = (a_score > b_score) | ((a_score == b_score) & (a_idx < b_idx))
        return ct.where(cond, a_score, b_score), ct.where(cond, a_idx, b_idx)

    kernel_options = {}
    if occupancy is not None:
        kernel_options["occupancy"] = ct.ByTarget(**{gpu_code: occupancy})

    @ct.kernel(**kernel_options)
    def pq_encode_kernel(X, VQ, Labels, Centers, CenterNorms, Codes, use_vq):
        """
        X: [n_rows, pq_dim, pq_len] view of the dataset.
        VQ: [n_vq_centers, dim] VQ centers, subtracted from the rows when use_vq != 0.
        Labels: [n_rows] VQ labels of the rows.
        Centers: [pq_dim, n_centers, pq_len] codebooks.
        CenterNorms: [pq_dim, n_centers] squared norms of the centers, of the TF32-rounded centers
            for "tf32".
        Codes: [n_rows, pq_dim] output.
        """
        bm = ct.bid(0)
        bs = ct.bid(1)
        pq_dim = X.shape[1]
        pq_len = X.shape[2]
        k_idx = ct.arange(tk, dtype=ct.int32)[None, :]
        local_idx = ct.arange(tn, dtype=ct.int32)[None, :]
        code_col = ct.arange(S, dtype=ct.int32)[None, :]
        if use_vq != 0:
            labels = ct.load(
                Labels, index=(bm,), shape=(tm,), padding_mode=ZERO
            )[:, None]
        else:
            labels = ct.zeros((tm, 1), ct.uint32)
        if three_pass:
            ones = to_tf32(
                ct.where(
                    k_idx < 2,
                    ct.full((tm, tk), 1.0, ct.float32),
                    ct.full((tm, tk), 0.0, ct.float32),
                )
            )
            norm_row = ct.arange(tk, dtype=ct.int32)[:, None]
            zeros_b = to_tf32(ct.full((tk, tn), 0.0, ct.float32))
        codes = ct.zeros((tm, S), ct.int32)

        def load_x(s, kk):
            x = ct.reshape(
                ct.load(
                    X, index=(bm, s, kk), shape=(tm, 1, tk), padding_mode=ZERO
                ),
                (tm, tk),
            )
            if use_vq != 0:
                k = kk * tk + k_idx
                x = x - ct.gather(
                    VQ, (labels, s * pq_len + k), mask=k < pq_len
                )
            return x

        def load_centers(s, kk, n):
            return ct.reshape(
                ct.load(
                    Centers,
                    index=(s, kk, n),
                    shape=(1, tk, tn),
                    order=(0, 2, 1),
                    padding_mode=ZERO,
                ),
                (tk, tn),
            )

        # A runtime trip count keeps the compiler from unrolling this loop, which would multiply
        # the code size without making the kernel faster.
        for t in range(ct.minimum(S, pq_dim - bs * S)):
            s = bs * S + t
            if not k_loop:
                if three_pass:
                    x_hi, x_lo = split(load_x(s, 0))
                    a = ct.cat(
                        (ct.cat((x_hi, x_hi), 1), ct.cat((x_lo, ones), 1)), 1
                    )
                else:
                    a = to_tf32(load_x(s, 0))

            if NT > 0:
                n_tiles = NT
            else:
                n_tiles = ct.num_tiles(Centers, axis=1, shape=(1, tn, tk))
            best_score = ct.full((tm, 1), LOWEST, ct.float32)
            best_idx = ct.zeros((tm, 1), ct.int32)
            for n in range(n_tiles):
                half_norm = -0.5 * ct.load(
                    CenterNorms, index=(s, n), shape=(1, tn), padding_mode=ZERO
                )
                acc = ct.full((tm, tn), 0.0, ct.float32)
                if k_loop:
                    for kk in range(ct.num_tiles(X, axis=2, shape=(1, 1, tk))):
                        acc = ct.mma(
                            to_tf32(load_x(s, kk)),
                            to_tf32(load_centers(s, kk, n)),
                            acc,
                        )
                    score = acc + half_norm
                elif three_pass:
                    c_hi, c_lo = split(load_centers(s, 0, n))
                    n_hi, n_lo = split(half_norm)
                    norms = ct.where(
                        norm_row == 0,
                        n_hi,
                        ct.where(norm_row == 1, n_lo, zeros_b),
                    )
                    b = ct.cat(
                        (ct.cat((c_hi, c_lo), 0), ct.cat((c_hi, norms), 0)), 0
                    )
                    score = ct.mma(a, b, acc)
                else:
                    score = (
                        ct.mma(a, to_tf32(load_centers(s, 0, n)), acc)
                        + half_norm
                    )
                tile_best, tile_idx = ct.reduce(
                    (score, local_idx), 1, max_op, (LOWEST, -1), keepdims=True
                )
                better = tile_best > best_score
                best_score = ct.where(better, tile_best, best_score)
                best_idx = ct.where(better, n * tn + tile_idx, best_idx)
            codes = ct.where(code_col == t, best_idx, codes)
        ct.store(Codes, index=(bm, bs), tile=ct.astype(codes, code_dtype))

    return pq_encode_kernel


def aligned_inputs(tile_k: int) -> bool:
    """Whether the encoder with this K tile requires the rows of the subspaces, the VQ centers, and
    the codebooks to be 16-byte aligned. That is several times faster, but cannot help rows of
    one or two elements.

    Must stay in sync with pq_encode_aligned_inputs() in pq_encode_planner.hpp.
    """
    return tile_k >= 4


def kernel_symbol(
    precision: str,
    code_type: str,
    tile_n: int,
    tile_k: int,
    subspaces: int,
    center_tiles: int,
    k_loop: bool,
) -> str:
    """Must stay in sync with pq_encode_kernel_entrypoint() in pq_encode_planner.hpp."""
    k = f"k{tile_k}x" if k_loop else f"k{tile_k}"
    nt = f"nt{center_tiles}" if center_tiles > 0 else "ntx"
    abi = "a16" if aligned_inputs(tile_k) else "a4"
    return f"pq_encode_{precision}_{code_type}_n{tile_n}_{k}_s{subspaces}_{nt}_{abi}"
