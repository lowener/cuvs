# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the cuTile PQ encoder to cubin."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cuda.tile as ct
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    KernelSignature,
    ScalarConstraint,
    export_kernel,
)

# CI enables Python safe-path mode, so the script directory is not guaranteed
# to be importable even when this file is executed directly.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pq_encode_kernel import (  # noqa: E402
    CODE_TYPES,
    PRECISIONS,
    aligned_inputs,
    kernel_symbol,
    make_kernel,
)


def _array(dtype, ndim, *, row_alignment=0, alias_groups=()):
    """Row-major array with a contiguous last dimension. With a row_alignment, the base address is
    16-byte aligned and the other strides are multiples of row_alignment elements.
    """
    aligned = row_alignment > 0
    strides = (row_alignment,) * (ndim - 1) + (1,) if aligned else 1
    return ArrayConstraint(
        dtype,
        ndim=ndim,
        index_dtype=ct.int32,
        stride_lower_bound_incl=0,
        alias_groups=alias_groups,
        may_alias_internally=False,
        stride_constant=(None,) * (ndim - 1) + (1,),
        stride_divisible_by=strides,
        shape_divisible_by=1,
        base_addr_divisible_by=16 if aligned else dtype.bitwidth // 8,
    )


def _kernel_signature(args) -> KernelSignature:
    inputs = ("read_only_inputs",)
    code_dtype = ct.uint8 if args.code_type == "uint8" else ct.uint16
    # Must stay in sync with the layouts that pq_encode_tile.cu guarantees.
    rows = 4 if aligned_inputs(args.tile_k) else 0

    def operand(dtype, ndim, rows=0):
        return _array(dtype, ndim, row_alignment=rows, alias_groups=inputs)

    return KernelSignature(
        parameters=[
            operand(ct.float32, 3, rows),  # dataset
            operand(ct.float32, 2, rows),  # VQ centers
            operand(ct.uint32, 1),  # VQ labels
            operand(ct.float32, 3, rows),  # PQ codebooks
            operand(ct.float32, 2, 4),  # center norms
            _array(code_dtype, 2, row_alignment=16),  # codes
            ScalarConstraint(ct.int32),  # use_vq
        ],
        calling_convention=CallingConvention.cutile_python_v1(),
    ).with_symbol(
        kernel_symbol(
            args.precision,
            args.code_type,
            args.tile_n,
            args.tile_k,
            args.subspaces,
            args.center_tiles,
            args.k_loop,
        )
    )


def _tile_compiler():
    try:
        from cuda.tile._compile import _find_compiler_bin

        return _find_compiler_bin()
    except (ImportError, FileNotFoundError):
        return None


def _export_cubin(
    kernel, signature: KernelSignature, output_file: Path, gpu_code: str
):
    """export_kernel() always compiles with line information, which embeds the PTX of the kernel
    and makes the cubin about 3.5x larger. Compile the Tile IR without it when possible.
    """
    compiler = _tile_compiler()
    if compiler is None:
        export_kernel(
            kernel=kernel,
            signatures=[signature],
            output_file=str(output_file),
            gpu_code=gpu_code,
            output_format="cubin",
        )
        return
    with tempfile.TemporaryDirectory() as tmp:
        bytecode = Path(tmp) / "kernel.tileirbc"
        export_kernel(
            kernel=kernel,
            signatures=[signature],
            output_file=str(bytecode),
            gpu_code=gpu_code,
            output_format="tileir_bytecode",
        )
        compiler.run(
            [str(bytecode), "-o", str(output_file)], ["--gpu-name", gpu_code]
        )


def export_binary(output_file: Path, args) -> str:
    signature = _kernel_signature(args)

    def export(tf32_rounding: bool):
        kernel = make_kernel(
            args.precision,
            args.code_type,
            args.tile_m,
            args.tile_n,
            args.tile_k,
            args.subspaces,
            args.center_tiles,
            k_loop=args.k_loop,
            gpu_code=args.gpu_code,
            occupancy=args.occupancy,
            tf32_rounding=tf32_rounding,
        )
        _export_cubin(kernel, signature, output_file, args.gpu_code)

    try:
        export(tf32_rounding=True)
    except ct.TileUnsupportedFeatureError:
        print(
            f"{signature.symbol} ({args.gpu_code}): tileiras < 13.4, "
            "using the default TF32 rounding",
            file=sys.stderr,
        )
        export(tf32_rounding=False)
    return signature.symbol


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--format", choices=("cubin",), default="cubin")
    parser.add_argument("--data-type", choices=("float",), required=True)
    parser.add_argument("--metric", choices=("l2",), required=True)
    parser.add_argument("--index-type", choices=("int32",), required=True)
    parser.add_argument("--tile-m", type=int, required=True)
    parser.add_argument("--tile-n", type=int, required=True)
    parser.add_argument("--tile-k", type=int, required=True)
    parser.add_argument(
        "--gpu-code", required=True, help="Target SM for cubin export"
    )
    parser.add_argument("--occupancy", type=int)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--code-type", choices=CODE_TYPES, required=True)
    parser.add_argument("--subspaces", type=int, required=True)
    parser.add_argument("--center-tiles", type=int, required=True)
    parser.add_argument("--k-loop", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    args.k_loop = bool(args.k_loop)
    export_binary(args.output_file, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
