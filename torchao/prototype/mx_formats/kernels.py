# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import importlib
import logging
import os
from typing import Optional, Tuple

import numpy as np
import torch
from torch.distributed.tensor import Partial, Replicate, Shard
from torch.distributed.tensor.experimental import register_sharding
from torch.utils._triton import has_triton

from torchao.prototype.custom_fp_utils import (
    _f32_to_floatx_unpacked,
    _floatx_unpacked_to_f32,
)
from torchao.prototype.mx_formats.config import (
    MXFP8_AUTO_CAST_KERNEL_CHOICES,
    MXFP8Dim0CastKernelChoice,
    MXFP8Dim1CastKernelChoice,
    ScaleCalculationMode,
)
from torchao.utils import (
    is_cuda_version_at_least,
    is_MI350,
    is_mslk_version_at_least,
    is_ROCM,
    is_sm_at_least_100,
    is_trn3,
)

logger = logging.getLogger(__name__)


def get_bits(x: torch.Tensor) -> str:
    bits_per_byte = 8
    # Numpy has a nice function to get the string representation of binary.
    # Since we are using ints as views of floats, need to specify the width
    # to avoid numpy from using two's complement for negative numbers.
    return np.binary_repr(x.cpu().numpy(), width=x.element_size() * bits_per_byte)  # noqa: E501


EBITS_F32, MBITS_F32 = 8, 23
EBITS_F4_E2M1, MBITS_F4_E2M1 = 2, 1
EBITS_F6_E2M3, MBITS_F6_E2M3 = 2, 3
EBITS_F6_E3M2, MBITS_F6_E3M2 = 3, 2

SIGN_MASK_F4 = 0x8  # 1000
MANTISSA_MASK_F4 = 0x1  # 0001

SIGN_MASK_F6_E2M3 = 0x20  # 100000
MANTISSA_MASK_F6_E2M3 = 0x7  # 000111

SIGN_MASK_F6_E3M2 = 0x20  # 100000
MANTISSA_MASK_F6_E3M2 = 0x3  # 000011

ZERO_BITS_F32 = 0x0
ZERO_POINT_FIVE_BITS_F32 = 0x3F000000


def f32_to_f4_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-3 empty and
      bits 4-7 in fp4_e2m1
    """
    return _f32_to_floatx_unpacked(x, EBITS_F4_E2M1, MBITS_F4_E2M1)


def f32_to_f6_e2m3_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-1 empty and
      bits 2-7 in fp6_e2m3
    """
    return _f32_to_floatx_unpacked(x, EBITS_F6_E2M3, MBITS_F6_E2M3)


def f32_to_f6_e3m2_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-1 empty and
      bits 2-7 in fp6_e3m2
    """
    return _f32_to_floatx_unpacked(x, EBITS_F6_E3M2, MBITS_F6_E3M2)


def f4_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-3 empty and bits 4-7
      containing an fp4_e2m1 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F4_E2M1, MBITS_F4_E2M1)


def f6_e2m3_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-1 empty and bits 2-7
      containing an fp6_e3m2 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F6_E2M3, MBITS_F6_E2M3)


def f6_e3m2_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-1 empty and bits 2-7
      containing an fp6_e3m2 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F6_E3M2, MBITS_F6_E3M2)


# pack/unpack code copy-pasted from
# https://github.com/pytorch-labs/ao/blob/main/torchao/dtypes/uint4.py


def down_size(size):
    assert size[-1] % 2 == 0, f"{size} last dim not divisible by two"
    return (*size[:-1], size[-1] // 2)


def up_size(size):
    return (*size[:-1], size[-1] * 2)


def unpack_uint4(uint8_data) -> torch.Tensor:
    """Get the original weight from the normalized float weight format"""
    assert uint8_data.is_contiguous()

    shape = uint8_data.shape

    # since we are using uint8 we will decode 2 entries per byte
    # Shift elements down 4 and select out the bottom 4 bits
    #
    # Note: known slow with triton
    # * currently generates two kernels with a cat in between
    # * after https://github.com/pytorch/pytorch/pull/123278 lands I
    #   verified that we get a single triton kernel, but that is even slower
    #   than the two kernels before this PR
    # * TODO add a microbenchmark of just the cast and profile this
    first_elements = (uint8_data & 0b1111).to(torch.uint8)
    second_elements = (uint8_data >> 4).to(torch.uint8)
    unpacked = torch.stack([first_elements, second_elements], dim=-1).view(
        up_size(shape)
    )

    # trying Bert Maher's suggestion
    # 2024-04-04: this works in unit tests but is broken on LLaMa 7B FFN with
    #   ptxas /tmp/tmp84wp7lea.ptx, line 227; error   : Unexpected instruction types specified for 'sub'  # noqa: E501
    # which seems to be the same issue as https://github.com/pytorch/pytorch/issues/118589  # noqa: E501
    # TODO(later): try removing subtractions from our cast to see if we can work around  # noqa: E501
    # shift_tensor = torch.tensor([4, 0], dtype=torch.uint8, device=uint8_data.device)  # noqa: E501
    # unpacked = (uint8_data.reshape(-1)[::, None] >> shift_tensor) & 0b1111
    # unpacked = unpacked.view(up_size(shape))

    return unpacked


def pack_uint4(uint8_data: torch.Tensor) -> torch.Tensor:
    # converting to uint8 for operations
    shape = uint8_data.shape
    assert shape[-1] % 2 == 0
    uint8_data = uint8_data.contiguous().view(-1)
    return (uint8_data[::2] | uint8_data[1::2] << 4).view(down_size(shape))


if has_triton():
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    def triton_to_mxfp8_dim1_reference(
        x_hp: torch.Tensor,
        block_size: int = 32,
        scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        A reference version of `to_mxfp8_dim1`.
        """
        from torchao.prototype.mx_formats.mx_tensor import to_mx

        # cast across dim1
        x_hp_d1 = x_hp.t().contiguous()
        scale_e8m0_dim1, x_hp_d1_normalized = to_mx(
            x_hp_d1,
            torch.float8_e4m3fn,
            block_size,
            scaling_mode=scaling_mode,
        )
        scale_e8m0_dim1 = scale_e8m0_dim1.view(torch.float8_e8m0fnu)
        return (
            x_hp_d1_normalized.t(),
            scale_e8m0_dim1,
        )

    @triton_op("torchao::triton_mxfp8_dequant_dim0", mutates_args={})
    def triton_mxfp8_dequant_dim0(
        e4m3_data: torch.Tensor,
        e8m0_scales: torch.Tensor,
        out_dtype: torch.dtype,
        scale_block_size: int = 32,
    ) -> torch.Tensor:
        assert scale_block_size == 32, "scale_block_size must be 32 for now"
        assert out_dtype in (
            torch.bfloat16,
            torch.float32,
        ), "out_dtype must be bf16 or fp32"

        # Input shape must be 2D.
        orig_shape = e4m3_data.shape
        e4m3_data = e4m3_data.reshape(-1, orig_shape[-1])
        out_buffer = torch.empty_like(e4m3_data, dtype=out_dtype)
        out_dtype_tl = tl.bfloat16 if out_dtype == torch.bfloat16 else tl.float32

        grid = lambda META: (
            triton.cdiv(e4m3_data.shape[0], META["ROW_TILE_SIZE"]),
            triton.cdiv(e4m3_data.shape[1], META["COL_TILE_SIZE"]),
        )
        wrap_triton(_dequant_mxfp8_kernel)[grid](
            e4m3_data,
            e8m0_scales.to(torch.uint8),
            out_buffer,
            e4m3_data.size(0),
            e4m3_data.size(1),
            e8m0_scales.size(0),
            e8m0_scales.size(1),
            out_dtype=out_dtype_tl,
            SCALE_BLOCK_SIZE=scale_block_size,
        )
        return out_buffer.reshape(orig_shape)

    def _get_mxfp8_quant_autotune_configs():
        # Values to sweep over here were determined by a manual
        # sweep over a small set of shapes, it's likely that this
        # can be improved in the future.
        results = []
        for ROW_TILE_SIZE in (128, 256, 512):
            # TODO: we can't use 512 for COL_TILE_SIZE.
            # This is likely a triton bug, tracked in
            # https://github.com/pytorch/ao/issues/3362
            for COL_TILE_SIZE in (128, 256):
                for num_warps in (4, 8):
                    for num_stages in (2, 3):
                        config = triton.Config(
                            {
                                "ROW_TILE_SIZE": ROW_TILE_SIZE,
                                "COL_TILE_SIZE": COL_TILE_SIZE,
                            },
                            num_warps=num_warps,
                            num_stages=num_stages,
                        )
                        results.append(config)
        return results

    @triton.autotune(
        configs=_get_mxfp8_quant_autotune_configs(),
        key=["input_num_cols", "SCALE_BLOCK_SIZE"],
    )
    @triton.jit
    def _dequant_mxfp8_kernel(
        e4m3_data,
        e8m0_scales,
        out_buffer,
        input_num_rows,
        input_num_cols,
        scale_num_rows,
        scale_num_cols,
        out_dtype: tl.constexpr,
        SCALE_BLOCK_SIZE: tl.constexpr,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        SCALE_BLOCKS_PER_COL_TILE: tl.constexpr = COL_TILE_SIZE // SCALE_BLOCK_SIZE

        # Load block of e4m3 data
        row_offs = pid_row * ROW_TILE_SIZE + tl.arange(0, ROW_TILE_SIZE)
        col_offs = pid_col * COL_TILE_SIZE + tl.arange(0, COL_TILE_SIZE)
        block_offs = row_offs[:, None] * input_num_cols + col_offs[None, :]
        mask = (row_offs[:, None] < input_num_rows) & (
            col_offs[None, :] < input_num_cols
        )
        e4m3_data_block = tl.load(e4m3_data + block_offs, mask=mask)

        # Load block of e8m0 scales
        scale_col_offs = pid_col * SCALE_BLOCKS_PER_COL_TILE + tl.arange(
            0, SCALE_BLOCKS_PER_COL_TILE
        )
        scale_block_offs = row_offs[:, None] * scale_num_cols + scale_col_offs[None, :]
        scale_mask = (row_offs[:, None] < scale_num_rows) & (
            scale_col_offs[None, :] < scale_num_cols
        )
        e8m0_scale_block = tl.load(e8m0_scales + scale_block_offs, mask=scale_mask)

        # Dequantize and return output
        e4m3_data_block_r = e4m3_data_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE
        )
        e8m0_scale_block_r = e8m0_scale_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, 1
        )
        fp32_scale = _e8m0_to_fp32(e8m0_scale_block_r)
        data_hp = e4m3_data_block_r.to(tl.float32) * fp32_scale

        # Write to output buffer
        out_buffer_block = data_hp.to(out_dtype)
        out_buffer_block = out_buffer_block.reshape(ROW_TILE_SIZE, COL_TILE_SIZE)
        tl.store(out_buffer + block_offs, out_buffer_block, mask=mask)

    @triton.jit
    def _e8m0_to_fp32(scale_e8m0):
        e8m0_nan_val = 255
        e8m0_exponent_bias = 127
        s_offset = scale_e8m0.to(tl.int16) - e8m0_exponent_bias
        s_fp = tl.exp2(s_offset.to(tl.float32))
        s_fp = tl.where(scale_e8m0 != e8m0_nan_val, s_fp, float("nan"))
        return s_fp.to(tl.float32)

    @triton.jit
    def triton_scale_swizzle(
        scale_ptr,
        scale_rows,
        scale_cols,
        output_ptr,
        input_row_stride,
        input_col_stride,
        output_block_stride,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)

        rows = tl.arange(0, BLOCK_ROWS)[:, None]
        cols = tl.arange(0, BLOCK_COLS)[None, :]

        # Calculate starting row and column for this tile
        start_row = pid_row * BLOCK_ROWS
        start_col = pid_col * BLOCK_COLS
        global_rows = start_row + rows
        global_cols = start_col + cols

        mask = (global_rows < scale_rows) & (global_cols < scale_cols)

        input_scales = tl.load(
            scale_ptr + global_rows * input_row_stride + global_cols * input_col_stride,
            mask=mask,
            other=0.0,
        )

        r_div_32 = rows // 32
        r_mod_32 = rows % 32

        # 2) Rearrange to (32, 4, 4) then to final (32, 16) coordinates
        dest_indices = r_mod_32 * 16 + r_div_32 * 4 + cols

        # Flatten
        dest_indices_flat = tl.reshape(dest_indices, (BLOCK_ROWS * BLOCK_COLS))
        scales_flat = tl.reshape(input_scales, (BLOCK_ROWS * BLOCK_COLS))

        # Calculate block offset using provided output block stride
        LOCAL_NUMEL = BLOCK_ROWS * BLOCK_COLS
        block_offset = pid_col * LOCAL_NUMEL + (pid_row * output_block_stride)

        tl.store(
            output_ptr + block_offset + dest_indices_flat,
            scales_flat,
        )

    @torch.library.custom_op("torchao::triton_mx_block_rearrange", mutates_args=())
    def triton_mx_block_rearrange(scale_tensor: torch.Tensor) -> torch.Tensor:
        """
        Rearranges an E8M0 tensor scale to block-scaled swizzle format.

        This format is suitable for Tmem as described in NVIDIA documentation:
        https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout

        Args:
            scale_tensor: Input tensor in row-major format with 8-bit elements

        Returns:
            Rearranged tensor in block-scaled swizzle format
        """
        assert scale_tensor.element_size() == 1, (
            "Expected element size to be 1 byte (8 bits)"
        )

        rows, cols = scale_tensor.shape

        # Calculate blocks needed
        n_row_blocks = triton.cdiv(rows, 128)
        n_col_blocks = triton.cdiv(cols, 4)
        padded_rows = n_row_blocks * 128
        padded_cols = n_col_blocks * 4

        out = scale_tensor.new_empty((padded_rows, padded_cols))

        # Input stride (for row-major format)
        input_row_stride = scale_tensor.stride()[0]
        input_col_stride = scale_tensor.stride()[1]

        # We probably want handle multiple blocks per tile but for now keep it simple
        BLOCK_ROWS, BLOCK_COLS = 128, 4

        # Output block stride for the rearranged format
        output_block_stride = BLOCK_ROWS * BLOCK_COLS * (padded_cols // BLOCK_COLS)

        grid = lambda META: (
            triton.cdiv(padded_rows, BLOCK_ROWS),
            triton.cdiv(padded_cols, BLOCK_COLS),
        )

        wrap_triton(triton_scale_swizzle)[grid](
            scale_tensor.view(torch.uint8),
            rows,
            cols,
            out.view(torch.uint8),
            input_row_stride,
            input_col_stride,
            output_block_stride,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLS=BLOCK_COLS,
        )

        return out

    @triton_mx_block_rearrange.register_fake
    def _(scale_tensor):
        rows, cols = scale_tensor.shape
        n_row_blocks = triton.cdiv(rows, 128)
        n_col_blocks = triton.cdiv(cols, 4)
        padded_rows = n_row_blocks * 128
        padded_cols = n_col_blocks * 4

        return scale_tensor.new_empty((padded_rows, padded_cols))

else:

    def triton_to_mxfp8_dim1_reference(
        x_hp: torch.Tensor,
        block_size,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")

    def triton_mx_block_rearrange(scale_tensor: torch.Tensor) -> torch.Tensor:
        raise AssertionError("needs triton")

    def triton_mxfp8_dequant_dim0(
        e4m3_data: torch.Tensor,
        e8m0_scales: torch.Tensor,
        out_dtype: torch.dtype,
        inner_block_size=32,
    ) -> torch.Tensor:
        raise AssertionError("needs triton")


_triton_kernels_available = (
    has_triton()
    and torch.cuda.is_available()
    and (is_sm_at_least_100() and is_cuda_version_at_least(12, 8))
    or (is_ROCM() and is_MI350())
)

if _triton_kernels_available:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    IS_ROCM = tl.constexpr(is_ROCM())

    @triton.jit
    def _calculate_reciprocal_scale(scale_e8m0_biased):
        """
        Helper function to calculate reciprocal scale from E8M0 biased exponent.
        """
        FP32_MANTISSA_BITS: tl.constexpr = 23

        # Handle special cases and normal values using nested tl.where
        descale_fp = tl.where(
            scale_e8m0_biased == 255,  # NaN case -> return NaN
            float("nan"),
            tl.where(
                scale_e8m0_biased == 254,  # Inf case -> return 2^-127
                2**-127,
                tl.where(
                    scale_e8m0_biased == 0,  # Zero case -> return 1.0 (no scaling)
                    1.0,
                    # Normal case: fast bit manipulation (254 - biased_exp) << 23
                    ((254 - scale_e8m0_biased).to(tl.int32) << FP32_MANTISSA_BITS).to(
                        tl.float32, bitcast=True
                    ),
                ),
            ),
        )

        return descale_fp

    @triton.jit
    def _triton_calculate_scale_rceil(x, axis, USE_PTX: tl.constexpr):
        """
        Calculates and returns reciprocal scale using RCEIL rounding mode
        """
        # There is no good support for accessing globals from a jit'ed triton
        # function, so we redefine them here. Since this is prototype code which
        # we plan to remove after torch.compile catches up, this is fine.
        e8m0_exponent_bias = 127

        # Find the maximum absolute value for each row
        max_abs = tl.max(x, axis=axis)

        # Check for NaN presence: if ANY element in each row is NaN,
        # set that row's max_abs to NaN (per-axis NaN detection)
        nan_mask = x != x
        has_nan_per_axis = tl.max(nan_mask, axis=axis)

        # If any element in a row was NaN, set that row's max_abs to NaN
        max_abs = tl.where(has_nan_per_axis > 0, float("nan"), max_abs)

        F8E4M3_MAX_RCP: tl.constexpr = 1.0 / 448.0

        # Calculate scale input
        scale_input = max_abs * F8E4M3_MAX_RCP

        if USE_PTX:
            # Use PTX instruction for normal values
            scale_e8m0_biased = tl.inline_asm_elementwise(
                asm="cvt.rp.satfinite.ue8m0x2.f32 $0, 0.0, $1;",
                constraints="=h,r",
                args=[scale_input.to(tl.float32, bitcast=False)],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            ).to(tl.uint8)
        else:
            # Fallback implementation
            scale_e8m0_unbiased = tl.clamp(
                tl.ceil(tl.log2(scale_input)),
                min=-1 * e8m0_exponent_bias,
                max=e8m0_exponent_bias,
            )
            scale_e8m0_biased = (scale_e8m0_unbiased + 127).to(tl.uint8)

        descale_fp = _calculate_reciprocal_scale(scale_e8m0_biased)

        return descale_fp, scale_e8m0_biased

    @triton.jit
    def _triton_calculate_scale_floor(
        x,
        axis,
    ):
        # There is no good support for accessing globals from a jit'ed triton
        # function, so we redefine them here. Since this is prototype code which
        # we plan to remove after torch.compile catches up, this is fine.
        target_max_pow2 = 8
        e8m0_exponent_bias = 127
        bf16_mbits = 7
        bf16_exp_bias = 127

        # Find the maximum absolute value for each row
        max_abs = tl.max(x, axis=axis)

        # Original floor implementation
        # Calculate the e8m0 scale by extracting the exponent (floor)
        max_abs = max_abs.to(tl.bfloat16)
        max_abs_int16 = max_abs.to(tl.int16, bitcast=True)
        extracted_pow2 = ((max_abs_int16 >> bf16_mbits) & 0b11111111) - bf16_exp_bias
        extracted_pow2 = extracted_pow2 - target_max_pow2
        scale_e8m0_unbiased = extracted_pow2.to(tl.bfloat16)

        # Clamp to exponents that can be represented in e8m0
        # Add 1 to capture NaNs
        scale_e8m0_unbiased = tl.clamp(
            scale_e8m0_unbiased, -1 * e8m0_exponent_bias, e8m0_exponent_bias + 1
        )

        # Create the biased e8m0 representation and cast it to 8 bits
        scale_e8m0_biased = scale_e8m0_unbiased + e8m0_exponent_bias
        scale_e8m0_biased = scale_e8m0_biased.to(tl.uint8)

        # Calculate reciprocal scale using helper function for consistency with RCEIL
        descale_fp = _calculate_reciprocal_scale(scale_e8m0_biased)

        return descale_fp, scale_e8m0_biased

    @triton.autotune(
        configs=_get_mxfp8_quant_autotune_configs(),
        key=["n_cols", "INNER_BLOCK_SIZE"],
    )
    @triton.jit
    def to_mxfp8_dim1_kernel(
        x_ptr,  # pointer to input tensor
        output_col_major_ptr,  # pointer to column-major output tensor (column-normalized)
        col_scale_ptr,  # pointer to store scales
        n_rows,  # number of rows in the tensor
        n_cols,  # number of columns in the tensor
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
        INNER_BLOCK_SIZE: tl.constexpr,  # should be 32 for MX
        SCALING_MODE: tl.constexpr,
    ):
        """
        Example tiling for n_rows==8, n_cols=8, ROW_TILE_SIZE=4, COL_TILE_SIZE=4, INNER_BLOCK_SIZE=2,
        pid_row=0, pid_col=0:

        Input (row-major)

        cols      0  1  2  3  4  5  6  7
        --------------------------------
        rows 0 |  0  1  2  3
             1 |  8  9 10 11
             2 | 16 17 18 19
             3 | 24 25 26 27
             4 |
             5 |
             6 |
             7 |

        Output (row-major of transpose), ids are from input

        cols      0  1  2  3  4  5  6  7
        --------------------------------
        rows 0 |  0  8 16 24
             1 |  1  9 17 25
             2 |  2 10 18 26
             3 |  3 11 19 27
             4 |
             5 |
             6 |
             7 |

        Output (scales), s(0, 8) means the scale used to cast elements 0 and 8

        rows           0          1  ...      4  ...       31
        ------------------------------------------------------
                  s(0, 8)  s(16, 24) ... s(1, 9) ... s(19, 27)
        """

        BLOCKS_PER_ROW_TILE: tl.constexpr = ROW_TILE_SIZE // INNER_BLOCK_SIZE

        # Get program ID
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)

        # Calculate starting row and column for this tile
        start_row = pid_row * ROW_TILE_SIZE
        start_col = pid_col * COL_TILE_SIZE

        # Create offsets for the block
        row_offsets = tl.arange(0, ROW_TILE_SIZE)
        col_offsets = tl.arange(0, COL_TILE_SIZE)

        # Compute global row/col positions
        rows = start_row + row_offsets[:, None]  # Convert to 2D for proper broadcasting
        cols = start_col + col_offsets[None, :]

        # Create masks for out-of-bounds accesses
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        mask = row_mask & col_mask

        # Compute memory offsets for row-major layout (rows, cols)
        row_major_offsets = rows.to(tl.int64) * n_cols + cols

        # Compute memory offsets for column-major layout (cols, rows)
        col_major_offsets = cols.to(tl.int64) * n_rows + rows

        # Load the entire block in a single operation
        # shape: (ROW_TILE_SIZE, COL_TILE_SIZE)
        x_block = tl.load(x_ptr + row_major_offsets, mask=mask)

        # Transpose dim0 and dim1
        # shape: (COL_TILE_SIZE, ROW_TILE_SIZE)
        x_block_t = tl.trans(x_block)

        # Reshape to inner tile size
        # shape: (COL_TILE_SIZE, ROW_TILE_SIZE) -> (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, INNER_BLOCK_SIZE)
        x_block_t_r = x_block_t.reshape(
            COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, INNER_BLOCK_SIZE
        )

        # Calculate the absolute values of elements in the block
        x_block_abs_t_r = tl.abs(x_block_t_r)

        # Find the maximum absolute value for each column
        # shape: (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE,)
        if SCALING_MODE == "rceil":
            col_rcp_scale_fp32, col_scale_e8m0_r = _triton_calculate_scale_rceil(
                x_block_abs_t_r,
                axis=1,
                USE_PTX=not IS_ROCM,
            )
        else:
            tl.static_assert(SCALING_MODE == "floor")
            col_rcp_scale_fp32, col_scale_e8m0_r = _triton_calculate_scale_floor(
                x_block_abs_t_r,
                axis=1,
            )

        # Divide each column by scale
        # Broadcasting col_scale to match x_block's shape
        # x_block_t_r shape (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, INNER_BLOCK_SIZE)
        # col_scale shape (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE,) -> (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, 1)
        col_normalized_t_r = x_block_t_r * col_rcp_scale_fp32[:, None]

        # Reshape back to original tile size
        col_normalized_t = tl.reshape(col_normalized_t_r, COL_TILE_SIZE, ROW_TILE_SIZE)

        # Undo the transpose
        col_normalized = tl.trans(col_normalized_t)

        # Quantize to float8
        col_normalized = col_normalized.to(tl.float8e4nv)

        # Store the column-normalized result in column-major format
        # TODO(future): this mask is for row-major likely need to transpose it for col-major
        tl.store(output_col_major_ptr + col_major_offsets, col_normalized, mask=mask)

        # reshape col_scale_e8m0_r to col_scale_e8m0
        # shape: (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE,) -> (COL_TILE_SIZE, BLOCKS_PER_ROW_TILE,)
        col_scale_e8m0 = col_scale_e8m0_r.reshape(COL_TILE_SIZE * BLOCKS_PER_ROW_TILE)

        col_scale_start_offsets = (
            (pid_col * COL_TILE_SIZE * (n_rows // ROW_TILE_SIZE))
            * BLOCKS_PER_ROW_TILE  # number of blocks seen so far
            + pid_row * BLOCKS_PER_ROW_TILE  # increment BLOCKS_PER_ROW_TILE
        )

        col_scale_start_ptr = col_scale_ptr + col_scale_start_offsets

        # calculate col_scale_indices
        col_scale_indices = tl.arange(0, COL_TILE_SIZE * BLOCKS_PER_ROW_TILE)

        # How many values are in all the other columns for this row_pid, need to jump
        # over them for every BLOCKS_PER_ROW_TILE values
        jump_vals_per_col = (n_rows - ROW_TILE_SIZE) // INNER_BLOCK_SIZE

        # example transformation (specifics depend on tile sizes):
        # [0, 1, 2, 3, 4, 5, 6, 7] -> [0, 1, 4, 5, 8, 9, 12, 13]
        col_scale_indices = col_scale_indices + (
            (col_scale_indices // BLOCKS_PER_ROW_TILE) * jump_vals_per_col
        )

        # TODO(future): mask this store
        tl.store(col_scale_start_ptr + col_scale_indices, col_scale_e8m0)

    @triton.autotune(
        configs=_get_mxfp8_quant_autotune_configs(),
        key=["n_cols", "SCALE_BLOCK_SIZE"],
    )
    @triton.jit
    def to_mxfp8_dim0_kernel(
        x_ptr,
        output_ptr,
        scale_ptr,
        n_rows,
        n_cols,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
        SCALE_BLOCK_SIZE: tl.constexpr,  # should be 32 for MX
        SCALING_MODE: tl.constexpr,
    ):
        """
        Quantizes a high precision tensor to mxfp8 rowwise (1x32 scaling granularity).
        """

        SCALE_BLOCKS_PER_COL_TILE: tl.constexpr = COL_TILE_SIZE // SCALE_BLOCK_SIZE

        # Get program ID
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)

        start_row = pid_row * ROW_TILE_SIZE
        start_col = pid_col * COL_TILE_SIZE
        row_offs = start_row + tl.arange(0, ROW_TILE_SIZE)[:, None]
        col_offs = start_col + tl.arange(0, COL_TILE_SIZE)[None, :]

        # Compute memory offsets for row-major layout (rows, cols)
        row_major_offsets = (
            row_offs.to(tl.int64) * n_cols + col_offs
        )  # use int64 to prevent overlow on large tensors

        # Load the entire block in a single operation
        # shape: (ROW_TILE_SIZE, COL_TILE_SIZE)
        mask = (row_offs < n_rows) & (col_offs < n_cols)
        x_block = tl.load(x_ptr + row_major_offsets, mask=mask)

        # Reshape to inner tile size for rowwise scaling
        # shape: (ROW_TILE_SIZE, COL_TILE_SIZE) -> (ROW_TILE_SIZE * BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE)
        x_block_r = x_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE
        )

        # Calculate the absolute values of elements in the block
        x_block_abs_r = tl.abs(x_block_r)

        # Calcculate the reciprocal fp32 scale (for quantization) and the e8m0 scale (for GEMM)
        if SCALING_MODE == "rceil":
            descale_fp32_r, scale_e8m0_r = _triton_calculate_scale_rceil(
                x_block_abs_r,
                axis=1,
                USE_PTX=not IS_ROCM,
            )
        else:
            tl.static_assert(SCALING_MODE == "floor")
            descale_fp32_r, scale_e8m0_r = _triton_calculate_scale_floor(
                x_block_abs_r,
                axis=1,
            )

        # Both modes use multiplication now
        descale_broadcast = descale_fp32_r[:, None]
        scaled_data_r = x_block_r * descale_broadcast

        # Reshape back to original tile size
        e4m3_data_2d = tl.reshape(scaled_data_r, ROW_TILE_SIZE, COL_TILE_SIZE).to(
            tl.float8e4nv
        )

        # Store the row-normalized result in row-major format
        tl.store(output_ptr + row_major_offsets, e4m3_data_2d, mask=mask)

        # Store e8m0 scales
        scales_per_row = n_cols // SCALE_BLOCK_SIZE

        # Calculate scale storage offsets and mask
        scale_row_indices = (
            pid_row * ROW_TILE_SIZE + tl.arange(0, ROW_TILE_SIZE)[:, None]
        )
        scale_col_indices = (
            pid_col * SCALE_BLOCKS_PER_COL_TILE
            + tl.arange(0, SCALE_BLOCKS_PER_COL_TILE)[None, :]
        )
        scale_offsets = scale_row_indices * scales_per_row + scale_col_indices
        scale_mask = (scale_row_indices < n_rows) & (scale_col_indices < scales_per_row)

        # Reshape scale values to 2D and store
        scale_e8m0_2d = scale_e8m0_r.reshape(ROW_TILE_SIZE, SCALE_BLOCKS_PER_COL_TILE)
        tl.store(scale_ptr + scale_offsets, scale_e8m0_2d, mask=scale_mask)

    @triton_op("torchao::triton_to_mxfp8_dim0", mutates_args={})
    def triton_to_mxfp8_dim0(
        x: torch.Tensor,
        inner_block_size: int = 32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Input:
        * `x` - input tensor, in row major memory layout
        * `inner_block_size` - size of tiles to scale across, default is 32 for MX recipes
        * `scaling_mode` - floor or rceil

        Output:
        * `output`: the `float8_e4m3fn` values of `x` cast to mxfp8 across dim0 (rowwise)
        * `scale`: the `e8m0` values of `x_scale` used to cast `x` to mxfp8 across dim0
        """
        assert x.is_contiguous(), "`x` must be contiguous"
        assert inner_block_size <= 32, "inner_block_size must be <= 32"
        assert x.dtype == torch.bfloat16, (
            f"only bfloat16 inputs are supported, got {x.dtype}"
        )
        assert scaling_mode in (
            "floor",
            "rceil",
        ), "only floor and rceil scaling modes are supported"

        # Reshape tensor to 2d if necessary and get shape
        x_orig_shape = x.shape
        x = x.reshape(-1, x.shape[-1])
        n_rows, n_cols = x.shape

        assert n_cols % inner_block_size == 0, (
            "columns must be divisible by inner block size"
        )

        # Create output tensors
        output = torch.empty(
            (n_rows, n_cols), dtype=torch.float8_e4m3fn, device=x.device
        )

        # Create scale tensors for rowwise scaling
        scale = torch.empty(
            (n_rows, n_cols // inner_block_size),
            dtype=torch.uint8,
            device=x.device,
        )

        # Calculate grid dimensions based on tile size
        grid = lambda META: (
            triton.cdiv(n_rows, META["ROW_TILE_SIZE"]),
            triton.cdiv(n_cols, META["COL_TILE_SIZE"]),
        )

        # Launch the kernel
        wrap_triton(to_mxfp8_dim0_kernel)[grid](
            x_ptr=x,
            output_ptr=output,
            scale_ptr=scale,
            n_rows=n_rows,
            n_cols=n_cols,
            SCALE_BLOCK_SIZE=inner_block_size,
            SCALING_MODE=scaling_mode.lower(),
        )

        # Reshape output back to original shape
        output = output.reshape(x_orig_shape)
        scale = scale.reshape(*x_orig_shape[:-1], scale.shape[-1])

        return (
            output,
            scale.view(torch.float8_e8m0fnu),
        )

    @triton_op("torchao::triton_to_mxfp8_dim1", mutates_args={})
    def triton_to_mxfp8_dim1(
        x: torch.Tensor, inner_block_size: int = 32, scaling_mode: str = "rceil"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Input:
        * `x` - input tensor, in row major memory layout
        * `inner_block_size` - size of tiles to scale across, default is 32 for MX recipes

        Output:
        * `output_col_major`: the `float8_e4m3fn` values of `x` cast to mxfp8 across dim1
        * `col_scale`: the `e8m0` values of `x_scale` used to cast `x` to mxfp8 across dim1
        """
        assert x.is_contiguous(), "`x` must be contiguous"
        assert inner_block_size <= 32

        # Get tensor shape
        n_rows, n_cols = x.shape

        # Masking of loads and stores is not well tested yet, so for now enforce
        # shapes which do not need masking. Note that this condition depends on max values of
        # ROW_TILE_SIZE and COL_TILE_SIZE, which are autotuned above.
        # TODO(future): implement and test masking and remove this restriction
        max_row_tile_size = 128
        max_col_tile_size = 128
        assert n_rows % max_row_tile_size == 0, "unsupported"
        assert n_cols % max_col_tile_size == 0, "unsupported"

        # Create output tensors
        output_col_major = torch.empty(
            (n_cols, n_rows), dtype=torch.float8_e4m3fn, device=x.device
        )

        # Create scale tensors
        col_scale = torch.empty(
            (n_cols, n_rows // inner_block_size, 1),
            dtype=torch.uint8,
            device=x.device,
        )

        # Calculate grid dimensions based on tile size
        grid = lambda META: (
            triton.cdiv(n_rows, META["ROW_TILE_SIZE"]),
            triton.cdiv(n_cols, META["COL_TILE_SIZE"]),
        )

        # Launch the kernel
        wrap_triton(to_mxfp8_dim1_kernel)[grid](
            x_ptr=x,
            output_col_major_ptr=output_col_major,
            col_scale_ptr=col_scale,
            n_rows=n_rows,
            n_cols=n_cols,
            INNER_BLOCK_SIZE=inner_block_size,
            SCALING_MODE=scaling_mode,
        )

        return (
            output_col_major.t(),
            col_scale.view(torch.float8_e8m0fnu).squeeze(-1),
        )

    @register_sharding(torch.ops.torchao.triton_to_mxfp8_dim0.default)
    def custom_triton_to_mxfp8_dim0_sharding(x, inner_block_size=32):
        replicate = ([Replicate(), Replicate()], [Replicate(), None])
        shard_dim0 = ([Shard(0), Shard(0)], [Shard(0), None])
        shard_dim1 = ([Shard(1), Shard(1)], [Shard(1), None])
        acceptable_shardings = [replicate, shard_dim0, shard_dim1]
        return acceptable_shardings

    @register_sharding(torch.ops.torchao.triton_to_mxfp8_dim1.default)
    def custom_triton_to_mxfp8_dim1_sharding(x, inner_block_size=32):
        replicate = ([Replicate(), Replicate()], [Replicate(), None])
        # Note that the data is returned transposed, which is why
        # we flip the sharding dim below
        shard_dim0 = ([Shard(1), Shard(1)], [Shard(0), None])
        shard_dim1 = ([Shard(0), Shard(0)], [Shard(1), None])
        acceptable_shardings = [replicate, shard_dim0, shard_dim1]
        return acceptable_shardings

else:

    def triton_to_mxfp8_dim0(
        x: torch.Tensor,
        inner_block_size=32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")

    def triton_to_mxfp8_dim1(
        x,
        inner_block_size=32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")


_mxfp8_cuda_kernels_available = (
    torch.cuda.is_available()
    and is_sm_at_least_100()
    and is_cuda_version_at_least(12, 8)
)

if _mxfp8_cuda_kernels_available:
    lib = torch.library.Library("torchao", "FRAGMENT")
    lib.define(
        "mxfp8_quantize(Tensor input, bool rowwise, bool colwise, int scale_dim_x, int scale_dim_y, str fp8_format, str scaling_mode) -> (Tensor, Tensor, Tensor, Tensor)",
        tags=[torch._C.Tag.needs_fixed_stride_order],
    )

    def mxfp8_quantize_cuda(
        x: torch.Tensor,
        rowwise: bool = False,
        colwise: bool = True,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantizes a 2D tensor to MXFP8 format using CUDA kernels.

        This is a high-level wrapper that calls the underlying CUDA kernel via
        torch.ops.torchao.mxfp8_quantize.

        Args:
            x: Input tensor to be quantized. Must be 2D with shape (rows, cols).
            rowwise: If True, compute rowwise scales.
            colwise: If True, compute colwise scales.
            scaling_mode: Scaling mode for quantization. Defaults to "floor".

        Returns:
            Tuple of (output_rowwise, output_colwise, scales_rowwise, scales_colwise)
        """
        # Input shape must be 2D.
        assert x.ndim == 2
        rows, cols = x.shape

        # Block size must be a multiple of 32.
        block_size = 32
        assert rows % block_size == 0, "rows must be a multiple of 32"
        assert cols % block_size == 0, "cols must be a multiple of 32"

        scale_dim_x = 1
        scale_dim_y = block_size
        fp8_format = "e4m3"
        output_rowwise, output_colwise, scales_rowwise, scales_colwise = (
            torch.ops.torchao.mxfp8_quantize.default(
                x,
                rowwise,
                colwise,
                scale_dim_x,
                scale_dim_y,
                fp8_format,
                scaling_mode,
            )
        )
        return output_rowwise, output_colwise, scales_rowwise, scales_colwise

    @torch.library.register_fake("torchao::mxfp8_quantize")
    def _fake_mxfp8_quantize(
        x: torch.Tensor,
        rowwise: bool,
        colwise: bool,
        scale_dim_x: int,
        scale_dim_y: int,
        fp8_format: str,
        scaling_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fake/meta implementation for mxfp8_quantize."""
        assert x.ndim == 2
        rows, cols = x.shape
        num_row_blocks = rows // 32
        num_col_blocks = cols // 32

        # rowwise
        if rowwise:
            output_rowwise = x.new_empty(rows, cols, dtype=torch.float8_e4m3fn)
            scales_rowwise = x.new_empty(
                rows, num_col_blocks, 1, dtype=torch.float8_e8m0fnu
            )
        else:
            output_rowwise = x.new_empty(0, dtype=torch.float8_e4m3fn)
            scales_rowwise = x.new_empty(0, dtype=torch.float8_e8m0fnu)

        # colwise
        if colwise:
            # column major
            output_colwise = torch.empty_strided(
                (rows, cols), (1, rows), dtype=torch.float8_e4m3fn, device=x.device
            )

            # colwise scales are written in column-major format to avoid uncoalesced global memory accesses
            scales_colwise = torch.empty_strided(
                (cols, num_row_blocks),
                (1, cols),
                dtype=torch.float8_e8m0fnu,
                device=x.device,
            )
        else:
            output_colwise = x.new_empty(0, dtype=torch.float8_e4m3fn)
            scales_colwise = x.new_empty(0, dtype=torch.float8_e8m0fnu)

        return output_rowwise, output_colwise, scales_rowwise, scales_colwise

    @register_sharding(torch.ops.torchao.mxfp8_quantize.default)
    def custom_mxfp8_quantize_cuda_dim1_sharding(
        x: torch.Tensor,
        rowwise: bool,
        colwise: bool,
        scale_dim_x: int,
        scale_dim_y: int,
        fp8_format: str,
        scaling_mode: str,
    ):
        # Op returns 4 tensors: (output_rowwise, output_colwise, scales_rowwise, scales_colwise)
        # When rowwise=False, outputs 0 and 2 are empty tensors (size 0).
        # output_colwise has shape (rows, cols) in col-major order.
        # scales_colwise has shape (cols, num_row_blocks) in col-major order.
        #
        # Format: (output_placements, input_placements)
        # Input placements: one per arg (x=Tensor, then 6 non-tensor args=None)
        # Output placements: one per output tensor (4 total)

        non_tensor_args = [None, None, None, None, None, None]

        # When input is replicated, all outputs are replicated.
        rule_replicated = (
            [Replicate(), Replicate(), Replicate(), Replicate()],
            [Replicate()] + non_tensor_args,
        )

        # When input is sharded along dim 0:
        # output_colwise (rows, cols) col-major: rows are sharded → Shard(0)
        # scales_colwise (cols, num_row_blocks) col-major: row blocks sharded → Shard(1)
        # Unused rowwise outputs (empty tensors): Replicate()
        rule_shard_dim0 = (
            [Replicate(), Shard(0), Replicate(), Shard(1)],
            [Shard(0)] + non_tensor_args,
        )

        # When input is sharded along dim 1:
        # output_colwise: cols are sharded → Shard(1)
        # scales_colwise: col dim is sharded → Shard(0)
        rule_shard_dim1 = (
            [Replicate(), Shard(1), Replicate(), Shard(0)],
            [Shard(1)] + non_tensor_args,
        )

        return [rule_replicated, rule_shard_dim0, rule_shard_dim1]

else:

    def mxfp8_quantize_cuda(
        x: torch.Tensor,
        rowwise: bool = False,
        colwise: bool = True,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            "`mxfp8_quantize_cuda` needs (1) torch 2.8+ and (2) torchao built from source on a machine with CUDA capability 10.0+. Please see https://github.com/pytorch/ao/issues/2932 for more details."
        )


_mslk_available = importlib.util.find_spec("mslk") is not None


def mslk_quantize_nvfp4(
    x: torch.Tensor, per_tensor_scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor to NVFP4 using the MSLK triton kernel.

    Args:
        x: Input tensor to quantize.
        per_tensor_scale: Optional per-tensor scale (TorchAO convention: amax / (F8E4M3_MAX * F4_E2M1_MAX)).
            If None, the global scale is not applied (single-level block-wise scaling only).

    Returns:
        Tuple of (blockwise_scales, quantized_data_uint8) matching TorchAO's convention.
    """
    mslk_global_scale = (
        per_tensor_scale.reciprocal() if per_tensor_scale is not None else None
    )
    return _mslk_quantize_nvfp4_custom_op(x, mslk_global_scale)


@torch.library.custom_op("ao::mslk_quantize_nvfp4", mutates_args=())
def _mslk_quantize_nvfp4_custom_op(
    x: torch.Tensor, global_scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inner custom op for MSLK NVFP4 quantization.

    Args:
        x: Input tensor to quantize.
        global_scale: Optional global scale in MSLK convention (1.0 / per_tensor_scale).
            If None, the global scale is not applied (treated as 1.0).

    Returns:
        Tuple of (blockwise_scales, quantized_data_uint8) matching TorchAO's convention.
    """
    assert _mslk_available, (
        "mslk is required for NVFP4 triton quantization. "
        "Install from https://github.com/meta-pytorch/MSLK"
    )
    from mslk.quantize.triton.fp4_quantize import (
        triton_quantize_nvfp4 as _mslk_triton_quantize_nvfp4,
    )

    if global_scale is None:
        assert is_mslk_version_at_least("1.1.0"), (
            "Optional global_scale support requires MSLK >= 1.1.0, "
            "Please upgrade MSLK: https://github.com/pytorch/MSLK"
        )

    data_lp, blockwise_scales = _mslk_triton_quantize_nvfp4(x, global_scale)
    return blockwise_scales, data_lp.view(torch.uint8)


@_mslk_quantize_nvfp4_custom_op.register_fake
def _(x, global_scale=None):
    # Mirror the reshape logic from the real MSLK kernel
    orig_leading_dims, orig_N = x.shape[:-2], x.shape[-1]
    x_2d = x.reshape(-1, orig_N)
    M, N = x_2d.shape

    num_scales = N // 16
    n_row_blocks = triton.cdiv(M, 128)
    n_col_blocks = triton.cdiv(num_scales, 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    scales = x.new_empty(padded_rows, padded_cols, dtype=torch.float8_e4m3fn)
    xq = x.new_empty(M, N // 2, dtype=torch.uint8)

    # Reshape back to match original leading dims
    scales = scales.view(*orig_leading_dims, -1, padded_cols)
    xq = xq.view(*orig_leading_dims, -1, N // 2)
    return scales, xq


def mslk_calculate_group_max(x: torch.Tensor, m_sizes: torch.Tensor) -> torch.Tensor:
    """Compute per-expert activation global scale (encoding convention).

    Args:
        x: [M, K] concatenated activation tensor (bf16/fp16).
        m_sizes: [E] int64 tensor of rows per expert.

    Returns:
        Per-expert global scale in encoding convention (448 * FP4_MAX / amax),
        shape [E], dtype float32.
    """
    return _mslk_calculate_group_max_custom_op(x, m_sizes)


@torch.library.custom_op("ao::mslk_calculate_group_max", mutates_args=())
def _mslk_calculate_group_max_custom_op(
    x: torch.Tensor, m_sizes: torch.Tensor
) -> torch.Tensor:
    assert _mslk_available, (
        "mslk is required for calculate_group_max. "
        "Install from https://github.com/meta-pytorch/MSLK"
    )
    from mslk.quantize.triton.fp4_quantize import calculate_group_max

    global_scale, _ = calculate_group_max(x, m_sizes)
    return global_scale


@_mslk_calculate_group_max_custom_op.register_fake
def _(x, m_sizes):
    E = m_sizes.shape[0]
    return x.new_empty(E, dtype=torch.float32)


def mslk_quantize_nvfp4_stacked(
    m_sizes: torch.Tensor,
    x: torch.Tensor,
    global_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize concatenated MoE activations to NVFP4 with per-expert global scales.

    Args:
        m_sizes: [E] int64 tensor of rows per expert.
        x: [M, K] concatenated activation tensor (bf16/fp16).
        global_scale: [E] fp32 per-expert global scales in encoding convention.

    Returns:
        Tuple of (xq, scale):
            xq: [M, K//2] float4_e2m1fn_x2 packed FP4 data.
            scale: Padded+swizzled float8_e4m3fn block scales.
    """
    return _mslk_quantize_nvfp4_stacked_custom_op(m_sizes, x, global_scale)


@torch.library.custom_op("ao::mslk_quantize_nvfp4_stacked", mutates_args=())
def _mslk_quantize_nvfp4_stacked_custom_op(
    m_sizes: torch.Tensor,
    x: torch.Tensor,
    global_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert _mslk_available, (
        "mslk is required for nvfp4_quantize_stacked. "
        "Install from https://github.com/meta-pytorch/MSLK"
    )
    from mslk.quantize.triton.fp4_quantize import nvfp4_quantize_stacked

    xq, scale = nvfp4_quantize_stacked(m_sizes, x, global_scale)
    return xq, scale


@_mslk_quantize_nvfp4_stacked_custom_op.register_fake
def _(m_sizes, x, global_scale):
    M, K = x.shape[0], x.shape[1]
    num_segments = m_sizes.shape[0]
    # Upper-bound on padded total rows (each segment can add at most 127 padding rows)
    padded_total_M_ub = M + num_segments * 127
    num_scales_per_row = K // 16
    n_col_blocks = triton.cdiv(num_scales_per_row, 4)
    padded_cols = n_col_blocks * 4
    xq = x.new_empty(M, K // 2, dtype=torch.float4_e2m1fn_x2)
    scale = x.new_empty(padded_total_M_ub, padded_cols, dtype=torch.float8_e4m3fn)
    return xq, scale


# =============================================================================
# Neuron (AWS Trainium trn3) MXFP8 custom ops
# =============================================================================
# quantize_mx and (fused_)quantize_mx_scaled_mm lower through the neuron graph
# compiler via torch_neuronx's generic MLIR framework (Operation + TorchMlirOpImpl).
# Gated on a Neuron device; registers nothing off-Neuron.

_neuron_kernels_available = is_trn3()

# Kernel-selecting env vars of the removed env-driven Neuron path. Not
# NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE: torchao no longer reads it, but it is a
# torch_neuronx / nkilib setting (torch_neuronx sets it itself for host collectives).
_REMOVED_NEURON_MXFP8_ENV_VARS = (
    "MXLINEAR_FUSED_NKI",
    "MXLINEAR_FUSED_MODE",
    "MXFP8_NKI_FUSED_BWD",
    "MXFP8_NKI_1X32",
    "MXFP8_NKI_FAST_DMA_TRANSPOSE",
    "MXFP8_NKI_SPILL_RELOAD",
)


def _check_no_removed_neuron_mxfp8_env_vars() -> None:
    # Raise rather than ignore: a run that sets these expects a kernel it no longer gets.
    found = sorted(n for n in _REMOVED_NEURON_MXFP8_ENV_VARS if n in os.environ)
    if found:
        raise RuntimeError(
            f"{', '.join(found)} no longer select the Neuron MXFP8 kernel; unset them. "
            "Select it with torchao.prototype.mx_formats.neuron_mxfp8."
            "NeuronMXFP8BackendOptions (e.g. torchtitan MXFP8LinearConverter "
            "backend_options); MXFP8Linear(kernel_preference=NEURON) uses its defaults."
        )


if _neuron_kernels_available:
    _check_no_removed_neuron_mxfp8_env_vars()

    import nki
    from nki.compiler.frontend import TracerFrontend
    from torch.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy
    from torch.distributed.tensor._ops import (
        generate_redistribute_costs,
        register_op_strategy,
    )
    from torch.distributed.tensor._ops._einsum_strategy import gen_einsum_strategies
    from torch.distributed.tensor._ops.utils import is_tensor_shardable
    from torch_neuronx.neuron_dynamo_backend.decompositions import (
        neuron_decompositions,
        register_decomposition,
    )
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.python_ops.base import Operation
    from torch_neuronx.python_ops.torch_mlir.op_impl import TorchMlirOpImpl

    # MX dtype constants + fp8 c10::ScalarType map live in torchao (not
    # torch_neuronx) so these ops import against pure mainline torch-neuronx.
    from torchao.prototype.mx_formats._neuron_mx_dtypes import (
        MX_BLOCK_SIZE,
        SUPPORTED_MX_INPUT_DTYPES,
        SUPPORTED_MXFP8_DTYPES,
        torch_dtype_to_scalar_type,
    )

    # -- aten::_scaled_mm sharding ---------------------------------------------
    # torch-neuronx implements MXFP8 aten::_scaled_mm (aten contract: mat2 [K, N], raw
    # (M, K/32) / (N, K/32) scales). torch's single-dim strategy copies each operand's
    # placement onto a 2D scale, which is wrong for the MX scale_b ([N, K/32] against a
    # [K, N] mat2), and rejects bias. So MX calls (both scales e8m0) get the placements
    # below, and every other _scaled_mm (tensorwise / rowwise fp8) keeps torch's.
    def _is_mx_scaled_mm(args_meta) -> bool:
        return all(
            getattr(s, "dtype", None) == torch.float8_e8m0fnu for s in args_meta[2:4]
        )

    def _mx_scaled_mm_bias(args_meta, kwargs_meta):
        return args_meta[4] if len(args_meta) > 4 else kwargs_meta.get("bias")

    def _mx_scaled_mm_single_dim_strategy(op, args_meta, kwargs_meta):
        has_bias = _mx_scaled_mm_bias(args_meta, kwargs_meta) is not None
        R = Replicate()

        # [out, mat1, mat2, scale_a, scale_b(, bias)]; all-Replicate is implied.
        def strategy(out, m1, m2, sa, sb, b):
            return [out, m1, m2, sa, sb] + ([b] if has_bias else [])

        strategies = [
            # Shard M: mat1 rows and scale_a rows.
            strategy(Shard(0), Shard(0), R, Shard(0), R, R),
            # Shard N: mat2 columns, scale_b rows, bias.
            strategy(Shard(1), R, Shard(1), R, Shard(0), Shard(0)),
        ]
        # Shard K -> partial sum. The op adds the bias on every shard, so the reduced
        # output would hold it mesh-size times.
        if not has_bias:
            strategies.append(strategy(Partial(), Shard(1), Shard(0), Shard(1), Shard(1), None))
        return strategies

    def _mx_scaled_mm_local_k_ok(input_specs) -> bool:
        # torch-neuronx's MXFP8 _scaled_mm needs K >= 128 and K % 32 == 0 on each rank.
        mat1 = input_specs[0]
        k = mat1.shape[1]
        for mesh_dim, p in enumerate(mat1.placements):
            if p.is_shard(1):
                k //= mat1.mesh.size(mesh_dim)
        return k >= 128 and k % MX_BLOCK_SIZE == 0

    def _wrap_scaled_mm_strategy():
        # Checked against torch 2.14's ShardingPropagator, which consults
        # op_single_dim_strategy_funcs before any register_sharding rule.
        import dataclasses

        from torch.distributed.tensor import DTensor

        funcs = DTensor._op_dispatcher.sharding_propagator.op_single_dim_strategy_funcs
        op = torch.ops.aten._scaled_mm.default
        torch_info = funcs[op]
        if getattr(torch_info.func, "_torchao_mx", False):
            return
        torch_func, torch_filter = torch_info.func, torch_info.full_mesh_strategy_filter

        def func(op, args_meta, kwargs_meta):
            if _is_mx_scaled_mm(args_meta):
                return _mx_scaled_mm_single_dim_strategy(op, args_meta, kwargs_meta)
            return torch_func(op, args_meta, kwargs_meta)

        def full_mesh_filter(mesh, op_schema, input_specs, output_specs):
            if _is_mx_scaled_mm(op_schema.args_meta):
                return _mx_scaled_mm_local_k_ok(input_specs)
            return torch_filter is None or torch_filter(
                mesh, op_schema, input_specs, output_specs
            )

        func._torchao_mx = True
        funcs[op] = dataclasses.replace(
            torch_info, func=func, full_mesh_strategy_filter=full_mesh_filter
        )

    _wrap_scaled_mm_strategy()

    # -- aten::quantize_mx -----------------------------------------------------

    def _quantize_mx_mlir(
        input: torch.Tensor,
        dim: int = -1,
        block_size: int = 32,
        dtype: torch.dtype = torch.float8_e4m3fn,
        scale_calculation_mode: int = 0,
    ):
        """Invoke aten.quantize_mx for MLIR compilation.

        The compiler (TorchToNeuron.cpp) matches the shipped ``AtenQuantizeMxOp``
        (``torch.aten.quantize_mx``) with signature: (self, dim, block_size, dtype,
        scale_calculation_mode) -> (output, scale)
        """
        # Map torch.dtype to its c10::ScalarType int for the op (the compiler's
        # quantize_mx lowering reads the dtype as a ScalarType int). Use the
        # torchao-local map in _neuron_mx_dtypes (kept in sync with
        # c10/core/ScalarType.h) so this imports against mainline torch-neuronx
        # without the tnx dtype_utils fp8 dependency; pass an int through as-is.
        dtype_int = (
            torch_dtype_to_scalar_type(dtype)
            if isinstance(dtype, torch.dtype)
            else dtype
        )
        return torch.ops.aten.quantize_mx(
            input, dim, block_size, dtype_int, scale_calculation_mode
        )

    class QuantizeMXMLIRImpl(TorchMlirOpImpl):
        """MLIR implementation for quantize_mx via aten.quantize_mx."""

        def __init__(self):
            super().__init__(
                aten_op_name="aten::quantize_mx",
                torch_fn=_quantize_mx_mlir,
                output_params=None,
                static_argnums=(1, 2, 3, 4),
                static_argnames=(
                    "dim",
                    "block_size",
                    "dtype",
                    "scale_calculation_mode",
                ),
            )

        @property
        def priority(self) -> int:
            return 1

        def can_handle(
            self,
            input: torch.Tensor,
            dim: int = -1,
            block_size: int = 32,
            dtype: torch.dtype = torch.float8_e4m3fn,
            scale_calculation_mode: int = 0,
        ) -> bool:
            return (
                input.device.type == "neuron"
                and input.ndim == 2
                # Last or second-to-last dim only; checked before input.shape[dim].
                and dim in (-1, -2, input.ndim - 1, input.ndim - 2)
                and input.dtype in SUPPORTED_MX_INPUT_DTYPES
                and dtype in SUPPORTED_MXFP8_DTYPES
                and block_size == MX_BLOCK_SIZE
                and input.shape[dim] % block_size == 0
                and scale_calculation_mode == 0
            )

    class QuantizeMXOp(Operation):
        """MXFP8 quantization, lowered via the torch-mlir QuantizeMX custom call."""

        @property
        def op_name(self) -> str:
            return "quantize_mx"

        def _setup_implementations(self):
            self._implementations.append(QuantizeMXMLIRImpl())

    _quantize_mx_op = QuantizeMXOp()

    def quantize_mx_neuron(
        input: torch.Tensor,
        dim: int = -1,
        block_size: int = 32,
        dtype: torch.dtype = torch.float8_e4m3fn,
        scale_calculation_mode: int = 0,
    ):
        """Quantize a bf16 tensor to MXFP8, returning (data, scale)."""
        return _quantize_mx_op(input, dim, block_size, dtype, scale_calculation_mode)

    # TODO(mxfp8): migrate quantize_mx from aten:: to neuron:: -- it is not a real
    # aten op; aten:: is temporary to reuse the shipped matcher. Cross-repo: the
    # rename needs the compiler matcher change landed together.
    @torch.library.custom_op("aten::quantize_mx", mutates_args=())
    def quantize_mx(
        input: torch.Tensor,
        dim: int,
        block_size: int,
        dtype: torch.dtype,
        scale_calculation_mode: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize a bf16 tensor to MXFP8 format.

        Args:
            input: (F, K) bf16 tensor, K must be last dim
            dim: quantization dim (block scaling axis; -1 = last)
            block_size: MXFP8 block size (32)
            dtype: target fp8 dtype (e.g. torch.float8_e4m3fn)
            scale_calculation_mode: scale rounding mode (0 = RCEIL)

        Returns:
            (data, scale) as a 2-tuple (not a list -- the compiler expects a
            2-result op): data [F, K], scale [F, K/block_size].
        """
        if input.ndim != 2:
            raise ValueError(
                f"quantize_mx expects a 2D (F, K) input, got a {input.ndim}D tensor "
                f"with shape {tuple(input.shape)}."
            )
        # Checked before input.shape[dim] below so an out-of-range dim errors clearly.
        if dim not in (-1, -2, input.ndim - 1, input.ndim - 2):
            raise ValueError(
                f"quantize_mx blocks along the last or second-to-last dim (dim=-1/-2 "
                f"or {input.ndim - 1}/{input.ndim - 2}); got dim={dim}."
            )
        if input.dtype not in SUPPORTED_MX_INPUT_DTYPES:
            raise ValueError(
                f"quantize_mx input dtype must be one of {SUPPORTED_MX_INPUT_DTYPES} "
                f"(bf16/f16 high-precision inputs); got {input.dtype}. fp32 is not "
                f"supported and is not downcast implicitly."
            )
        if dtype not in SUPPORTED_MXFP8_DTYPES:
            raise ValueError(
                f"quantize_mx dtype must be one of {SUPPORTED_MXFP8_DTYPES} "
                f"(the supported MXFP8 element dtypes), got {dtype}."
            )
        if block_size != MX_BLOCK_SIZE:
            raise ValueError(
                f"quantize_mx requires block_size == {MX_BLOCK_SIZE} (the MX block "
                f"size the compiler/kernel support); got block_size={block_size}."
            )
        k = input.shape[dim]
        if k % block_size != 0:
            raise ValueError(
                f"quantize_mx requires the quantization dim (size {k}) to be a "
                f"multiple of block_size={block_size}; got {k} % {block_size} = "
                f"{k % block_size}."
            )

        data, scale = quantize_mx_neuron(
            input, dim, block_size, dtype, scale_calculation_mode
        )
        return data, scale

    @quantize_mx.register_fake
    def quantize_mx_fake(input, dim, block_size, dtype, scale_calculation_mode):
        # Data keeps the input shape; the scale is blocked along `dim` (last or
        # second-to-last), i.e. that dim divided by block_size. E.g. [F, K] gives
        # scale [F, K/block] for dim=-1 and [F/block, K] for dim=-2.
        scale_shape = list(input.shape)
        scale_shape[dim] //= block_size
        return (
            torch.empty(tuple(input.shape), dtype=dtype, device=input.device),
            torch.empty(
                tuple(scale_shape), dtype=torch.float8_e8m0fnu, device=input.device
            ),
        )

    @register_sharding(torch.ops.aten.quantize_mx.default)
    def _quantize_mx_sharding(input, dim, block_size, dtype, scale_calculation_mode):
        # data keeps the input layout and scale is blocked along `dim`, so both
        # follow the input placement. Sharding the blocked dim needs whole blocks per
        # rank; mesh.size() is the worst case over the mesh dims that could shard it.
        non_tensor = [None, None, None, None]
        blocked = dim % input.ndim
        strategies = [([Replicate(), Replicate()], [Replicate(), *non_tensor])]
        for d in (0, 1):
            if d != blocked or input.shape[d] % (block_size * input.mesh.size()) == 0:
                strategies.append(([Shard(d), Shard(d)], [Shard(d), *non_tensor]))
        return strategies

    # -- MXFP8 cast wrappers (mirror triton_to_mxfp8_dim0/dim1) ----------------
    # Route the dim0/dim1 mxfp8 cast through the Neuron ``aten::quantize_mx`` op
    # (via MXFP8Dim0/1CastKernelChoice.NEURON_MLIR), matching the triton wrappers'
    # (data, scale) return contract. scale_calculation_mode is fixed at 0 to keep
    # the op call semantics identical across every NEURON_MLIR cast-choice callsite.

    def neuron_mlir_to_mxfp8_dim0(
        x: torch.Tensor,
        block_size: int = 32,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        scaling_mode=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """dim0 cast: quantize along the last dim. Returns (data, scale)."""
        data, scale = torch.ops.aten.quantize_mx(x, -1, block_size, elem_dtype, 0)
        return data, scale

    def neuron_mlir_to_mxfp8_dim1(
        x: torch.Tensor,
        block_size: int = 32,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        scaling_mode=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """dim1 cast: quantize along dim -2. Returns (data, scale).

        Matches the emulated/triton dim1 contract ``to_mx(a.t())`` + ``a_data.t()``:
        data has x's shape with ``data.mT`` contiguous (column-major), and scale is
        ``[K, M/block]``. The aten _scaled_mm contract needs that column-major data
        for mat2. Quantizing ``x.mT`` along its last dim gives both directly.
        """
        data_t, scale = torch.ops.aten.quantize_mx(
            x.mT.contiguous(), -1, block_size, elem_dtype, 0
        )
        return data_t.mT, scale

    # The same casts through the NKI quantize kernel (MXFP8Dim0/1CastKernelChoice.NEURON_NKI).
    # For 2D bf16 input it returns aten::quantize_mx's (data, scale) byte for byte in the
    # logical layout, so the two choices are interchangeable there. The kernel takes 2D bf16
    # only (it would round an fp32 input to bf16 first), so other inputs are rejected.

    def _check_nki_cast_input(x: torch.Tensor, block_size: int) -> None:
        if x.ndim != 2 or x.dtype != torch.bfloat16 or block_size != MX_BLOCK_SIZE:
            raise ValueError(
                f"the NEURON_NKI MXFP8 cast takes a 2D bf16 tensor with block_size "
                f"{MX_BLOCK_SIZE}; got {x.ndim}D {x.dtype}, block_size {block_size}."
            )

    def neuron_nki_to_mxfp8_dim0(
        x: torch.Tensor,
        block_size: int = 32,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        scaling_mode=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """dim0 cast: quantize along the last dim. Returns (data, scale)."""
        _check_nki_cast_input(x, block_size)
        data, scale = torch.ops.neuron.quantize_mx_nki(x, elem_dtype, False, True)
        return data, scale

    def neuron_nki_to_mxfp8_dim1(
        x: torch.Tensor,
        block_size: int = 32,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        scaling_mode=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """dim1 cast: quantize along dim -2. Returns (data, scale), as neuron_mlir_to_mxfp8_dim1."""
        _check_nki_cast_input(x, block_size)
        data, scale = torch.ops.neuron.quantize_mx_nki(x, elem_dtype, True, True)
        return data, scale.t()

    # KernelPreference.AUTO on a Neuron device resolves to these casts. Registered
    # here, inside the trn3 gate, so the entry only exists where aten::quantize_mx
    # is actually registered -- off trn3 the AUTO lookup keeps the cuda defaults.
    MXFP8_AUTO_CAST_KERNEL_CHOICES["neuron"] = (
        MXFP8Dim0CastKernelChoice.NEURON_MLIR,
        MXFP8Dim1CastKernelChoice.NEURON_MLIR,
    )

    # -- neuron::fused_quantize_mx_scaled_mm -----------------------------------

    def _fused_quantize_mx_scaled_mm_mlir(
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        bias=None,
        scale_result=None,
        out_dtype=None,
        fp8_dtype=torch.float8_e4m3fn,
    ):
        """Emit neuron::fused_quantize_mx_scaled_mm for MLIR compilation. The op
        is bias-free, so bias is added after it."""
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs, rhs, None, scale_result, out_dtype, fp8_dtype
        )
        return out + bias.to(out.dtype) if bias is not None else out

    class FusedQuantizeMXScaledMMMLIRImpl(TorchMlirOpImpl):
        """MLIR implementation for fused quantize MX scaled MM."""

        def __init__(self):
            super().__init__(
                aten_op_name="neuron::fused_quantize_mx_scaled_mm",
                torch_fn=_fused_quantize_mx_scaled_mm_mlir,
                output_params=None,
                static_argnums=(4, 5),
                static_argnames=("out_dtype", "fp8_dtype"),
            )

        @property
        def priority(self) -> int:
            return 1

        def can_handle(
            self,
            lhs: torch.Tensor,
            rhs: torch.Tensor,
            bias=None,
            scale_result=None,
            out_dtype=None,
            fp8_dtype=torch.float8_e4m3fn,
        ) -> bool:
            return (
                lhs.device.type == "neuron"
                and rhs.device.type == "neuron"
                and lhs.ndim == 2
                and rhs.ndim == 2
                and lhs.dtype in SUPPORTED_MX_INPUT_DTYPES
                and rhs.dtype in SUPPORTED_MX_INPUT_DTYPES
                and lhs.shape[1] == rhs.shape[1]
                and lhs.shape[1] % MX_BLOCK_SIZE == 0
                and fp8_dtype in SUPPORTED_MXFP8_DTYPES
            )

    class FusedQuantizeMXScaledMMOp(Operation):
        """Fused MXFP8 quantize + scaled matmul, lowered via the torch-mlir
        block_scaled_dot custom call."""

        @property
        def op_name(self) -> str:
            return "fused_quantize_mx_scaled_mm"

        def _setup_implementations(self):
            self._implementations.append(FusedQuantizeMXScaledMMMLIRImpl())

    _fused_quantize_mx_scaled_mm_op = FusedQuantizeMXScaledMMOp()

    def fused_quantize_mx_scaled_mm_overrideable_neuron(
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        bias=None,
        scale_result=None,
        out_dtype=None,
        fp8_dtype=torch.float8_e4m3fn,
    ):
        """Fused MXFP8 quantize + scaled matmul (lhs @ rhs.T), quantizing internally."""
        return _fused_quantize_mx_scaled_mm_op(
            lhs, rhs, bias, scale_result, out_dtype, fp8_dtype
        )

    @torch.library.custom_op("neuron::fused_quantize_mx_scaled_mm", mutates_args=())
    def fused_quantize_mx_scaled_mm(
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        bias: torch.Tensor | None = None,
        scale_result: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = torch.bfloat16,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> torch.Tensor:
        """Fused quantize MX scaled matrix multiplication: output = lhs @ rhs.T"""
        # Eager-only validation; under compile the body does not execute (register_fake).
        if lhs.ndim != 2 or rhs.ndim != 2:
            raise ValueError(
                f"fused_quantize_mx_scaled_mm expects 2D lhs and rhs (computes "
                f"lhs @ rhs.T), got lhs.ndim={lhs.ndim} (shape {tuple(lhs.shape)}), "
                f"rhs.ndim={rhs.ndim} (shape {tuple(rhs.shape)})."
            )
        if lhs.shape[1] != rhs.shape[1]:
            raise ValueError(
                f"fused_quantize_mx_scaled_mm contraction dims must match: lhs is "
                f"(M={lhs.shape[0]}, K={lhs.shape[1]}), rhs is (N={rhs.shape[0]}, "
                f"K={rhs.shape[1]}); computes lhs @ rhs.T."
            )
        if (
            lhs.dtype not in SUPPORTED_MX_INPUT_DTYPES
            or rhs.dtype not in SUPPORTED_MX_INPUT_DTYPES
        ):
            raise ValueError(
                f"fused_quantize_mx_scaled_mm lhs/rhs dtype must be one of "
                f"{SUPPORTED_MX_INPUT_DTYPES} (bf16/f16 high-precision inputs); got "
                f"lhs={lhs.dtype}, rhs={rhs.dtype}. fp32 is not supported and is not "
                f"downcast implicitly."
            )
        if fp8_dtype not in SUPPORTED_MXFP8_DTYPES:
            raise ValueError(
                f"fused_quantize_mx_scaled_mm fp8_dtype must be one of "
                f"{SUPPORTED_MXFP8_DTYPES} (the supported MXFP8 element dtypes), "
                f"got {fp8_dtype}."
            )

        if out_dtype is None:
            out_dtype = torch.bfloat16
        return fused_quantize_mx_scaled_mm_overrideable_neuron(
            lhs, rhs, bias, scale_result, out_dtype, fp8_dtype
        )

    @fused_quantize_mx_scaled_mm.register_fake
    def fused_quantize_mx_scaled_mm_fake(
        lhs,
        rhs,
        bias=None,
        scale_result=None,
        out_dtype=torch.bfloat16,
        fp8_dtype=torch.float8_e4m3fn,
    ):
        m = lhs.shape[0]
        n = rhs.shape[0]
        dtype = out_dtype if out_dtype is not None else torch.bfloat16
        return torch.empty((m, n), dtype=dtype, device=lhs.device)

    # DTensor sharding strategy, co-located with the op: it references
    # torch.ops.neuron.fused_quantize_mx_scaled_mm, so it must run after the
    # @custom_op above registers the op.
    @register_op_strategy(torch.ops.neuron.fused_quantize_mx_scaled_mm.default)
    def fused_quantize_mx_scaled_mm_strategy(op_schema: OpSchema) -> OpStrategy:
        """Sharding strategy for neuron::fused_quantize_mx_scaled_mm (lhs @ rhs.T,
        lhs (M, K) and rhs (N, K))."""
        mesh = op_schema.get_mesh_from_args(validate=False)
        mat1_strategy, mat2_strategy = op_schema.args_schema[:2]
        # "mk,nk->mn" because rhs is transposed (N, K), not (K, N).
        mm_strategy = gen_einsum_strategies("mk,nk->mn", mesh)

        filtered = []
        for strtg in mm_strategy.strategies:
            # gen_einsum_strategies populates input_specs for every strategy; assert
            # rather than unpack None (which would raise an opaque error).
            assert strtg.input_specs is not None
            mat1_spec, mat2_spec = strtg.input_specs
            if is_tensor_shardable(
                mat1_strategy.shape, mat1_spec
            ) and is_tensor_shardable(mat2_strategy.shape, mat2_spec):
                strtg.redistribute_cost = [
                    generate_redistribute_costs(mat1_strategy, mat1_spec),
                    generate_redistribute_costs(mat2_strategy, mat2_spec),
                ]
                filtered.append(strtg)
        mm_strategy.strategies = filtered
        return mm_strategy

    # -- neuron::fused_quantize_mx_scaled_mm compile-time bias fold -------------
    # The fused op is called directly (no aten shim), so this decomp is the only place
    # to intercept a bias under compile: fold it to a following add while the op keeps
    # bias=None. Returns NotImplemented for bias=None so the bare op stays a lowered
    # leaf (else it re-decomposes forever). Registering here -- not in torch-neuronx --
    # is what lets compile-with-bias work standalone against mainline torch-neuronx.
    def fused_quantize_mx_scaled_mm_decomp(
        lhs,
        rhs,
        bias=None,
        scale_result=None,
        out_dtype=torch.bfloat16,
        fp8_dtype=torch.float8_e4m3fn,
    ):
        if bias is None:
            return NotImplemented
        # transformFusedQuantizeMxScaledMm rejects a None out_dtype (needs a
        # constant), so resolve an explicit None to bf16 before re-emitting the op.
        if out_dtype is None:
            out_dtype = torch.bfloat16
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs, rhs, None, scale_result, out_dtype, fp8_dtype
        )
        return out + bias.to(out.dtype)

    # Idempotent: register_decomposition raises ValueError on a duplicate (it guards
    # `if op in neuron_decompositions`), so guard against re-import / re-registration.
    # Runs after the @custom_op above so .default exists.
    _fused_default = torch.ops.neuron.fused_quantize_mx_scaled_mm.default
    if _fused_default not in neuron_decompositions:
        register_decomposition([_fused_default])(fused_quantize_mx_scaled_mm_decomp)

    # -- neuron::fused_quantize_mx_scaled_mm_nki (NKI matmul_mxfp8) -------------
    # Compile-safe fused MXFP8 GEMM: the MLIR op hits a neuronx-cc bug under
    # compile (MXScaleLayout "Invalid MX fixed boundary"); the NKI matmul_mxfp8 kernel
    # does not. Registered here on import, guarded only on nki_hop availability.
    _NKI_OP_NAME = "neuron::fused_quantize_mx_scaled_mm_nki"

    # -- framework-side tuned matmul_mxfp8 tilings -----------------------------------
    # Each NKI op below takes an optional ``tuned_configs``: the path of this run's
    # tuned-config JSON ({key: entry}, nkilib's _AUTOTUNE_CACHE format), plumbed down from
    # the training config (torchtitan kernel_tuning_config.mxfp8_matmul_configs -> MXFP8Linear ->
    # mx_mm). A path, not a dict: op arguments must fit the custom-op schema. nkilib's
    # resolver loads each file once, builds the kernel's key for the call and returns a hit
    # as explicit tiling arguments; a miss returns nothing, so the kernel tiles the call
    # itself (its _AUTOTUNE_CACHE, then its heuristic). Under torch.compile this runs when
    # the op is traced, not every step.
    #   MXFP8_NKI_TUNED_CONFIGS_LOG=1  print each distinct lookup once, as
    #                                  "MXFP8_AUTOTUNE shape=MxKxN key=... hit=..."
    _TUNED_CONFIGS_LOG = os.environ.get(
        "MXFP8_NKI_TUNED_CONFIGS_LOG", "0"
    ).lower() not in ("0", "false")
    # Optional: an nkilib older than matmul_mxfp8_tuning still runs the NKI ops, untuned.
    try:
        from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_tuning import (
            resolve_matmul_mxfp8_backward_configs,
            resolve_matmul_mxfp8_configs,
        )
    except ImportError:
        resolve_matmul_mxfp8_configs = resolve_matmul_mxfp8_backward_configs = None

    def wrap_nki_with_tuned_configs(kernel, resolve_config):
        """``wrap_nki(kernel)`` whose calls take ``tuned_configs`` (a JSON path or None).

        ``resolve_config`` is the kernel's nkilib resolver: it returns the tuned tiling
        arguments for the call's inputs, or {} on a miss or with no file. None (an older
        nkilib) resolves nothing, and a ``tuned_configs`` path is then an error.
        """
        wrapped = wrap_nki(nki.jit(kernel), _frontend_cls=TracerFrontend)

        def call(*operands, tuned_configs: Optional[str] = None, **kwargs):
            config = {}
            if resolve_config is not None:
                config = resolve_config(
                    *operands,
                    overlays=[tuned_configs] if tuned_configs else [],
                    log_lookups=_TUNED_CONFIGS_LOG,
                    **kwargs,
                )
            elif tuned_configs:
                raise RuntimeError(
                    f"tuned_configs={tuned_configs!r} needs nkilib's "
                    "matmul_mxfp8_tuning, which this nkilib does not have."
                )
            return wrapped[(2,)](*operands, **kwargs, **config)

        return call

    def _resolve_nki_out_dtype(out_dtype: torch.dtype | None) -> torch.dtype:
        """Validate/resolve the fused NKI op out_dtype. None resolves to bf16 (the
        op default). Reject anything the kernel cannot emit so the fake meta and the
        real kernel agree on the output dtype -- the kernel only produces bf16/f32."""
        if out_dtype is None:
            return torch.bfloat16
        if out_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                "fused_quantize_mx_scaled_mm_nki out_dtype must be one of "
                f"(torch.bfloat16, torch.float32) or None; got {out_dtype}."
            )
        return out_dtype

    def _output_dtype_to_nl(out_dtype, nl):
        return {torch.bfloat16: nl.bfloat16, torch.float32: nl.float32}[
            _resolve_nki_out_dtype(out_dtype)
        ]

    def _fp8_dtype_to_str(fp8_dtype) -> str:
        if fp8_dtype is None:
            return "float8_e4m3fn"
        return str(fp8_dtype).replace("torch.", "")

    def register_fused_mxfp8_nki_op() -> bool:
        """Register the NKI fused op. Safe no-op off Neuron.

        Returns True after registration, False if skipped (nkilib / torch_neuronx
        nki_hop unavailable, e.g. CPU / CI).
        """
        try:
            import nki.language as nl
            from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_generic_kernel import (
                matmul_mxfp8,
            )
            from torch_neuronx.nki_hop import nki_op
        except ImportError as e:
            logger.warning(
                "fused_quantize_mx_scaled_mm_nki: nkilib / torch_neuronx nki_hop "
                "unavailable (%s); skipping NKI op registration.",
                e,
            )
            return False

        wrapped_matmul_mxfp8 = wrap_nki_with_tuned_configs(
            matmul_mxfp8, resolve_matmul_mxfp8_configs
        )

        @nki_op(_NKI_OP_NAME, mutates_args={})
        def _fused_quantize_mx_scaled_mm_nki(
            lhs: torch.Tensor,
            rhs: torch.Tensor,
            out_dtype: torch.dtype,
            fp8_dtype: torch.dtype = torch.float8_e4m3fn,
            tuned_configs: Optional[str] = None,
            quant_scheme: str = "1x32",
            disable_dma_transpose: bool = False,
        ) -> torch.Tensor:
            # lhs @ rhs.T (mk,nk->mn). Operands go in unswizzled and the kernel transposes
            # on-chip: 1x32 through the PE-swizzle loader, wrapX through the fast DMA
            # transpose. disable_dma_transpose (1x32 only; wrapX asserts in the kernel)
            # transposes via dma_copy + nc_transpose (PE) instead.
            return wrapped_matmul_mxfp8(
                lhs.to(torch.bfloat16).contiguous(),
                rhs.to(torch.bfloat16).contiguous(),
                tuned_configs=tuned_configs,
                run_with_lnc2=True,
                output_dtype=_output_dtype_to_nl(out_dtype, nl),
                float8_dtype=_fp8_dtype_to_str(fp8_dtype),
                lhs_is_swizzled=False,
                rhs_is_swizzled=False,
                quant_scheme=quant_scheme,
                fast_dma_transpose=quant_scheme == "wrapX",
                disable_dma_transpose=disable_dma_transpose,
            )

        # Explicit meta: the GEMM output is (M, N) = (lhs.shape[0], rhs.shape[0]).
        # Overrides nki_hop's swizzle-derived meta, which would be wrong.
        @torch.library.register_fake(_NKI_OP_NAME, allow_override=True)
        def _nki_fake(
            lhs,
            rhs,
            out_dtype,
            fp8_dtype=torch.float8_e4m3fn,
            tuned_configs=None,
            quant_scheme="1x32",
            disable_dma_transpose=False,
        ):
            return torch.empty(
                (lhs.shape[0], rhs.shape[0]),
                dtype=_resolve_nki_out_dtype(out_dtype),
                device=lhs.device,
            )

        # DTensor sharding strategy: required so FSDP/TP training (DTensor operands)
        # can dispatch this op. Mirrors the MLIR fused op's strategy -- lhs (M, K) @
        # rhs.T (rhs is (N, K)) -> (M, N), i.e. "mk,nk->mn". args_schema[:2] are the
        # two tensor operands (out_dtype/fp8_dtype are not).
        @register_op_strategy(torch.ops.neuron.fused_quantize_mx_scaled_mm_nki.default)
        def _nki_strategy(op_schema: OpSchema) -> OpStrategy:
            mesh = op_schema.get_mesh_from_args(validate=False)
            mat1_strategy, mat2_strategy = op_schema.args_schema[:2]
            mm_strategy = gen_einsum_strategies("mk,nk->mn", mesh)
            filtered = []
            for strtg in mm_strategy.strategies:
                assert strtg.input_specs is not None
                mat1_spec, mat2_spec = strtg.input_specs
                if is_tensor_shardable(
                    mat1_strategy.shape, mat1_spec
                ) and is_tensor_shardable(mat2_strategy.shape, mat2_spec):
                    strtg.redistribute_cost = [
                        generate_redistribute_costs(mat1_strategy, mat1_spec),
                        generate_redistribute_costs(mat2_strategy, mat2_spec),
                    ]
                    filtered.append(strtg)
            mm_strategy.strategies = filtered
            return mm_strategy

        logger.info("registered %s.", _NKI_OP_NAME)
        return True

    # -- NKI siblings for the pre-quantized path -------------------------------
    # aten::quantize_mx + aten::_scaled_mm lower through MLIR, where a pre-quantized
    # weight arriving via all-gather instead of straight from a QuantizeMX node is
    # rejected: that lowering expects _x4 packed inputs produced by QuantizeMX itself.
    # These two ops do the same work on NKI kernels, which never reach that lowering.
    #
    # They are siblings rather than a NKI backend behind the existing ops because the
    # layout is part of the op contract: aten::quantize_mx returns the logical layout
    # (data shaped like input, scale with the quantized dim / block_size), while the NKI
    # kernel returns the x4-swizzled form matmul_mxfp8 requires by default. Same
    # reason the fused op has a _nki sibling rather than a second implementation.
    #
    # logical_layout=True switches all three NKI ops to aten::quantize_mx's layout:
    # quantize_mx_nki(x, k_by_f=False) then matches quantize_mx(x, dim=-1) -- data [F, K],
    # scale [F, K/32] -- and k_by_f=True matches dim=-2 -- data [K, F], scale [K/32, F].
    # The matmuls transpose such an operand into their swizzled form on load, which costs
    # PE and copy time per load that the swizzled layout does not.
    _QUANT_NKI_OP_NAME = "neuron::quantize_mx_nki"
    _PREQUANT_MM_NKI_OP_NAME = "neuron::prequantized_mx_scaled_mm_nki"

    # e8m0 exponent-only scales, as the quantize kernel emits them.
    _MX_SCALE_DTYPE = torch.float8_e8m0fnu
    _MX_INTERLEAVE = 4
    # nkilib quantize_mxfp8_utils.MX_PARTITION_SIZE: the MX block size, and the number of K
    # rows one dense scale row covers.
    _MX_SCALE_BLOCK = 32
    # nkilib quantize_mxfp8_utils.MIN_F_FOR_LNC2: below this, LNC2 is rejected.
    _MIN_F_FOR_LNC2 = 512

    @functools.lru_cache(maxsize=None)
    def _nkilib_has_logical_layout() -> bool:
        """Whether nkilib can quantize to and load from the logical layout.

        Probed on the quantize kernel's signature: the matmul's logical-layout loader
        shipped with it, and the matmul signature did not change (an unswizzled operand
        with scales is what selects it).
        """
        import inspect

        from nkilib.experimental.quantize_mxfp8.quantize_mxfp8 import (
            quantize_block_mxfp8_kernel,
        )

        return (
            "logical_layout"
            in inspect.signature(quantize_block_mxfp8_kernel).parameters
        )

    def _require_logical(logical_layout: bool) -> None:
        if logical_layout and not _nkilib_has_logical_layout():
            raise RuntimeError(
                "logical_layout=True needs nkilib's logical-layout MXFP8 support "
                "(quantize_block_mxfp8_kernel(logical_layout=...)), which this nkilib "
                "does not have."
            )

    def _check_prequant_layout(data, scale, logical_layout: bool, k_by_f: bool) -> None:
        """Check the layout flags against a pre-quantized operand's shapes.

        The fake impls and sharding rules take the output and shard dims from the flags, so
        a flag that does not match the data would trace a wrong shape instead of raising.
        Swizzled data is ``[K/4, F*4]`` with scales ``[K/32, F]``; logical data is ``[F, K]``
        with ``[F, K/32]``, or ``[K, F]`` with ``[K/32, F]`` with ``k_by_f``.
        """
        (rows, cols), (scale_rows, scale_cols) = data.shape, scale.shape
        if not logical_layout:
            layout = "swizzled"
            ok = (
                rows * _MX_INTERLEAVE == scale_rows * _MX_SCALE_BLOCK
                and cols == scale_cols * _MX_INTERLEAVE
            )
        elif k_by_f:
            layout = "logical K-by-F"
            ok = rows == scale_rows * _MX_SCALE_BLOCK and cols == scale_cols
        else:
            layout = "logical F-by-K"
            ok = rows == scale_rows and cols == scale_cols * _MX_SCALE_BLOCK
        if not ok:
            raise ValueError(
                f"data {tuple(data.shape)} with scales {tuple(scale.shape)} is not a {layout} "
                "1x32 MXFP8 encoding; check logical_layout / rhs_k_by_f against how it was quantized."
            )

    def register_prequant_mxfp8_nki_ops() -> bool:
        """Register the pre-quantized NKI quantize/matmul pair. No-op off Neuron.

        Returns True after registration, False if skipped (nkilib / torch_neuronx
        nki_hop unavailable, e.g. CPU / CI).
        """
        try:
            import nki
            import nki.language as nl
            from nki.compiler.frontend import TracerFrontend
            from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_generic_kernel import (
                matmul_mxfp8,
            )
            from nkilib.experimental.quantize_mxfp8.quantize_mxfp8 import (
                quantize_block_mxfp8_kernel,
            )
            from torch_neuronx.nki_hop import nki_op, wrap_nki
        except ImportError as e:
            logger.warning(
                "prequantized MXFP8 NKI ops: nkilib / torch_neuronx nki_hop "
                "unavailable (%s); skipping registration.",
                e,
            )
            return False

        # nkilib's QuantScheme value, as matmul_mxfp8 spells it.
        _QUANT_SCHEME_1X32 = "1x32"

        # Only the quantize side is probed: matmul_mxfp8 has taken a quant_scheme for
        # longer than the quantize kernel has. By signature, because the kernel is
        # NKI-jitted and carries no version to read.
        import inspect

        _quantize_params = inspect.signature(quantize_block_mxfp8_kernel).parameters
        _nkilib_has_1x32 = "quant_scheme" in _quantize_params
        # K-by-F input support (src_orientation). Without it a [K, F] input is transposed to
        # [F, K] on device first, which is what callers had to do themselves before.
        _nkilib_has_k_by_f = "src_orientation" in _quantize_params
        if _nkilib_has_k_by_f:
            from nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import (
                TensorOrientation,
            )

        wrapped_quantize = wrap_nki(
            nki.jit(quantize_block_mxfp8_kernel), _frontend_cls=TracerFrontend
        )
        wrapped_matmul = wrap_nki_with_tuned_configs(
            matmul_mxfp8, resolve_matmul_mxfp8_configs
        )

        @nki_op(_QUANT_NKI_OP_NAME, mutates_args={})
        def _quantize_mx_nki(
            input: torch.Tensor,
            fp8_dtype: torch.dtype = torch.float8_e4m3fn,
            k_by_f: bool = False,
            logical_layout: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Quantize ``[F, K]`` (K = contraction dim) to packed MXFP8, 1x32 layout.

            With ``k_by_f=True`` the input is ``[K, F]`` instead -- e.g. a ``[O, I]`` weight
            quantized for the GEMM that contracts ``O`` -- and the kernel reads it as is, so no
            transposed copy of it is materialized. The result is the same either way.

            Returns ``(data [K/4, F*4], scales [K/32, F])``. The kernel returns
            (scales, data); swapped here so the pair reads like every other
            (data, scales) tuple in this file.

            Scales are dense: one row per 32 K, and a row's index depends only on its K
            position, so per-rank encodings concatenate along dim 0 into the whole-tensor
            encoding. The pre-quantized path gathers along exactly that axis.

            LNC2 splits work along F and the kernel rejects an F below
            ``_MIN_F_FOR_LNC2``, so it is enabled per call rather than unconditionally.

            With ``logical_layout=True`` the result is aten::quantize_mx's layout instead:
            data shaped like ``input`` and the scales blocked along K in place --
            ``(data [F, K], scales [F, K/32])``, or ``(data [K, F], scales [K/32, F])`` with
            ``k_by_f`` -- the same values as the swizzled result, rearranged. Pass such
            an encoding to ``prequantized_mx_scaled_mm_nki`` /
            ``prequantized_mx_linear_backward_nki`` with ``logical_layout=True`` too, which
            those ops use for their output and shard dims; nkilib itself reads the layout
            from the scale shape.
            """
            if not _nkilib_has_1x32:
                raise RuntimeError(
                    "the 1x32 MXFP8 layout needs a quant_scheme argument on nkilib's "
                    "quantize_block_mxfp8_kernel, which this nkilib does not have."
                )
            _require_logical(logical_layout)
            if k_by_f and not _nkilib_has_k_by_f:
                # Older nkilib: only [F, K] is accepted.
                input, k_by_f = input.t(), False
            orientation_kwargs = (
                {"src_orientation": TensorOrientation.K_BY_F} if k_by_f else {}
            )
            if logical_layout:
                orientation_kwargs["logical_layout"] = True
            f = input.shape[1] if k_by_f else input.shape[0]
            scales, data = wrapped_quantize[(2,)](
                input.to(torch.bfloat16).contiguous(),
                _fp8_dtype_to_str(fp8_dtype),
                run_with_lnc2=f >= _MIN_F_FOR_LNC2,
                quant_scheme=_QUANT_SCHEME_1X32,
                **orientation_kwargs,
            )
            return data, scales

        @torch.library.register_fake(_QUANT_NKI_OP_NAME, allow_override=True)
        def _quantize_mx_nki_fake(
            input, fp8_dtype=torch.float8_e4m3fn, k_by_f=False, logical_layout=False
        ):
            # Must match the kernel's dense scale layout: scales (K // 32, F), one row per
            # 32 K, against data (K // 4, F * 4). Getting this wrong does not raise -- the
            # traced graph just disagrees with what the kernel writes, and the result is
            # NaN.
            k, f = input.shape if k_by_f else input.shape[::-1]
            if logical_layout:
                # Data keeps the input shape; the scales divide its K dim by 32.
                scale_shape = (
                    (k // _MX_SCALE_BLOCK, f) if k_by_f else (f, k // _MX_SCALE_BLOCK)
                )
                return (
                    torch.empty(
                        tuple(input.shape), dtype=fp8_dtype, device=input.device
                    ),
                    torch.empty(
                        scale_shape, dtype=_MX_SCALE_DTYPE, device=input.device
                    ),
                )
            return (
                torch.empty(
                    (k // _MX_INTERLEAVE, f * _MX_INTERLEAVE),
                    dtype=fp8_dtype,
                    device=input.device,
                ),
                torch.empty(
                    (k // _MX_SCALE_BLOCK, f),
                    dtype=_MX_SCALE_DTYPE,
                    device=input.device,
                ),
            )

        @nki_op(_PREQUANT_MM_NKI_OP_NAME, mutates_args={})
        def _prequantized_mx_scaled_mm_nki(
            lhs: torch.Tensor,
            rhs_data: torch.Tensor,
            rhs_scale: torch.Tensor,
            out_dtype: torch.dtype,
            fp8_dtype: torch.dtype = torch.float8_e4m3fn,
            tuned_configs: Optional[str] = None,
            logical_layout: bool = False,
            rhs_k_by_f: bool = False,
        ) -> torch.Tensor:
            """``lhs @ rhs.T`` (mk,nk->mn) with rhs already quantized in the 1x32 layout.

            ``lhs`` is bf16 ``[M, K]``, quantized inside the kernel. rhs arrives as
            ``data [K/4, N*4]`` plus dense ``scales [K/32, N]``, what ``quantize_mx_nki``
            produces for a ``[N, K]`` weight.

            No host swizzle: the kernel's PE loader interleaves the lhs on-chip, so the
            lhs goes in as ``[M, K]`` untransposed. It carries an F % 512 requirement on
            the token axis, which the kernel asserts itself.

            Encodings go in as ``rhs`` + ``rhs_scales=``, NOT a ``(data, scales)`` tuple:
            ``TensorDescriptor`` holds them as separate fields and dereferences
            ``data.shape``, so a tuple raises ``'tuple' object has no attribute 'shape'``.
            The kernel docstring's tuple example does not match its code.

            ``use_scale_packing`` is False: it now only controls SBUF packing, and HBM
            scales are always dense, which ``TensorDescriptor`` asserts.

            ``logical_layout=True``: rhs is ``quantize_mx_nki(..., logical_layout=True)``
            output instead -- ``data [N, K]``, ``scales [N, K/32]``, or with ``rhs_k_by_f``
            ``data [K, N]``, ``scales [K/32, N]`` (e.g. a ``[O, I]`` weight blocked along
            ``O`` for the GEMM contracting ``O``). ``rhs_k_by_f`` is ignored when swizzled:
            swizzled data always leads with K. nkilib reads the layout from the scale
            shape; ``logical_layout`` and ``rhs_k_by_f`` give the fake impl and the
            sharding rule the output and shard dims.
            """
            _require_logical(logical_layout)
            _check_prequant_layout(rhs_data, rhs_scale, logical_layout, rhs_k_by_f)
            return wrapped_matmul(
                lhs.to(torch.bfloat16).contiguous(),
                rhs_data,
                tuned_configs=tuned_configs,
                run_with_lnc2=True,
                output_dtype=_output_dtype_to_nl(out_dtype, nl),
                float8_dtype=_fp8_dtype_to_str(fp8_dtype),
                rhs_scales=rhs_scale,
                use_scale_packing=False,
                quant_scheme=_QUANT_SCHEME_1X32,
                lhs_is_swizzled=False,
                load_with_PE_swizzle=True,
            )

        def _rhs_n_dim(logical_layout: bool, rhs_k_by_f: bool) -> int:
            """The dim of both rhs encodings that holds N (the other holds K)."""
            return 0 if logical_layout and not rhs_k_by_f else 1

        @torch.library.register_fake(_PREQUANT_MM_NKI_OP_NAME, allow_override=True)
        def _prequant_mm_nki_fake(
            lhs,
            rhs_data,
            rhs_scale,
            out_dtype,
            fp8_dtype=torch.float8_e4m3fn,
            tuned_configs=None,
            logical_layout=False,
            rhs_k_by_f=False,
        ):
            _check_prequant_layout(rhs_data, rhs_scale, logical_layout, rhs_k_by_f)
            # Swizzled rhs_scale is [K/32, N], so N is its dim 1; lhs is [M, K].
            return torch.empty(
                (lhs.shape[0], rhs_scale.shape[_rhs_n_dim(logical_layout, rhs_k_by_f)]),
                dtype=_resolve_nki_out_dtype(out_dtype),
                device=lhs.device,
            )

        # DTensor strategies, in the same form as the torchao triton_to_mxfp8_dim1 rule:
        # (output_placements, input_placements), one input entry per arg (None for
        # non-tensors). Both encodings come back transposed relative to the input --
        # input [F, K] -> data [K/4, F*4], scales [K/32, F] -- so the shard dim flips.
        @register_sharding(torch.ops.neuron.quantize_mx_nki.default)
        def _quantize_mx_nki_sharding(
            input, fp8_dtype=torch.float8_e4m3fn, k_by_f=False, logical_layout=False
        ):
            # Input dims of F and K: [F, K] by default, [K, F] with k_by_f.
            f_dim, k_dim = (1, 0) if k_by_f else (0, 1)
            non_tensor = [None, None, None]
            # Swizzled outputs lead with K, so F lands on dim 1 and K on dim 0. Logical
            # outputs keep the input's dims.
            out_f, out_k = (f_dim, k_dim) if logical_layout else (1, 0)
            replicate = ([Replicate(), Replicate()], [Replicate()] + non_tensor)
            # Shard F: F is the free axis, blocks never cross it.
            shard_f = ([Shard(out_f), Shard(out_f)], [Shard(f_dim)] + non_tensor)
            # Shard K: only sound when each shard holds whole 32-element blocks (and, swizzled,
            # a multiple of 4 of them, since K maps to swizzled dim 0 as K/4). mx_prequant's
            # _check_shard enforces that before quantizing.
            shard_k = ([Shard(out_k), Shard(out_k)], [Shard(k_dim)] + non_tensor)
            return [replicate, shard_f, shard_k]

        @register_sharding(torch.ops.neuron.prequantized_mx_scaled_mm_nki.default)
        def _prequant_mm_nki_sharding(
            lhs,
            rhs_data,
            rhs_scale,
            out_dtype,
            fp8_dtype=torch.float8_e4m3fn,
            tuned_configs=None,
            logical_layout=False,
            rhs_k_by_f=False,
        ):
            # The packed rhs still carries both logical axes, so the full mk,nk->mn set
            # is expressible -- N is dim 1 of both encodings (data [K/4, N*4], scales
            # [K/32, N]) and K is dim 0 of both. Offering only m-sharding forces the
            # output to Replicate, which then collides with the TP activation layout
            # downstream (SimpleFSDPRMSNorm expecting Shard(dim=2)).
            # out_dtype, fp8_dtype, tuned_configs, logical_layout, rhs_k_by_f
            non_tensor = [None, None, None, None, None]
            # Logical F-by-K rhs ([N, K], [N, K/32]) holds N on dim 0 and K on dim 1; every
            # other layout the reverse.
            rhs_n = _rhs_n_dim(logical_layout, rhs_k_by_f)
            rhs_k = 1 - rhs_n
            replicate = (
                [Replicate()],
                [Replicate(), Replicate(), Replicate()] + non_tensor,
            )
            # shard M: rows of the activation
            shard_m = (
                [Shard(0)],
                [Shard(0), Replicate(), Replicate()] + non_tensor,
            )
            # shard N: colwise TP weight -> output sharded on its last dim
            shard_n = (
                [Shard(1)],
                [Replicate(), Shard(rhs_n), Shard(rhs_n)] + non_tensor,
            )
            # shard K: rowwise TP weight -> contraction is split, output is Partial.
            #
            # Slicing a *packed* encoding along dim 0 IS a valid K split, which is not
            # obvious: the packed row axis is tile-major (row tile*128 + p, slot j holds
            # K = tile*512 + j*128 + p), so rows [tile*128, (tile+1)*128) cover exactly
            # K [tile*512, (tile+1)*512). The stride-128 interleave is within a tile, not
            # across them, so any 128-row boundary is a 512-element K boundary -- true for
            # every TP degree here given MIN_K = 512 in mx_prequant. Under 1x32 the packed
            # row axis is K-consecutive instead, so a row split is a K split outright, and
            # a logical-layout K split is one along K itself.
            #
            # Do not remove this entry. Without it a rowwise encoding arriving Shard(0)
            # must redistribute to Replicate, and that fp8 collective fails compilation
            # on a dtype mismatch (legacy float8e4 vs OCP float8_e4m3fn_x4) besides
            # being a known-corrupting path.
            shard_k = (
                [Partial()],
                [Shard(1), Shard(rhs_k), Shard(rhs_k)] + non_tensor,
            )
            return [replicate, shard_m, shard_n, shard_k]

        logger.info(
            "registered %s and %s.", _QUANT_NKI_OP_NAME, _PREQUANT_MM_NKI_OP_NAME
        )
        return True

    # -- neuron::fused_quantize_mx_linear_backward_nki (NKI matmul_mxfp8_backward) --
    # Both backward GEMMs of a linear layer in one NKI kernel. Unlike two calls to the
    # fused forward op, the operands go in natural layout -- dY [M, N], W [N, K],
    # X [M, K] -- and the kernel handles the K-by-F orientation of W (dX) and of dY/X
    # (dW) on-chip, so no host transposes of W, dY or X are materialized. Takes the same
    # quant_scheme / disable_dma_transpose args as the forward op.
    _BWD_NKI_OP_NAME = "neuron::fused_quantize_mx_linear_backward_nki"
    _PREQUANT_BWD_NKI_OP_NAME = "neuron::prequantized_mx_linear_backward_nki"

    def register_fused_mxfp8_backward_nki_op() -> bool:
        """Register the NKI fused linear-backward op. Safe no-op off Neuron.

        Returns True after registration, False if skipped (nkilib backward kernel /
        torch_neuronx nki_hop unavailable, e.g. CPU / CI).
        """
        try:
            import nki.language as nl
            from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_generic_backward_kernel import (
                matmul_mxfp8_backward,
            )
            from torch_neuronx.nki_hop import nki_op
        except ImportError as e:
            logger.warning(
                "fused_quantize_mx_linear_backward_nki: nkilib backward kernel / "
                "torch_neuronx nki_hop unavailable (%s); skipping registration.",
                e,
            )
            return False

        wrapped_backward = wrap_nki_with_tuned_configs(
            matmul_mxfp8_backward, resolve_matmul_mxfp8_backward_configs
        )

        @nki_op(_BWD_NKI_OP_NAME, mutates_args={})
        def _fused_quantize_mx_linear_backward_nki(
            grad_output: torch.Tensor,
            weight: torch.Tensor,
            input: torch.Tensor,
            out_dtype: torch.dtype,
            fp8_dtype: torch.dtype = torch.float8_e4m3fn,
            tuned_configs: Optional[str] = None,
            quant_scheme: str = "1x32",
            disable_dma_transpose: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # grad_input = grad_output @ weight, grad_weight = grad_output.T @ input.
            return wrapped_backward(
                grad_output.to(torch.bfloat16).contiguous(),
                weight.to(torch.bfloat16).contiguous(),
                input.to(torch.bfloat16).contiguous(),
                tuned_configs=tuned_configs,
                float8_dtype=_fp8_dtype_to_str(fp8_dtype),
                output_dtype=_output_dtype_to_nl(out_dtype, nl),
                run_with_lnc2=True,
                # None = per-phase auto shard axis (larger of M/N), as the forward op
                # gets by not passing it; the kernel's own default forces RHS.
                lnc_2_shard_rhs=None,
                quant_scheme=quant_scheme,
                # wrapX: the fast DGT for the F-by-K dY load in the dX phase.
                fast_dma_transpose=quant_scheme == "wrapX",
                disable_dma_transpose=disable_dma_transpose,
            )

        @torch.library.register_fake(_BWD_NKI_OP_NAME, allow_override=True)
        def _bwd_nki_fake(
            grad_output,
            weight,
            input,
            out_dtype,
            fp8_dtype=torch.float8_e4m3fn,
            tuned_configs=None,
            quant_scheme="1x32",
            disable_dma_transpose=False,
        ):
            dtype = _resolve_nki_out_dtype(out_dtype)
            return (
                torch.empty(
                    (grad_output.shape[0], weight.shape[1]),
                    dtype=dtype,
                    device=grad_output.device,
                ),
                torch.empty(
                    (grad_output.shape[1], input.shape[1]),
                    dtype=dtype,
                    device=grad_output.device,
                ),
            )

        # DTensor sharding strategy, derived like the forward ops' (gen_einsum_strategies
        # filtered by is_tensor_shardable). The op is two einsums over one index space,
        # dY [m, n], W [n, k], X [m, k]:
        #   dX = "mn,nk->mk" (dY, W)    dW = "mn,mk->nk" (dY, X)
        # so take the strategies of each and keep every pair that agrees on dY's
        # placement; a kept pair is one strategy (dY, W, X) -> (dX, dW).
        # args_schema[:3] are the tensor operands (out_dtype/fp8_dtype are not).
        @register_op_strategy(
            torch.ops.neuron.fused_quantize_mx_linear_backward_nki.default
        )
        def _bwd_nki_strategy(op_schema: OpSchema) -> OpStrategy:
            mesh = op_schema.get_mesh_from_args(validate=False)
            dy_strategy, w_strategy, x_strategy = op_schema.args_schema[:3]
            dx_strategies = gen_einsum_strategies("mn,nk->mk", mesh).strategies
            dw_strategies = gen_einsum_strategies("mn,mk->nk", mesh).strategies
            strategies = []
            for dx in dx_strategies:
                assert dx.input_specs is not None
                dy_spec, w_spec = dx.input_specs
                for dw in dw_strategies:
                    assert dw.input_specs is not None
                    dw_dy_spec, x_spec = dw.input_specs
                    if dw_dy_spec.placements != dy_spec.placements:
                        continue
                    if not (
                        is_tensor_shardable(dy_strategy.shape, dy_spec)
                        and is_tensor_shardable(w_strategy.shape, w_spec)
                        and is_tensor_shardable(x_strategy.shape, x_spec)
                    ):
                        continue
                    strategies.append(
                        OpSpec(
                            output_specs=(dx.output_spec, dw.output_spec),
                            input_specs=(dy_spec, w_spec, x_spec),
                            redistribute_cost=[
                                generate_redistribute_costs(dy_strategy, dy_spec),
                                generate_redistribute_costs(w_strategy, w_spec),
                                generate_redistribute_costs(x_strategy, x_spec),
                            ],
                        )
                    )
            return OpStrategy(strategies)

        # The fused linear backward for the pre-quantized weight path: the same
        # matmul_mxfp8_backward kernel, but W arrives as its 1x32 dgrad encoding (what
        # quantize_mx_nki produces for W.t()) instead of bf16. dY and X still go in natural
        # layout, so dW = dY.T @ X loads both K-by-F on-chip and neither is transposed on the
        # host -- the transposes the two-op prequant backward pays for.
        @nki_op(_PREQUANT_BWD_NKI_OP_NAME, mutates_args={})
        def _prequantized_mx_linear_backward_nki(
            grad_output: torch.Tensor,
            weight_data: torch.Tensor,
            weight_scale: torch.Tensor,
            input: torch.Tensor,
            out_dtype: torch.dtype,
            fp8_dtype: torch.dtype = torch.float8_e4m3fn,
            tuned_configs: Optional[str] = None,
            logical_layout: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """``(dY @ W, dY.T @ X)`` with W given as its 1x32 dgrad encoding.

            ``grad_output`` is bf16 ``[M, N]`` and ``input`` bf16 ``[M, K]``, both
            quantized inside the kernel. ``weight_data [N/4, K*4]`` and dense
            ``weight_scale [N/32, K]`` are ``quantize_mx_nki(W.t())`` for a ``[N, K]``
            weight: blocked along N, the dX contraction.

            Plain local tensors only (no DTensor sharding rule): the one caller,
            torchtitan's ``_PrequantMM``, runs it inside an autograd.Function on local
            shards. Like the other pre-quantized ops it takes no
            ``disable_dma_transpose``, so the whole prequant path keys the same
            DMA-transpose cache entries.

            ``logical_layout=True``: the encoding is
            ``quantize_mx_nki(W, k_by_f=True, logical_layout=True)`` -- ``data [N, K]``
            (W's own shape), ``scales [N/32, K]``; nkilib reads the layout from the scale
            shape.
            """
            _require_logical(logical_layout)
            _check_prequant_layout(weight_data, weight_scale, logical_layout, True)
            return wrapped_backward(
                grad_output.to(torch.bfloat16).contiguous(),
                weight_data,
                input.to(torch.bfloat16).contiguous(),
                tuned_configs=tuned_configs,
                float8_dtype=_fp8_dtype_to_str(fp8_dtype),
                output_dtype=_output_dtype_to_nl(out_dtype, nl),
                run_with_lnc2=True,
                # None = per-phase auto shard axis, as in the bf16 fused backward op.
                lnc_2_shard_rhs=None,
                weight_scales=weight_scale,
                weights_is_swizzled=not logical_layout,
                use_scale_packing=False,
                quant_scheme="1x32",
            )

        @torch.library.register_fake(_PREQUANT_BWD_NKI_OP_NAME, allow_override=True)
        def _prequant_bwd_nki_fake(
            grad_output,
            weight_data,
            weight_scale,
            input,
            out_dtype,
            fp8_dtype=torch.float8_e4m3fn,
            tuned_configs=None,
            logical_layout=False,
        ):
            _check_prequant_layout(weight_data, weight_scale, logical_layout, True)
            # weight_scale is [N/32, K] in both layouts, so K is its dim 1.
            dtype = _resolve_nki_out_dtype(out_dtype)
            return (
                torch.empty(
                    (grad_output.shape[0], weight_scale.shape[1]),
                    dtype=dtype,
                    device=grad_output.device,
                ),
                torch.empty(
                    (grad_output.shape[1], input.shape[1]),
                    dtype=dtype,
                    device=grad_output.device,
                ),
            )

        logger.info("registered %s and %s.", _BWD_NKI_OP_NAME, _PREQUANT_BWD_NKI_OP_NAME)
        return True

    # Register on import so importing torchao kernels registers the NKI op.
    register_fused_mxfp8_nki_op()
    register_prequant_mxfp8_nki_ops()
    register_fused_mxfp8_backward_nki_op()
