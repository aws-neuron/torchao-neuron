# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
MX format matrix multiplication utilities for training.
"""

from typing import Any, Optional

import torch
from torch import nn

from torchao.prototype.mx_formats.config import (
    MXFP8Dim0CastKernelChoice,
    MXFP8Dim1CastKernelChoice,
    ScaleCalculationMode,
    mxfp8_auto_cast_kernel_choices,
)
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.neuron_mxfp8 import (
    fused_mx_linear_backward,
    lower_fused_quantize_mx_scaled_mm,
    resolve_backend_options,
)
from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference


# convenience wrapper
def _to_mxfp8_then_scaled_mm(
    input_hp: torch.Tensor,
    weight_hp: torch.Tensor,
    kernel_preference: KernelPreference,
    scale_calculation_mode: ScaleCalculationMode,
    wgrad_with_hp: bool = False,
    nki_tuned_configs: Optional[str] = None,
) -> torch.Tensor:
    """
    Performs a matrix multiplication with MXFP8 quantization on both forward and backward passes.

    This function wraps the `mx_mm` autograd function to provide differentiable MXFP8
    matrix multiplication. It dynamically quantizes activations, weights, and gradients
    to MXFP8 format for each matmul operation:

    - Forward: input @ weight_t = output (both quantized to MXFP8)
    - Backward: grad_output @ weight = grad_input (both quantized to MXFP8)
    - Backward: input_t @ grad_output = grad_weight (quantized to MXFP8 unless wgrad_with_hp=True)

    Args:
        input_hp: High precision input tensor of shape [..., in_features]
        weight_hp: High precision weight tensor of shape [out_features, in_features]
        kernel_preference: Whether to use AUTO (best kernel for each operation) or EMULATED mode
        scale_calculation_mode: Scale calculation method (RCEIL or FLOOR) for MXFP8 quantization
        wgrad_with_hp: If True, compute grad_weight in high precision instead of MXFP8. Default: False
        nki_tuned_configs: Path of a tuned matmul_mxfp8 config JSON for the Neuron NKI ops
            (produced by NKI kernel config tuning). Default: None

    Returns:
        Output tensor of shape [..., out_features] in high precision

    Note:
        Forward and backward grad_input are always computed using MXFP8 with block_size=32
        and element_dtype=float8_e4m3fn. Backward grad_weight uses MXFP8 by default, but can
        optionally use high precision when wgrad_with_hp=True for improved accuracy.
        The Triton kernel is used for dim0 quantization and CUDA kernel for dim1 quantization.
    """
    in_elem_dtype = torch.float8_e4m3fn
    w_elem_dtype = torch.float8_e4m3fn
    grad_elem_dtype = torch.float8_e4m3fn
    block_size = 32
    if kernel_preference == KernelPreference.NEURON:
        # The fused Neuron op quantizes internally, so mx_mm does not use these.
        mxfp8_dim0_cast_kernel_choice = MXFP8Dim0CastKernelChoice.NEURON_MLIR
        mxfp8_dim1_cast_kernel_choice = MXFP8Dim1CastKernelChoice.NEURON_MLIR
    else:
        # AUTO: take the cast kernels the device registered. Hardcoding triton/cuda
        # here made AUTO unrunnable on any other backend -- on Neuron the triton
        # entry points are stubs that raise AssertionError("needs triton").
        mxfp8_dim0_cast_kernel_choice, mxfp8_dim1_cast_kernel_choice = (
            mxfp8_auto_cast_kernel_choices(input_hp.device)
        )

    return mx_mm.apply(
        input_hp,
        weight_hp,
        in_elem_dtype,
        w_elem_dtype,
        grad_elem_dtype,
        block_size,
        kernel_preference,
        mxfp8_dim0_cast_kernel_choice,
        mxfp8_dim1_cast_kernel_choice,
        scale_calculation_mode,
        wgrad_with_hp,
        nki_tuned_configs,
    )


@torch._dynamo.allow_in_graph
class mx_mm(torch.autograd.Function):
    # There are three gemms in a forward + backward of a Linear layer:
    #
    # 1.       input @ weight_t    = output     (forward pass)
    # 2. grad_output @ weight      = grad_input (backward pass)
    # 3.     input_t @ grad_output = grad_weight (backward pass)
    #
    # input, weight and grad_output can have each their own MX element dtype.

    @staticmethod
    def forward(
        ctx,
        input_hp: torch.Tensor,
        weight_hp: torch.Tensor,
        in_elem_dtype: Any,
        w_elem_dtype: Any,
        grad_elem_dtype: Any,
        block_size: int,
        kernel_preference: KernelPreference,
        mxfp8_dim0_cast_kernel_choice: MXFP8Dim0CastKernelChoice,
        mxfp8_dim1_cast_kernel_choice: MXFP8Dim1CastKernelChoice,
        scale_calculation_mode: ScaleCalculationMode,
        wgrad_with_hp: bool,
        nki_tuned_configs: Optional[str] = None,
    ):
        ctx.save_for_backward(input_hp, weight_hp)
        ctx.nki_tuned_configs = nki_tuned_configs
        ctx.in_elem_dtype = in_elem_dtype
        ctx.w_elem_dtype = w_elem_dtype
        ctx.grad_elem_dtype = grad_elem_dtype
        ctx.block_size = block_size
        ctx.kernel_preference = kernel_preference
        ctx.wgrad_with_hp = wgrad_with_hp
        ctx.mxfp8_dim0_cast_kernel_choice = mxfp8_dim0_cast_kernel_choice
        ctx.mxfp8_dim1_cast_kernel_choice = mxfp8_dim1_cast_kernel_choice
        ctx.scale_calculation_mode = scale_calculation_mode

        # input @ weight_t = output
        input_orig_shape = input_hp.shape
        input_hp_r = input_hp.reshape(-1, input_orig_shape[-1])

        if kernel_preference == KernelPreference.NEURON:
            # Fused quantize + scaled_mm with the default NeuronMXFP8BackendOptions.
            use_nki, quant_scheme, disable_dma_transpose, tuned_configs, _ = (
                resolve_backend_options(None, nki_tuned_configs)
            )
            output = lower_fused_quantize_mx_scaled_mm(
                input_hp_r,
                weight_hp,
                use_nki,
                input_hp.dtype,
                tuned_configs,
                quant_scheme,
                disable_dma_transpose,
            )
            output = output.reshape(*input_orig_shape[:-1], output.shape[-1])
            return output

        input_mx_r_dim0 = MXTensor.to_mx(
            input_hp_r,
            in_elem_dtype,
            block_size,
            scale_calculation_mode,
            kernel_preference,
            mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
        )
        weight_mx_dim0 = MXTensor.to_mx(
            weight_hp,
            w_elem_dtype,
            block_size,
            scale_calculation_mode,
            kernel_preference,
            mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
        )
        output = torch.mm(input_mx_r_dim0, weight_mx_dim0.t())
        output = output.reshape(*input_orig_shape[:-1], output.shape[-1])

        return output

    @staticmethod
    def backward(ctx, grad_output_hp: torch.Tensor):
        input_hp, weight_hp = ctx.saved_tensors
        in_elem_dtype = ctx.in_elem_dtype
        w_elem_dtype = ctx.w_elem_dtype
        grad_elem_dtype = ctx.grad_elem_dtype
        block_size = ctx.block_size
        kernel_preference = ctx.kernel_preference
        mxfp8_dim0_cast_kernel_choice = ctx.mxfp8_dim0_cast_kernel_choice
        mxfp8_dim1_cast_kernel_choice = ctx.mxfp8_dim1_cast_kernel_choice
        scale_calculation_mode = ctx.scale_calculation_mode
        wgrad_with_hp = ctx.wgrad_with_hp
        nki_tuned_configs = ctx.nki_tuned_configs

        # grad_output may be non-contiguous (e.g. produced by a transposed or
        # otherwise strided downstream op). Both the dim0 cast (MXTensor.to_mx /
        # triton_to_mxfp8_dim0) and the dim1 cast kernels assert a contiguous
        # input, so normalize here. This is a no-op when grad_output is already
        # contiguous.
        grad_output_hp = grad_output_hp.contiguous()
        grad_output_orig_shape = grad_output_hp.shape
        grad_output_hp_r = grad_output_hp.reshape(-1, grad_output_orig_shape[-1])

        input_hp_orig_shape = input_hp.shape
        input_hp_r = input_hp.reshape(-1, input_hp_orig_shape[-1])

        if kernel_preference == KernelPreference.NEURON:
            backend_args = resolve_backend_options(None, nki_tuned_configs)
            if wgrad_with_hp:
                # grad_weight in high precision; grad_input through the fused
                # forward op.
                use_nki, quant_scheme, disable_dma_transpose, tuned_configs, _ = (
                    backend_args
                )
                grad_input = lower_fused_quantize_mx_scaled_mm(
                    grad_output_hp_r,
                    weight_hp.t().contiguous(),
                    use_nki,
                    grad_output_hp_r.dtype,
                    tuned_configs,
                    quant_scheme,
                    disable_dma_transpose,
                )
                grad_weight = torch.mm(grad_output_hp_r.t(), input_hp_r)
            else:
                grad_input, grad_weight = fused_mx_linear_backward(
                    grad_output_hp_r, weight_hp, input_hp_r, *backend_args
                )
            grad_input = grad_input.reshape(
                *grad_output_orig_shape[:-1], grad_input.shape[-1]
            )
            return (grad_input, grad_weight) + (None,) * 10

        # grad_output @ weight = grad_input
        grad_output_mx_dim0 = MXTensor.to_mx(
            grad_output_hp_r,
            grad_elem_dtype,
            block_size,
            scale_calculation_mode,
            kernel_preference,
            mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
        )

        if (
            kernel_preference == KernelPreference.EMULATED
            or mxfp8_dim1_cast_kernel_choice == MXFP8Dim1CastKernelChoice.TORCH
        ):
            weight_hp_t_c = weight_hp.t().contiguous()
            weight_mx_dim1 = MXTensor.to_mx(
                weight_hp_t_c,
                w_elem_dtype,
                block_size,
                kernel_preference=kernel_preference,
                scaling_mode=scale_calculation_mode,
                mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
            )
        else:
            weight_mx_dim1 = _to_mxfp8_dim1_kernel_wrapper(
                weight_hp,
                block_size,
                w_elem_dtype,
                weight_hp.dtype,
                kernel_preference,
                mxfp8_dim1_cast_kernel_choice,
                scale_calculation_mode,
            )

        grad_input = torch.mm(grad_output_mx_dim0, weight_mx_dim1.t())
        grad_input = grad_input.reshape(
            *grad_output_orig_shape[:-1], grad_input.shape[-1]
        )

        # input_t @ grad_output = grad_weight
        if wgrad_with_hp:
            # Compute grad_weight in high precision if wgrad_with_hp is True
            grad_weight = torch.mm(grad_output_hp_r.t(), input_hp_r)
        else:
            # input_t @ grad_output = grad_weight
            if mxfp8_dim1_cast_kernel_choice != MXFP8Dim1CastKernelChoice.TORCH:
                grad_output_mx_dim1 = _to_mxfp8_dim1_kernel_wrapper(
                    grad_output_hp_r,
                    block_size,
                    grad_elem_dtype,
                    grad_output_hp_r.dtype,
                    kernel_preference,
                    mxfp8_dim1_cast_kernel_choice,
                    scale_calculation_mode,
                )
            else:
                grad_output_mx_dim1 = MXTensor.to_mx(
                    grad_output_hp_r.t().contiguous(),
                    grad_elem_dtype,
                    block_size,
                    kernel_preference=kernel_preference,
                    scaling_mode=scale_calculation_mode,
                    mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
                )

            if mxfp8_dim1_cast_kernel_choice != MXFP8Dim1CastKernelChoice.TORCH:
                input_t_mx_dim0_tmp = _to_mxfp8_dim1_kernel_wrapper(
                    input_hp_r,
                    block_size,
                    in_elem_dtype,
                    input_hp_r.dtype,
                    kernel_preference,
                    mxfp8_dim1_cast_kernel_choice,
                    scale_calculation_mode,
                )
                input_t_mx_dim0 = input_t_mx_dim0_tmp.t()
            else:
                input_t_mx_dim0_tmp = MXTensor.to_mx(
                    input_hp_r.t().contiguous(),
                    in_elem_dtype,
                    block_size,
                    kernel_preference=kernel_preference,
                    scaling_mode=scale_calculation_mode,
                    mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
                )
                input_t_mx_dim0 = input_t_mx_dim0_tmp.t()
            grad_weight = torch.mm(grad_output_mx_dim1, input_t_mx_dim0)

        return (
            grad_input,
            grad_weight,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class MXFP8Linear(nn.Linear):
    """
    A linear layer that performs dynamic MXFP8 quantization on inputs to GEMMs in both the forward and backward passes.
    """

    def __init__(
        self,
        *args,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        scale_calculation_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        wgrad_with_hp: bool = False,
        nki_tuned_configs: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            kernel_preference: AUTO (best sm100 kernel for each operation), EMULATED (torch native code with MXFP8 emulation), or NEURON (AWS Trainium fused quantize+scaled_mm custom op). Default: AUTO
            scale_calculation_mode: Scale calculation method (RCEIL or FLOOR) for MXFP8 scale factor calculation. Default: RCEIL
            wgrad_with_hp: If True, compute grad_weight in high precision instead of MXFP8. Default: False
            nki_tuned_configs: Path of a tuned matmul_mxfp8 config JSON for the Neuron NKI ops
                (produced by NKI kernel config tuning). Default: None
        """
        super().__init__(*args, **kwargs)
        self.kernel_preference = kernel_preference
        self.scale_calculation_mode = scale_calculation_mode
        self.wgrad_with_hp = wgrad_with_hp
        self.nki_tuned_configs = nki_tuned_configs

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = _to_mxfp8_then_scaled_mm(
            input,
            self.weight,
            kernel_preference=self.kernel_preference,
            scale_calculation_mode=self.scale_calculation_mode,
            wgrad_with_hp=self.wgrad_with_hp,
            nki_tuned_configs=self.nki_tuned_configs,
        )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output
