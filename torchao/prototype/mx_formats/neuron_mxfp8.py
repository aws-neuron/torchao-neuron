# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron fused MXFP8 linear: option schema + fused-op dispatch + autograd Function.

``neuron_fused_mx_linear`` runs the fused ``neuron::`` op (quantize + scaled matmul) through
the ``_NeuronFusedMXFP8Linear`` autograd Function. The kernel is chosen by
``NeuronMXFP8BackendOptions`` resolved to scalar op args (``resolve_backend_options``) and
passed from a module forward -- torchtitan_neuron ``NeuronMXFP8FusedLinear``. A module swap
(not a weight-subclass ``__torch_function__``) because the graph-trainer ``torch.compile``
trace captures only the former; scalar args (not the dataclass) so the selection threads
through compile. ``MXFP8Linear(kernel_preference=NEURON)`` uses the same helpers with the
default options.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

_FP8 = torch.float8_e4m3fn


# --------------------------------------------------------------------------------------
# Neuron option schema (the knobs a user sets for the fused path).
# --------------------------------------------------------------------------------------
class NeuronLowering(Enum):
    MLIR = "mlir"  # block_scaled_dot (torch-mlir / graph compiler)
    NKI = "nki"  # nki_hop -> matmul_mxfp8 NKI kernel


class QuantScheme(Enum):
    # matmul_mxfp8's quant_scheme strings, passed to the NKI ops as-is. wrapX always
    # uses the fast DMA transpose.
    ONE_X32 = "1x32"
    WRAPX = "wrapX"


@dataclass(unsafe_hash=True)
class NkiKernelOptions:
    quant_scheme: QuantScheme = QuantScheme.ONE_X32
    disable_dma_transpose: bool = False
    """Transpose K-by-F via dma_copy + nc_transpose (PE) instead of a DMA transpose.
    1x32 only."""
    fused_backward: bool = False
    """Opt-in: dX and dW in one fused dual-GEMM NKI op, vs two GEMMs from the forward
    op. Requires K % 128 == 0."""
    logical_layout: bool = False
    """Pre-quantized weight encodings in the logical layout (``aten::quantize_mx``'s:
    data shaped like the weight) rather than nkilib's swizzled one. Costs the matmuls a
    conversion per loaded block. Read by the pre-quantized weight path; 1x32 only."""

    def __post_init__(self):
        if self.disable_dma_transpose and self.quant_scheme is QuantScheme.WRAPX:
            raise ValueError(
                "disable_dma_transpose=True is 1x32 only; wrapX always uses the fast "
                "DMA transpose."
            )
        if self.logical_layout and self.quant_scheme is QuantScheme.WRAPX:
            raise ValueError("logical_layout=True is 1x32 only.")


@dataclass(unsafe_hash=True)
class NeuronMXFP8BackendOptions:
    """Kernel options for the Neuron fused MXFP8 linear, set on the converter config and
    resolved to scalar op args by ``resolve_backend_options``."""

    lowering: NeuronLowering = NeuronLowering.NKI
    nki: NkiKernelOptions = field(default_factory=NkiKernelOptions)


# Checkpoint round-trip needs every nested custom type on the safe-globals allowlist.
try:
    torch.serialization.add_safe_globals(
        [NeuronMXFP8BackendOptions, NkiKernelOptions, NeuronLowering, QuantScheme]
    )
except Exception:
    pass


def resolve_backend_options(
    opts: Optional[NeuronMXFP8BackendOptions], tuned_configs: Optional[str] = None
):
    """``(use_nki, quant_scheme, disable_dma_transpose, tuned_configs, use_fused_bwd)``,
    the scalar args of ``_NeuronFusedMXFP8Linear``. ``None`` is the default options (NKI,
    1x32, two-GEMM backward). ``tuned_configs`` is a tuned matmul_mxfp8 config JSON path for
    the NKI ops; the MLIR op ignores it."""
    if opts is None:
        opts = NeuronMXFP8BackendOptions()
    use_nki = opts.lowering is NeuronLowering.NKI
    return (
        use_nki,
        opts.nki.quant_scheme.value,
        opts.nki.disable_dma_transpose,
        tuned_configs,
        use_nki and opts.nki.fused_backward,
    )


def lower_fused_quantize_mx_scaled_mm(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    use_nki: bool,
    out_dtype,
    tuned_configs: Optional[str] = None,
    quant_scheme: str = "1x32",
    disable_dma_transpose: bool = False,
):
    """Fused quantize + ``lhs @ rhs.T`` on the selected lowering (quantize is internal).
    Named to distinguish it from ``aten::_scaled_mm``. ``tuned_configs``,
    ``quant_scheme`` and ``disable_dma_transpose`` are NKI-only (the MLIR op takes none)."""
    if use_nki:
        return torch.ops.neuron.fused_quantize_mx_scaled_mm_nki(
            lhs, rhs, out_dtype, _FP8, tuned_configs, quant_scheme, disable_dma_transpose
        )
    return torch.ops.neuron.fused_quantize_mx_scaled_mm(
        lhs, rhs, None, None, out_dtype, _FP8
    )


def fused_mx_linear_backward(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    input: torch.Tensor,
    use_nki: bool,
    quant_scheme: str,
    disable_dma_transpose: bool,
    tuned_configs: Optional[str],
    use_fused_bwd: bool,
):
    """``(dX, dW)`` of ``input @ weight.T`` for 2D ``grad_output`` [M, N] and ``input``
    [M, K], with the scalar args from ``resolve_backend_options``."""
    kernel_args = (tuned_configs, quant_scheme, disable_dma_transpose)
    if use_fused_bwd:
        # One NKI kernel, both grads, from natural-layout operands.
        return torch.ops.neuron.fused_quantize_mx_linear_backward_nki(
            grad_output, weight, input, grad_output.dtype, _FP8, *kernel_args
        )
    # Two GEMMs from the forward op: dX = dY @ W, dW = dY.T @ X.
    grad_input = lower_fused_quantize_mx_scaled_mm(
        grad_output, weight.t().contiguous(), use_nki, grad_output.dtype, *kernel_args
    )
    grad_weight = lower_fused_quantize_mx_scaled_mm(
        grad_output.t().contiguous(),
        input.t().contiguous(),
        use_nki,
        grad_output.dtype,
        *kernel_args,
    )
    return grad_input, grad_weight


class _NeuronFusedMXFP8Linear(torch.autograd.Function):
    """Fused Neuron MXFP8 linear (``input @ weight.T``). Bias is the caller's job."""

    @staticmethod
    def forward(
        ctx,
        input_hp,
        weight_hp,
        use_nki,
        quant_scheme,
        disable_dma_transpose,
        tuned_configs,
        use_fused_bwd,
    ):
        ctx.save_for_backward(input_hp, weight_hp)
        ctx.use_nki = use_nki
        ctx.quant_scheme = quant_scheme
        ctx.disable_dma_transpose = disable_dma_transpose
        ctx.tuned_configs = tuned_configs
        ctx.use_fused_bwd = use_fused_bwd
        orig_shape = input_hp.shape
        input_r = input_hp.reshape(-1, orig_shape[-1])
        out = lower_fused_quantize_mx_scaled_mm(
            input_r,
            weight_hp,
            use_nki,
            input_hp.dtype,
            tuned_configs,
            quant_scheme,
            disable_dma_transpose,
        )
        return out.reshape(*orig_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_output_hp):
        input_hp, weight_hp = ctx.saved_tensors
        grad_output_hp = grad_output_hp.contiguous()
        go_shape = grad_output_hp.shape
        grad_input, grad_weight = fused_mx_linear_backward(
            grad_output_hp.reshape(-1, go_shape[-1]),
            weight_hp,
            input_hp.reshape(-1, input_hp.shape[-1]),
            ctx.use_nki,
            ctx.quant_scheme,
            ctx.disable_dma_transpose,
            ctx.tuned_configs,
            ctx.use_fused_bwd,
        )
        grad_input = grad_input.reshape(*go_shape[:-1], grad_input.shape[-1])
        return grad_input, grad_weight, None, None, None, None, None


def neuron_fused_mx_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    backend_options: Optional[NeuronMXFP8BackendOptions] = None,
    tuned_configs: Optional[str] = None,
) -> torch.Tensor:
    """Fused MXFP8 ``F.linear(input, weight, bias)`` on Neuron."""
    out = _NeuronFusedMXFP8Linear.apply(
        input, weight, *resolve_backend_options(backend_options, tuned_configs)
    )
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out
