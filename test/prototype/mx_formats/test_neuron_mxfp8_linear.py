# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""
Neuron (AWS Trainium trn3) MXFP8 tests for the NeuronTorchAO fork.

These exercise the fork-only ``KernelPreference.NEURON`` path:
  - ``MXTensor.to_mx`` with the ``NEURON_MLIR`` dim0 cast choice (Neuron
    ``quantize_mx`` custom op),
  - ``MXFP8Linear(kernel_preference=NEURON)`` forward/backward vs a bf16
    reference (the fused NKI ops with the default ``NeuronMXFP8BackendOptions``).

All tests require a Neuron device and the ``torch_neuronx`` op registrations.

Run on a trn3 pod, e.g.:
    python -m pytest test/prototype/mx_formats/test_neuron_mxfp8_linear.py -v
"""

import pytest
import torch

from torchao.prototype.mx_formats.config import MXFP8Dim0CastKernelChoice
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference


def _neuron_available() -> bool:
    try:
        import torch_neuronx  # noqa: F401

        torch.zeros(1, device="neuron")
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _neuron_available(), reason="requires a Neuron (trn3) device + torch_neuronx"
)

DEVICE = "neuron"
BLOCK_SIZE = 32
ELEM_DTYPE = torch.float8_e4m3fn


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    actual = actual.to(torch.float32)
    ref = ref.to(torch.float32)
    return (actual - ref).norm().item() / (ref.norm().item() + 1e-12)


def test_to_mx_neuron_mlir_cast():
    """to_mx with the NEURON_MLIR dim0 cast choice produces an MXTensor whose
    dequant is close to the original bf16 input. Exercises only the
    quantize -> dequantize cast (no matmul) via the aten::quantize_mx op.
    """
    M, K = 64, 128
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)

    mx = MXTensor.to_mx(
        x,
        ELEM_DTYPE,
        BLOCK_SIZE,
        kernel_preference=KernelPreference.NEURON,
        mxfp8_dim0_cast_kernel_choice=MXFP8Dim0CastKernelChoice.NEURON_MLIR,
    )
    assert isinstance(mx, MXTensor)
    assert mx.kernel_preference == KernelPreference.NEURON
    assert mx.scale.dtype == torch.float8_e8m0fnu

    deq = mx.dequantize(torch.bfloat16)
    assert _rel_err(deq, x) < 0.15


def _nki_cast_available() -> bool:
    # The NEURON_NKI cast quantizes in the logical layout, which needs nkilib's support for it.
    from torchao.prototype.mx_formats import kernels

    return (
        hasattr(torch.ops.neuron, "quantize_mx_nki")
        and kernels._nkilib_has_logical_layout()
    )


def test_to_mx_neuron_nki_cast_matches_mlir():
    """The NEURON_NKI dim0 cast (NKI quantize, logical layout) returns the NEURON_MLIR
    cast's data and scales byte for byte."""
    if not _nki_cast_available():
        pytest.skip(
            "neuron::quantize_mx_nki or its logical layout is unavailable (nkilib without it)"
        )
    M, K = 256, 512
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
    mx = {
        choice: MXTensor.to_mx(
            x,
            ELEM_DTYPE,
            BLOCK_SIZE,
            kernel_preference=KernelPreference.NEURON,
            mxfp8_dim0_cast_kernel_choice=choice,
        )
        for choice in (
            MXFP8Dim0CastKernelChoice.NEURON_MLIR,
            MXFP8Dim0CastKernelChoice.NEURON_NKI,
        )
    }
    mlir, nki = (
        mx[MXFP8Dim0CastKernelChoice.NEURON_MLIR],
        mx[MXFP8Dim0CastKernelChoice.NEURON_NKI],
    )
    assert nki.qdata.shape == mlir.qdata.shape and nki.scale.shape == mlir.scale.shape
    assert torch.equal(
        nki.qdata.cpu().view(torch.uint8), mlir.qdata.cpu().view(torch.uint8)
    )
    assert torch.equal(
        nki.scale.cpu().view(torch.uint8), mlir.scale.cpu().view(torch.uint8)
    )


def test_dim1_neuron_nki_cast_matches_mlir():
    """The NEURON_NKI dim1 cast returns the NEURON_MLIR dim1 cast's MXTensor byte for byte."""
    if not _nki_cast_available():
        pytest.skip(
            "neuron::quantize_mx_nki or its logical layout is unavailable (nkilib without it)"
        )
    from torchao.prototype.mx_formats.config import (
        MXFP8Dim1CastKernelChoice,
        ScaleCalculationMode,
    )
    from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper

    M, K = 512, 256
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
    out = {
        choice: _to_mxfp8_dim1_kernel_wrapper(
            x,
            BLOCK_SIZE,
            ELEM_DTYPE,
            torch.bfloat16,
            KernelPreference.NEURON,
            choice,
            ScaleCalculationMode.FLOOR,
        )
        for choice in (
            MXFP8Dim1CastKernelChoice.NEURON_MLIR,
            MXFP8Dim1CastKernelChoice.NEURON_NKI,
        )
    }
    mlir, nki = (
        out[MXFP8Dim1CastKernelChoice.NEURON_MLIR],
        out[MXFP8Dim1CastKernelChoice.NEURON_NKI],
    )
    assert nki.qdata.shape == mlir.qdata.shape and nki.scale.shape == mlir.scale.shape
    assert torch.equal(
        nki.qdata.cpu().view(torch.uint8), mlir.qdata.cpu().view(torch.uint8)
    )
    assert torch.equal(
        nki.scale.cpu().view(torch.uint8), mlir.scale.cpu().view(torch.uint8)
    )


def test_nki_kernel_options_logical_layout_is_1x32_only():
    from torchao.prototype.mx_formats.neuron_mxfp8 import NkiKernelOptions, QuantScheme

    assert NkiKernelOptions(logical_layout=True).logical_layout
    with pytest.raises(ValueError, match="1x32 only"):
        NkiKernelOptions(quant_scheme=QuantScheme.WRAPX, logical_layout=True)


@pytest.mark.parametrize("bias", [False, True])
def test_addmm_neuron_gemm(bias):
    """A NEURON-preference MXTensor gemm runs the AUTO torch._scaled_mm path and is close
    to the bf16 reference. N != K, so a transposed mat2 would be rejected."""
    M, K, N = 64, 128, 96
    a = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
    w = torch.randn(N, K, dtype=torch.bfloat16, device=DEVICE)
    b = torch.randn(N, dtype=torch.bfloat16, device=DEVICE) if bias else None

    a_mx = MXTensor.to_mx(a, ELEM_DTYPE, BLOCK_SIZE, kernel_preference=KernelPreference.NEURON)
    w_mx = MXTensor.to_mx(w, ELEM_DTYPE, BLOCK_SIZE, kernel_preference=KernelPreference.NEURON)

    out = torch.addmm(b, a_mx, w_mx.t()) if bias else torch.mm(a_mx, w_mx.t())
    ref = torch.nn.functional.linear(a, w, b)
    assert out.shape == (M, N)
    assert _rel_err(out, ref) < 0.15


@pytest.mark.parametrize("wgrad_with_hp", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_mxfp8_linear_neuron_fwd_bwd_vs_bf16(bias, wgrad_with_hp):
    """MXFP8Linear(kernel_preference=NEURON) forward and backward gradients are
    close to a bf16 nn.Linear reference."""
    from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear

    M, K, N = 128, 256, 128
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    mx_linear = MXFP8Linear(
        K,
        N,
        bias=bias,
        kernel_preference=KernelPreference.NEURON,
        wgrad_with_hp=wgrad_with_hp,
    ).to(DEVICE, torch.bfloat16)

    ref_linear = torch.nn.Linear(K, N, bias=bias).to(DEVICE, torch.bfloat16)
    with torch.no_grad():
        ref_linear.weight.copy_(mx_linear.weight)
        if bias:
            ref_linear.bias.copy_(mx_linear.bias)

    out = mx_linear(x)
    ref = ref_linear(x_ref)
    assert _rel_err(out, ref) < 0.15, f"fwd rel_err={_rel_err(out, ref)}"

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)

    assert _rel_err(x.grad, x_ref.grad) < 0.15, f"dgrad rel_err={_rel_err(x.grad, x_ref.grad)}"
    assert _rel_err(mx_linear.weight.grad, ref_linear.weight.grad) < 0.2, (
        f"wgrad rel_err={_rel_err(mx_linear.weight.grad, ref_linear.weight.grad)}"
    )
