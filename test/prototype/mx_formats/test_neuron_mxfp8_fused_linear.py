# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Tests for the Neuron fused MXFP8 linear path (neuron_mxfp8.py).

Unit tests (option validation and resolution to scalar op args, eq/hash, the removed
env vars) run anywhere. Device tests
(fwd/bwd on trn3, numerics vs bf16, eager and torch.compile) are gated on the fused ops
being registered and cover the lowering x quant-scheme x backward matrix -- each cell a
parameter, since the options are op args rather than env vars.
"""

import pytest
import torch
import torch.nn.functional as F

from torchao.prototype.mx_formats.neuron_mxfp8 import (
    NeuronLowering,
    NeuronMXFP8BackendOptions,
    NkiKernelOptions,
    QuantScheme,
    neuron_fused_mx_linear,
    resolve_backend_options,
)


def _neuron_available() -> bool:
    try:
        import torch_neuronx  # noqa: F401

        return hasattr(torch.ops.neuron, "fused_quantize_mx_scaled_mm_nki")
    except Exception:
        return False


requires_neuron = pytest.mark.skipif(
    not _neuron_available(), reason="requires a real Neuron trn3 device + fused ops"
)


# --------------------------------------------------------------------------------------
# Unit: option resolution to scalar op args (what actually reaches the ops / compile).
# --------------------------------------------------------------------------------------
def _nki(scheme=QuantScheme.ONE_X32, disable_dma_transpose=False, fused_backward=False):
    return NeuronMXFP8BackendOptions(
        lowering=NeuronLowering.NKI,
        nki=NkiKernelOptions(
            quant_scheme=scheme,
            disable_dma_transpose=disable_dma_transpose,
            fused_backward=fused_backward,
        ),
    )


def test_resolve_none_is_1x32_nki_two_gemm_bwd():
    assert resolve_backend_options(None) == (True, "1x32", False, None, False)
    assert resolve_backend_options(NeuronMXFP8BackendOptions()) == (
        True,
        "1x32",
        False,
        None,
        False,
    )


def test_resolve_quant_scheme_values_are_kernel_strings():
    assert resolve_backend_options(_nki(QuantScheme.WRAPX))[1] == "wrapX"
    assert resolve_backend_options(_nki(QuantScheme.ONE_X32))[1] == "1x32"


def test_resolve_disable_dma_transpose():
    assert resolve_backend_options(_nki(disable_dma_transpose=True))[2] is True


def test_resolve_fused_backward_opt_in():
    use_nki, *_, use_fused_bwd = resolve_backend_options(_nki(fused_backward=True))
    assert use_nki is True and use_fused_bwd is True


def test_resolve_mlir_disables_nki_and_fused_bwd():
    use_nki, *_, use_fused_bwd = resolve_backend_options(
        NeuronMXFP8BackendOptions(lowering=NeuronLowering.MLIR)
    )
    # MLIR: not NKI, and the fused dual-GEMM backward (NKI-only) is off.
    assert use_nki is False and use_fused_bwd is False


def test_resolve_tuned_configs_passthrough():
    assert resolve_backend_options(None, "/tuned/run.json")[3] == "/tuned/run.json"


def test_wrapx_rejects_disable_dma_transpose():
    with pytest.raises(ValueError, match="1x32 only"):
        NkiKernelOptions(quant_scheme=QuantScheme.WRAPX, disable_dma_transpose=True)
    NkiKernelOptions(quant_scheme=QuantScheme.ONE_X32, disable_dma_transpose=True)


@pytest.mark.parametrize(
    "name", ["MXLINEAR_FUSED_NKI", "MXFP8_NKI_FAST_DMA_TRANSPOSE", "MXLINEAR_FUSED_MODE"]
)
def test_removed_env_var_raises(monkeypatch, name):
    from torchao.prototype.mx_formats.kernels import (
        _REMOVED_NEURON_MXFP8_ENV_VARS,
        _check_no_removed_neuron_mxfp8_env_vars,
    )

    for n in _REMOVED_NEURON_MXFP8_ENV_VARS:
        monkeypatch.delenv(n, raising=False)
    _check_no_removed_neuron_mxfp8_env_vars()
    # Set at all (even "0") is an error: the variable no longer means anything.
    monkeypatch.setenv(name, "0")
    with pytest.raises(RuntimeError, match=f"{name}.*NeuronMXFP8BackendOptions"):
        _check_no_removed_neuron_mxfp8_env_vars()


def test_torch_neuronx_dma_transpose_env_is_allowed(monkeypatch):
    # torch_neuronx owns (and itself sets) this one; torchao must not reject it.
    from torchao.prototype.mx_formats.kernels import (
        _REMOVED_NEURON_MXFP8_ENV_VARS,
        _check_no_removed_neuron_mxfp8_env_vars,
    )

    for n in _REMOVED_NEURON_MXFP8_ENV_VARS:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", "true")
    _check_no_removed_neuron_mxfp8_env_vars()


def test_options_hashable_and_distinct():
    assert isinstance(hash(NeuronMXFP8BackendOptions()), int)
    assert isinstance(hash(NkiKernelOptions()), int)
    assert NeuronMXFP8BackendOptions() == NeuronMXFP8BackendOptions()
    assert _nki(QuantScheme.WRAPX) != _nki(QuantScheme.ONE_X32)


# --------------------------------------------------------------------------------------
# Device (trn3): fused linear fwd/bwd finite AND tracks a bf16 reference.
# --------------------------------------------------------------------------------------
_IN, _OUT, _TOKENS = 256, 512, 128
_FWD_BAR = 0.10
_GRAD_BAR = 0.10


def _rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to("cpu").float()
    r = ref.detach().to("cpu").float()
    return (torch.linalg.norm(a - r) / torch.linalg.norm(r)).item()


def _run_numerics(backend_options, *, bias=False, lead_shape=(_TOKENS,), compile=False):
    torch.manual_seed(0)
    x_cpu = torch.randn(*lead_shape, _IN, dtype=torch.bfloat16)
    w_cpu = torch.randn(_OUT, _IN, dtype=torch.bfloat16)
    b_cpu = torch.randn(_OUT, dtype=torch.bfloat16) if bias else None
    grad_cpu = torch.randn(*lead_shape, _OUT, dtype=torch.bfloat16)

    x = x_cpu.to("neuron").requires_grad_(True)
    w = w_cpu.to("neuron").requires_grad_(True)
    b = b_cpu.to("neuron").requires_grad_(True) if bias else None

    fn = neuron_fused_mx_linear
    if compile:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend="neuron")
    try:
        out = fn(x, w, b, backend_options)
        out.backward(grad_cpu.to("neuron"))
    finally:
        if compile:
            torch._dynamo.reset()

    assert tuple(out.shape) == (*lead_shape, _OUT)
    for t in (out, x.grad, w.grad):
        assert torch.isfinite(t.to("cpu")).all()

    x_ref = x_cpu.float().requires_grad_(True)
    w_ref = w_cpu.float().requires_grad_(True)
    b_ref = b_cpu.float().requires_grad_(True) if bias else None
    out_ref = F.linear(x_ref, w_ref, b_ref)
    out_ref.backward(grad_cpu.float())
    assert _rel_error(out, out_ref) < _FWD_BAR
    assert _rel_error(x.grad, x_ref.grad) < _GRAD_BAR
    assert _rel_error(w.grad, w_ref.grad) < _GRAD_BAR
    if bias:
        assert _rel_error(b.grad, b_ref.grad) < _GRAD_BAR


# Lowering x quant-scheme x backward matrix, all driven by backend_options (op args).
_NUMERICS_CASES = [
    pytest.param(None, id="default"),  # NKI / 1x32 / two-GEMM backward
    pytest.param(_nki(QuantScheme.ONE_X32, fused_backward=True), id="nki_1x32_fused_bwd"),
    pytest.param(_nki(QuantScheme.ONE_X32), id="nki_1x32_two_gemm_bwd"),
    pytest.param(_nki(QuantScheme.ONE_X32, disable_dma_transpose=True), id="nki_1x32_pe_transpose"),
    pytest.param(_nki(QuantScheme.WRAPX, fused_backward=True), id="nki_wrapx_fused_bwd"),
    pytest.param(_nki(QuantScheme.WRAPX), id="nki_wrapx_two_gemm_bwd"),
    pytest.param(NeuronMXFP8BackendOptions(lowering=NeuronLowering.MLIR), id="mlir"),
]


@requires_neuron
@pytest.mark.parametrize("backend_options", _NUMERICS_CASES)
def test_numerics_vs_bf16(backend_options):
    _run_numerics(backend_options)


@requires_neuron
@pytest.mark.parametrize("backend_options", _NUMERICS_CASES)
def test_numerics_vs_bf16_bias_3d_input(backend_options):
    # [B, S, D] input exercises the autograd Function's reshape; bias is added outside it.
    _run_numerics(backend_options, bias=True, lead_shape=(2, _TOKENS // 2))


@requires_neuron
@pytest.mark.parametrize(
    "backend_options",
    [
        pytest.param(None, id="default"),
        pytest.param(_nki(QuantScheme.WRAPX, fused_backward=True), id="nki_wrapx_fused_bwd"),
        pytest.param(_nki(QuantScheme.ONE_X32, fused_backward=True), id="nki_1x32_fused_bwd"),
    ],
)
def test_compiled_numerics_vs_bf16(backend_options):
    # The path exists to be captured under torch.compile; check fwd+bwd there too.
    _run_numerics(backend_options, bias=True, compile=True)
