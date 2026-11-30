# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Unit tests for the Neuron MXFP8 custom ops.

Covers the ops registered by ``torchao/prototype/mx_formats/kernels.py`` on a
Neuron (trn3) device: ``aten::quantize_mx`` and ``neuron::fused_quantize_mx_scaled_mm``,
which lower through the neuron graph compiler (the ``QuantizeMX`` and
``block_scaled_dot`` custom calls). Both eager (single-op compile) and
``torch.compile`` go through that same lowering. ``aten::_scaled_mm`` is implemented
by torch-neuronx and tested there.

Gated on trn3 (MXFP8 is a trn3+ / NeuronCore-v4 feature).
"""

import pytest
import torch


def _neuron_available() -> bool:
    try:
        import torch_neuronx  # noqa: F401

        torch.zeros(1, device="neuron")
        return True
    except Exception:
        return False


# Whole file requires a Neuron (trn3) device + torch_neuronx and a torch build with
# float8_e4m3fn. Importing torchao's kernels on such a device registers the ops.
pytestmark = [
    pytest.mark.skipif(
        not hasattr(torch, "float8_e4m3fn"),
        reason="torch.float8_e4m3fn not available in this PyTorch build",
    ),
    pytest.mark.skipif(
        not _neuron_available(),
        reason="requires a Neuron (trn3) device + torch_neuronx",
    ),
]

# Importing kernels triggers the neuron-gated op registration.
import torchao.prototype.mx_formats.kernels  # noqa: E402,F401

MX_BLOCK_SIZE = 32
SUPPORTED_MXFP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.to("cpu").float()
    r = ref.float()
    return (torch.linalg.norm(a - r) / torch.linalg.norm(r)).item()


# The supported MXFP8 element dtypes (shared with the ops) as a parametrize list.
_MXFP8_DTYPES = list(SUPPORTED_MXFP8_DTYPES)
_MXFP8_DTYPE_IDS = [str(d) for d in _MXFP8_DTYPES]

# Per-dtype rel-L2-vs-bf16 bars. e5m2 has one fewer mantissa bit than e4m3fn
# (2 vs 3), hence a looser bar.
_REL_BAR = {torch.float8_e4m3fn: 0.1, torch.float8_e5m2: 0.15}

_BLOCK = MX_BLOCK_SIZE


class TestQuantizeMX:
    """aten::quantize_mx: bf16 (F, K) -> MXFP8 data [F, K], scale [F, K/block]."""

    def test_registered(self):
        assert hasattr(torch.ops.aten, "quantize_mx")

    def test_dispatch_shapes_and_dtypes(self):
        f, k = 64, 512
        x = torch.randn(f, k, dtype=torch.bfloat16, device="neuron")
        # Full signature (self, dim, block_size, dtype, scale_calculation_mode),
        # matching the torch-mlir aten::quantize_mx op.
        data, scale = torch.ops.aten.quantize_mx(
            x, -1, _BLOCK, torch.float8_e4m3fn, 0
        )
        assert tuple(data.shape) == (f, k)
        assert tuple(scale.shape) == (f, k // _BLOCK)
        assert data.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.float8_e8m0fnu

    def test_dispatch_second_to_last_dim(self):
        # dim=-2 blocks along the row axis: scale is [F/block, K] (vs [F, K/block]
        # for dim=-1). The compiler QuantizeMX lowering accepts last or 2nd-to-last.
        f, k = 512, 128  # F block-divisible for dim=-2
        x = torch.randn(f, k, dtype=torch.bfloat16, device="neuron")
        data, scale = torch.ops.aten.quantize_mx(
            x, -2, _BLOCK, torch.float8_e4m3fn, 0
        )
        assert tuple(data.shape) == (f, k)
        assert tuple(scale.shape) == (f // _BLOCK, k)
        assert data.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.float8_e8m0fnu

    @pytest.mark.parametrize(
        "shape",
        [(64, 512), (128, 512), (256, 512), (128, 1024), (256, 2048)],
        ids=["64x512", "128x512", "256x512", "128x1024", "256x2048"],
    )
    @pytest.mark.parametrize("fp8_dtype", _MXFP8_DTYPES, ids=_MXFP8_DTYPE_IDS)
    def test_dispatch_parametrized_dtypes_shapes(self, fp8_dtype, shape):
        f, k = shape
        x = torch.randn(f, k, dtype=torch.bfloat16, device="neuron")
        data, scale = torch.ops.aten.quantize_mx(x, -1, _BLOCK, fp8_dtype, 0)
        assert tuple(data.shape) == (f, k)
        assert tuple(scale.shape) == (f, k // _BLOCK)
        assert data.dtype == fp8_dtype
        assert scale.dtype == torch.float8_e8m0fnu

    def test_traceable_opcheck(self):
        # Schema / fake-tensor / dynamic-AOT consistency of the registered op.
        x = torch.randn(64, 512, dtype=torch.bfloat16, device="neuron")
        torch.library.opcheck(
            torch.ops.aten.quantize_mx,
            (x, -1, _BLOCK, torch.float8_e4m3fn, 0),
            test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
        )


class TestFusedQuantizeMXScaledMM:
    """neuron::fused_quantize_mx_scaled_mm: bf16 lhs/rhs -> lhs @ rhs.T in MXFP8
    (quantizes internally)."""

    def test_registered(self):
        assert hasattr(torch.ops, "neuron")
        assert hasattr(torch.ops.neuron, "fused_quantize_mx_scaled_mm")

    def test_dispatch_shape_and_finite(self):
        m, n, k = 64, 128, 256
        lhs = torch.randn(m, k, dtype=torch.bfloat16, device="neuron")
        rhs = torch.randn(n, k, dtype=torch.bfloat16, device="neuron")
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs, rhs, None, None, torch.bfloat16, torch.float8_e4m3fn
        )
        assert tuple(out.shape) == (m, n)
        assert torch.isfinite(out.to("cpu")).all()

    def test_numerics_close_to_bf16_reference(self):
        m, n, k = 128, 128, 256
        torch.manual_seed(0)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(n, k, dtype=torch.bfloat16)
        ref = lhs.float() @ rhs.float().T  # (m, n)
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs.to("neuron"),
            rhs.to("neuron"),
            None,
            None,
            torch.bfloat16,
            torch.float8_e4m3fn,
        )
        rel = _rel_error(out, ref)
        assert rel < 0.1, f"MXFP8 vs bf16 relative error too high: {rel:.4f}"

    @pytest.mark.parametrize(
        "shape",
        [(128, 128, 256), (64, 256, 512), (256, 128, 1024)],
        ids=["128x128x256", "64x256x512", "256x128x1024"],
    )
    @pytest.mark.parametrize("fp8_dtype", _MXFP8_DTYPES, ids=_MXFP8_DTYPE_IDS)
    def test_numerics_parametrized_dtypes_shapes(self, fp8_dtype, shape):
        # Both fp8 element dtypes wired through fp8_dtype (the op quantizes bf16
        # internally); each tracks the bf16 reference within its fp8 quant error.
        m, n, k = shape
        torch.manual_seed(0)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(n, k, dtype=torch.bfloat16)
        ref = lhs.float() @ rhs.float().T  # (m, n)
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs.to("neuron"), rhs.to("neuron"), None, None, torch.bfloat16, fp8_dtype
        )
        assert tuple(out.shape) == (m, n)
        assert torch.isfinite(out.to("cpu")).all()
        rel = _rel_error(out, ref)
        bar = _REL_BAR[fp8_dtype]
        assert rel < bar, f"fused {fp8_dtype} {shape} rel {rel:.4f} exceeds {bar}"

    def test_traceable_opcheck(self):
        lhs = torch.randn(64, 256, dtype=torch.bfloat16, device="neuron")
        rhs = torch.randn(128, 256, dtype=torch.bfloat16, device="neuron")
        torch.library.opcheck(
            torch.ops.neuron.fused_quantize_mx_scaled_mm,
            (lhs, rhs, None, None, torch.bfloat16, torch.float8_e4m3fn),
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_out_dtype_fp32_is_honored(self):
        # An fp32 out_dtype yields an fp32 result (matching register_fake), not the
        # bf16 default.
        m, n, k = 128, 128, 256
        torch.manual_seed(0)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(n, k, dtype=torch.bfloat16)
        ref = lhs.float() @ rhs.float().T  # (m, n)
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs.to("neuron"),
            rhs.to("neuron"),
            None,
            None,
            torch.float32,
            torch.float8_e4m3fn,
        )
        assert out.dtype == torch.float32, f"expected fp32 output, got {out.dtype}"
        rel = _rel_error(out, ref)
        assert rel < 0.1, f"fp32 MXFP8 vs bf16 relative error too high: {rel:.4f}"

    def test_compiles_block_scaled_dot_lowering(self):
        # A single fused op -> one block_scaled_dot custom call, compiled + checked
        # vs bf16. out_dtype must be a concrete dtype (constant int) for the lowering.
        import torch._dynamo as dynamo

        m, n, k = 128, 128, 256
        torch.manual_seed(0)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(n, k, dtype=torch.bfloat16)
        ref = lhs.float() @ rhs.float().T  # (m, n)

        def fn(a, b):
            return torch.ops.neuron.fused_quantize_mx_scaled_mm(
                a, b, None, None, torch.bfloat16, torch.float8_e4m3fn
            )

        dynamo.reset()
        try:
            out = torch.compile(fn, backend="neuron", fullgraph=True)(
                lhs.to("neuron"), rhs.to("neuron")
            )
            assert tuple(out.shape) == (m, n)
            assert torch.isfinite(out.to("cpu")).all()
            rel = _rel_error(out, ref)
            assert rel < 0.1, f"compiled MXFP8 vs bf16 rel error too high: {rel:.4f}"
        finally:
            dynamo.reset()

    def test_numerics_with_bias_eager(self):
        # Eager: a caller-supplied [N] bias is folded as a following add by
        # _fused_quantize_mx_scaled_mm_mlir (the op stays bias-free), vs bf16.
        m, n, k = 128, 128, 256
        torch.manual_seed(0)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(n, k, dtype=torch.bfloat16)
        bias = torch.randn(n, dtype=torch.bfloat16)
        ref = lhs.float() @ rhs.float().T + bias.float()  # (m, n)
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs.to("neuron"),
            rhs.to("neuron"),
            bias.to("neuron"),
            None,
            torch.bfloat16,
            torch.float8_e4m3fn,
        )
        assert tuple(out.shape) == (m, n)
        assert torch.isfinite(out.to("cpu")).all()
        rel = _rel_error(out, ref)
        assert rel < 0.1, f"fused+bias eager vs bf16 rel error too high: {rel:.4f}"

    def test_compiles_with_bias(self):
        # Under compile, fused_quantize_mx_scaled_mm_decomp (registered into the
        # neuron decomposition table) folds the bias to a following add and passes
        # None to the op (block_scaled_dot rejects a non-None bias).
        import torch._dynamo as dynamo

        m, n, k = 128, 128, 256
        torch.manual_seed(0)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(n, k, dtype=torch.bfloat16)
        bias = torch.randn(n, dtype=torch.bfloat16)
        ref = lhs.float() @ rhs.float().T + bias.float()  # (m, n)

        def fn(a, b, bs):
            return torch.ops.neuron.fused_quantize_mx_scaled_mm(
                a, b, bs, None, torch.bfloat16, torch.float8_e4m3fn
            )

        dynamo.reset()
        try:
            out = torch.compile(fn, backend="neuron", fullgraph=True)(
                lhs.to("neuron"), rhs.to("neuron"), bias.to("neuron")
            )
            assert tuple(out.shape) == (m, n)
            assert torch.isfinite(out.to("cpu")).all()
            rel = _rel_error(out, ref)
            assert rel < 0.1, (
                f"compiled fused+bias vs bf16 rel error too high: {rel:.4f}"
            )
        finally:
            dynamo.reset()

    def test_two_fused_ops_compile(self):
        # Two back-to-back fused_quantize_mx_scaled_mm ops (>=2 block_scaled_dot
        # custom calls under --lnc 2 on trn3) must compile -- a regression guard for
        # a neuronx-cc crash (NCC_IMGN901 "loops are not unique!") that a single op
        # does not trigger.
        import torch._dynamo as dynamo

        m, n, k = 128, 128, 256
        torch.manual_seed(0)
        a = torch.randn(m, k, dtype=torch.bfloat16)
        b = torch.randn(n, k, dtype=torch.bfloat16)
        c = torch.randn(n, k, dtype=torch.bfloat16)

        def fn(x, y, z):
            o1 = torch.ops.neuron.fused_quantize_mx_scaled_mm(
                x, y, None, None, torch.bfloat16, torch.float8_e4m3fn
            )
            o2 = torch.ops.neuron.fused_quantize_mx_scaled_mm(
                x, z, None, None, torch.bfloat16, torch.float8_e4m3fn
            )
            return o1 + o2

        dynamo.reset()
        try:
            out = torch.compile(fn, backend="neuron", fullgraph=True)(
                a.to("neuron"), b.to("neuron"), c.to("neuron")
            )
            assert torch.isfinite(out.to("cpu")).all()
        finally:
            dynamo.reset()


# NKI kernel args (quant_scheme, disable_dma_transpose), passed explicitly: the ops read
# no env vars, so each kernel variant is its own case.
_NKI_KERNEL_ARGS = [
    pytest.param(("1x32", False), id="1x32"),
    pytest.param(("1x32", True), id="1x32_pe_transpose"),
    pytest.param(("wrapX", False), id="wrapX"),
]


def _require_fused_nki_op():
    if not hasattr(torch.ops.neuron, "fused_quantize_mx_scaled_mm_nki"):
        pytest.skip("neuron::fused_quantize_mx_scaled_mm_nki not registered")


class TestFusedQuantizeMXScaledMMNKI:
    """neuron::fused_quantize_mx_scaled_mm_nki: bf16 lhs [M, K] / rhs [N, K] ->
    lhs @ rhs.T via the NKI matmul_mxfp8 kernel (quantizes internally)."""

    M, N, K = 1024, 1024, 512

    def _inputs(self, seed=0):
        torch.manual_seed(seed)
        lhs = torch.randn(self.M, self.K, dtype=torch.bfloat16)
        rhs = torch.randn(self.N, self.K, dtype=torch.bfloat16)
        return lhs, rhs

    def test_registered(self):
        _require_fused_nki_op()

    @pytest.mark.parametrize("kernel_args", _NKI_KERNEL_ARGS)
    @pytest.mark.parametrize("fp8_dtype", _MXFP8_DTYPES, ids=_MXFP8_DTYPE_IDS)
    def test_numerics_close_to_bf16_reference(self, fp8_dtype, kernel_args):
        _require_fused_nki_op()
        lhs, rhs = self._inputs()
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm_nki(
            lhs.to("neuron"), rhs.to("neuron"), torch.bfloat16, fp8_dtype, None, *kernel_args
        )
        assert tuple(out.shape) == (self.M, self.N)
        assert torch.isfinite(out.to("cpu")).all()
        ref = lhs.float() @ rhs.float().T
        bar = _REL_BAR[fp8_dtype]
        rel = _rel_error(out, ref)
        assert rel < bar, f"{kernel_args} {fp8_dtype} rel {rel:.4f} exceeds {bar}"

    def test_default_kernel_args_are_1x32(self):
        # The op defaults (no env fallback) are the 1x32 scheme with the DMA transpose.
        _require_fused_nki_op()
        lhs, rhs = (t.to("neuron") for t in self._inputs())
        op = torch.ops.neuron.fused_quantize_mx_scaled_mm_nki
        default = op(lhs, rhs, torch.bfloat16)
        explicit = op(lhs, rhs, torch.bfloat16, torch.float8_e4m3fn, None, "1x32", False)
        assert torch.equal(default.to("cpu"), explicit.to("cpu"))

    def test_out_dtype_fp32_is_honored(self):
        _require_fused_nki_op()
        lhs, rhs = self._inputs()
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm_nki(
            lhs.to("neuron"), rhs.to("neuron"), torch.float32
        )
        assert out.dtype == torch.float32, f"expected fp32 output, got {out.dtype}"
        assert _rel_error(out, lhs.float() @ rhs.float().T) < 0.1

    @pytest.mark.parametrize("kernel_args", _NKI_KERNEL_ARGS)
    def test_traceable_opcheck(self, kernel_args):
        _require_fused_nki_op()
        lhs, rhs = (t.to("neuron") for t in self._inputs())
        torch.library.opcheck(
            torch.ops.neuron.fused_quantize_mx_scaled_mm_nki,
            (lhs, rhs, torch.bfloat16, torch.float8_e4m3fn, None, *kernel_args),
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_sharding_strategy(self):
        """DTensor strategy ("mk,nk->mn") on a fake 4-rank mesh: DP (shard m), colwise TP
        (shard n) and rowwise TP (shard k) each map to the expected output placement."""
        _require_fused_nki_op()
        import torch.distributed as dist
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
        from torch.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy
        from torch.testing._internal.distributed.fake_pg import FakeStore

        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        try:
            mesh = DeviceMesh("cpu", torch.arange(4))
            op = torch.ops.neuron.fused_quantize_mx_scaled_mm_nki.default
            strategy_fn = DTensor._op_dispatcher.sharding_propagator.op_strategy_funcs[
                op
            ]

            def arg(shape):
                meta = TensorMeta(
                    torch.Size(shape), torch.empty(shape).stride(), torch.bfloat16
                )
                return OpStrategy(
                    [OpSpec(DTensorSpec(mesh, (Replicate(),), tensor_meta=meta))]
                )

            schema = OpSchema(
                op,
                (
                    arg((self.M, self.K)),
                    arg((self.N, self.K)),
                    torch.bfloat16,
                    torch.float8_e4m3fn,
                    None,
                    "1x32",
                    False,
                ),
                {},
            )
            got = {
                (
                    tuple(s.input_specs[i].placements[0] for i in range(2)),
                    s.output_specs.placements[0],
                )
                for s in strategy_fn(schema).strategies
            }
            expected = {
                ((Shard(0), Replicate()), Shard(0)),  # DP / FSDP: shard m
                ((Replicate(), Shard(0)), Shard(1)),  # colwise TP: shard n
                ((Shard(1), Shard(1)), Partial()),  # rowwise TP: contraction split
                ((Replicate(), Replicate()), Replicate()),
            }
            assert expected <= got, expected - got
        finally:
            dist.destroy_process_group()


def _require_fused_backward_op():
    if not hasattr(torch.ops.neuron, "fused_quantize_mx_linear_backward_nki"):
        pytest.skip("neuron::fused_quantize_mx_linear_backward_nki not registered")


class TestFusedQuantizeMXLinearBackwardNKI:
    """neuron::fused_quantize_mx_linear_backward_nki: both backward GEMMs of a linear
    in one NKI kernel -- dX = dY @ W and dW = dY.T @ X from natural-layout bf16
    dY [M, N], W [N, K], X [M, K]."""

    M, N, K = 1024, 1024, 512

    def _inputs(self, seed=0):
        torch.manual_seed(seed)
        dy = torch.randn(self.M, self.N, dtype=torch.bfloat16)
        w = torch.randn(self.N, self.K, dtype=torch.bfloat16)
        x = torch.randn(self.M, self.K, dtype=torch.bfloat16)
        return dy, w, x

    def test_registered(self):
        _require_fused_backward_op()

    @pytest.mark.parametrize("kernel_args", _NKI_KERNEL_ARGS)
    def test_shapes_and_numerics_close_to_bf16_reference(self, kernel_args):
        _require_fused_backward_op()
        dy, w, x = self._inputs()
        grad_x, grad_w = torch.ops.neuron.fused_quantize_mx_linear_backward_nki(
            dy.to("neuron"),
            w.to("neuron"),
            x.to("neuron"),
            torch.bfloat16,
            torch.float8_e4m3fn,
            None,
            *kernel_args,
        )
        assert tuple(grad_x.shape) == (self.M, self.K)
        assert tuple(grad_w.shape) == (self.N, self.K)
        ref_x = dy.float() @ w.float()
        ref_w = dy.float().T @ x.float()
        assert _rel_error(grad_x, ref_x) < 0.1
        assert _rel_error(grad_w, ref_w) < 0.1

    @pytest.mark.parametrize("kernel_args", _NKI_KERNEL_ARGS)
    def test_matches_two_op_path(self, kernel_args):
        # Same quantization blocks as the two fused-forward calls it replaces
        # (contraction dim last on both), so only accumulation order can differ.
        _require_fused_backward_op()
        _require_fused_nki_op()
        dy, w, x = (t.to("neuron") for t in self._inputs())
        args = (torch.bfloat16, torch.float8_e4m3fn, None, *kernel_args)
        grad_x, grad_w = torch.ops.neuron.fused_quantize_mx_linear_backward_nki(
            dy, w, x, *args
        )
        two_op = torch.ops.neuron.fused_quantize_mx_scaled_mm_nki
        ref_x = two_op(dy, w.t().contiguous(), *args)
        ref_w = two_op(dy.t().contiguous(), x.t().contiguous(), *args)
        assert _rel_error(grad_x, ref_x.to("cpu")) < 1e-2
        assert _rel_error(grad_w, ref_w.to("cpu")) < 1e-2

    @pytest.mark.parametrize("kernel_args", _NKI_KERNEL_ARGS)
    def test_traceable_opcheck(self, kernel_args):
        _require_fused_backward_op()
        dy, w, x = (t.to("neuron") for t in self._inputs())
        torch.library.opcheck(
            torch.ops.neuron.fused_quantize_mx_linear_backward_nki,
            (dy, w, x, torch.bfloat16, torch.float8_e4m3fn, None, *kernel_args),
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_sharding_strategy(self):
        """DTensor strategy on a fake 4-rank mesh: the TP / DP layouts each map to the
        expected output placements."""
        _require_fused_backward_op()
        import torch.distributed as dist
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
        from torch.distributed.tensor._op_schema import OpSchema, OpSpec, OpStrategy
        from torch.testing._internal.distributed.fake_pg import FakeStore

        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        try:
            mesh = DeviceMesh("cpu", torch.arange(4))
            op = torch.ops.neuron.fused_quantize_mx_linear_backward_nki.default
            strategy_fn = DTensor._op_dispatcher.sharding_propagator.op_strategy_funcs[
                op
            ]

            def arg(shape, placement):
                meta = TensorMeta(
                    torch.Size(shape), torch.empty(shape).stride(), torch.bfloat16
                )
                return OpStrategy(
                    [OpSpec(DTensorSpec(mesh, (placement,), tensor_meta=meta))]
                )

            dy, w, x = (self.M, self.N), (self.N, self.K), (self.M, self.K)
            schema = OpSchema(
                op,
                (
                    arg(dy, Replicate()),
                    arg(w, Replicate()),
                    arg(x, Replicate()),
                    torch.bfloat16,
                    torch.float8_e4m3fn,
                ),
                {},
            )
            got = {
                (
                    tuple(s.input_specs[i].placements[0] for i in range(3)),
                    tuple(o.placements[0] for o in s.output_specs),
                )
                for s in strategy_fn(schema).strategies
            }
            expected = {
                # colwise TP (shard n): dX contracts over n -> Partial
                ((Shard(1), Shard(0), Replicate()), (Partial(), Shard(0))),
                # rowwise TP (shard k): no contraction split
                ((Replicate(), Shard(1), Shard(1)), (Shard(1), Shard(1))),
                # DP / FSDP (shard m): dW contracts over m -> Partial
                ((Shard(0), Replicate(), Shard(0)), (Shard(0), Partial())),
                ((Replicate(), Replicate(), Replicate()), (Replicate(), Replicate())),
            }
            assert expected <= got, expected - got
        finally:
            dist.destroy_process_group()


def _require_prequant_backward_op():
    for name in ("prequantized_mx_linear_backward_nki", "quantize_mx_nki"):
        if not hasattr(torch.ops.neuron, name):
            pytest.skip(f"neuron::{name} not registered")


class TestPrequantizedMXLinearBackwardNKI:
    """neuron::prequantized_mx_linear_backward_nki: the fused linear backward with W given
    as its 1x32 dgrad encoding, ``quantize_mx_nki(W.t())`` -- data [N/4, K*4], dense
    scales [N/32, K] -- and natural-layout bf16 dY [M, N], X [M, K]."""

    M, N, K = 1024, 1024, 512

    def _inputs(self, seed=0):
        torch.manual_seed(seed)
        dy = torch.randn(self.M, self.N, dtype=torch.bfloat16)
        w = torch.randn(self.N, self.K, dtype=torch.bfloat16)
        x = torch.randn(self.M, self.K, dtype=torch.bfloat16)
        return dy, w, x

    def _encode(self, w):
        return torch.ops.neuron.quantize_mx_nki(
            w.t().contiguous().to("neuron"), torch.float8_e4m3fn
        )

    def test_registered(self):
        _require_prequant_backward_op()

    def test_shapes_and_numerics_close_to_bf16_reference(self):
        _require_prequant_backward_op()
        dy, w, x = self._inputs()
        w_data, w_scale = self._encode(w)
        grad_x, grad_w = torch.ops.neuron.prequantized_mx_linear_backward_nki(
            dy.to("neuron"), w_data, w_scale, x.to("neuron"), torch.bfloat16
        )
        assert tuple(grad_x.shape) == (self.M, self.K)
        assert tuple(grad_w.shape) == (self.N, self.K)
        assert _rel_error(grad_x, dy.float() @ w.float()) < 0.1
        assert _rel_error(grad_w, dy.float().T @ x.float()) < 0.1

    def test_grad_input_matches_prequant_matmul(self):
        # dX reads the same encoding and quantizes dY along the same axis as the
        # pre-quantized matmul it replaces, so only accumulation order can differ.
        _require_prequant_backward_op()
        dy, w, x = self._inputs()
        w_data, w_scale = self._encode(w)
        dy, x = dy.to("neuron"), x.to("neuron")
        grad_x, _ = torch.ops.neuron.prequantized_mx_linear_backward_nki(
            dy, w_data, w_scale, x, torch.bfloat16
        )
        ref_x = torch.ops.neuron.prequantized_mx_scaled_mm_nki(
            dy, w_data, w_scale, torch.bfloat16, torch.float8_e4m3fn
        )
        assert _rel_error(grad_x, ref_x.to("cpu")) < 1e-2

    def test_out_dtype_fp32_is_honored(self):
        _require_prequant_backward_op()
        dy, w, x = self._inputs()
        w_data, w_scale = self._encode(w)
        grads = torch.ops.neuron.prequantized_mx_linear_backward_nki(
            dy.to("neuron"), w_data, w_scale, x.to("neuron"), torch.float32
        )
        assert all(g.dtype == torch.float32 for g in grads)

    def test_traceable_opcheck(self):
        _require_prequant_backward_op()
        dy, w, x = self._inputs()
        w_data, w_scale = self._encode(w)
        torch.library.opcheck(
            torch.ops.neuron.prequantized_mx_linear_backward_nki,
            (
                dy.to("neuron"),
                w_data,
                w_scale,
                x.to("neuron"),
                torch.bfloat16,
                torch.float8_e4m3fn,
            ),
            test_utils=("test_schema", "test_faketensor"),
        )


def _swizzled_to_logical(data, scale, k_by_f):
    """Host rearrangement of quantize_mx_nki's swizzled 1x32 output into the logical layout.

    Swizzled data[r, 4 f + c] holds logical (K = 4 r + c, f); scales are dense [K/32, F].
    """
    data, scale = data.to("cpu"), scale.to("cpu")
    k4, f4 = data.shape
    by_row_f_c = data.view(torch.uint8).reshape(k4, f4 // 4, 4)
    if k_by_f:
        nat = by_row_f_c.permute(0, 2, 1).reshape(k4 * 4, f4 // 4)
        return nat.view(data.dtype), scale
    nat = by_row_f_c.permute(1, 0, 2).reshape(f4 // 4, k4 * 4)
    return nat.contiguous().view(data.dtype), scale.t().contiguous()


def _require_logical_layout():
    _require_prequant_backward_op()
    from torchao.prototype.mx_formats import kernels

    if not kernels._nkilib_has_logical_layout():
        pytest.skip("nkilib has no logical-layout MXFP8 support")


def _logical_encoding(w, k_by_f, quantize):
    """W's logical-layout encoding from the NKI quantize kernel or aten::quantize_mx (MLIR)."""
    if quantize == "mlir":
        return torch.ops.aten.quantize_mx(
            w, -2 if k_by_f else -1, 32, torch.float8_e4m3fn, 0
        )
    return torch.ops.neuron.quantize_mx_nki(w, torch.float8_e4m3fn, k_by_f, True)


# The logical-layout matmuls take either quantizer's output; both must match the swizzled path.
_QUANTIZERS = pytest.mark.parametrize("quantize", ["nki", "mlir"])


class TestLogicalLayoutNKI:
    """logical_layout=True on the pre-quantized NKI ops: data shaped like the operand,
    scales blocked along K in place -- aten::quantize_mx's layout."""

    M, N, K = 1024, 1024, 512

    def _inputs(self, seed=0):
        torch.manual_seed(seed)
        x = torch.randn(self.M, self.K, dtype=torch.bfloat16)
        w = torch.randn(self.N, self.K, dtype=torch.bfloat16)
        dy = torch.randn(self.M, self.N, dtype=torch.bfloat16)
        return x, w, dy

    @pytest.mark.parametrize("k_by_f", [False, True], ids=["f_by_k", "k_by_f"])
    def test_quantize_is_packed_rearranged(self, k_by_f):
        _require_logical_layout()
        _, w, _ = self._inputs()
        w = w.to("neuron")
        swizzled = torch.ops.neuron.quantize_mx_nki(w, torch.float8_e4m3fn, k_by_f)
        data, scale = torch.ops.neuron.quantize_mx_nki(
            w, torch.float8_e4m3fn, k_by_f, True
        )
        assert tuple(data.shape) == tuple(w.shape)
        expected_scale = (self.N // 32, self.K) if k_by_f else (self.N, self.K // 32)
        assert tuple(scale.shape) == expected_scale
        ref_data, ref_scale = _swizzled_to_logical(*swizzled, k_by_f)
        assert torch.equal(data.to("cpu").view(torch.uint8), ref_data.view(torch.uint8))
        assert torch.equal(
            scale.to("cpu").view(torch.uint8), ref_scale.view(torch.uint8)
        )

    @pytest.mark.parametrize("k_by_f", [False, True], ids=["dim_-1", "dim_-2"])
    def test_quantize_matches_aten_quantize_mx(self, k_by_f):
        """Same shapes as aten::quantize_mx (the MLIR path), and the same bytes."""
        _require_logical_layout()
        _, w, _ = self._inputs()
        w = w.to("neuron")
        data, scale = torch.ops.neuron.quantize_mx_nki(
            w, torch.float8_e4m3fn, k_by_f, True
        )
        ref_data, ref_scale = torch.ops.aten.quantize_mx(
            w, -2 if k_by_f else -1, 32, torch.float8_e4m3fn, 0
        )
        assert tuple(data.shape) == tuple(ref_data.shape)
        assert tuple(scale.shape) == tuple(ref_scale.shape)
        data_eq = (
            (data.to("cpu").view(torch.uint8) == ref_data.to("cpu").view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        scale_eq = (
            (scale.to("cpu").view(torch.uint8) == ref_scale.to("cpu").view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        assert (
            data_eq == 1.0 and scale_eq == 1.0
        ), f"byte match: data {data_eq:.6f}, scale {scale_eq:.6f}"

    def test_fake_shapes_match_eager(self):
        _require_logical_layout()
        _, w, _ = self._inputs()
        for k_by_f in (False, True):
            torch.library.opcheck(
                torch.ops.neuron.quantize_mx_nki,
                (w.to("neuron"), torch.float8_e4m3fn, k_by_f, True),
                test_utils=("test_schema", "test_faketensor"),
            )

    @pytest.mark.parametrize("rhs_k_by_f", [False, True], ids=["f_by_k", "k_by_f"])
    def test_prequant_matmul_fake_matches_eager(self, rhs_k_by_f):
        """The fake impl's output shape follows the logical-layout flags as the kernel does."""
        _require_logical_layout()
        x, w, dy = self._inputs()
        lhs = (dy if rhs_k_by_f else x).to("neuron")
        logical = torch.ops.neuron.quantize_mx_nki(
            w.to("neuron"), torch.float8_e4m3fn, rhs_k_by_f, True
        )
        torch.library.opcheck(
            torch.ops.neuron.prequantized_mx_scaled_mm_nki,
            (lhs, *logical, torch.bfloat16, torch.float8_e4m3fn),
            {"logical_layout": True, "rhs_k_by_f": rhs_k_by_f},
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_prequant_backward_fake_matches_eager(self):
        _require_logical_layout()
        x, w, dy = (t.to("neuron") for t in self._inputs())
        logical = torch.ops.neuron.quantize_mx_nki(w, torch.float8_e4m3fn, True, True)
        torch.library.opcheck(
            torch.ops.neuron.prequantized_mx_linear_backward_nki,
            (dy, *logical, x, torch.bfloat16, torch.float8_e4m3fn),
            {"logical_layout": True},
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_mismatched_layout_flag_is_rejected(self):
        """A logical encoding passed without logical_layout fails, rather than tracing the
        swizzled output shape."""
        _require_logical_layout()
        x, w, _ = self._inputs()
        logical = torch.ops.neuron.quantize_mx_nki(
            w.to("neuron"), torch.float8_e4m3fn, False, True
        )
        with pytest.raises(ValueError, match="not a swizzled"):
            torch.ops.neuron.prequantized_mx_scaled_mm_nki(
                x.to("neuron"), *logical, torch.bfloat16, torch.float8_e4m3fn
            )

    @_QUANTIZERS
    def test_prequant_matmul_matches_packed(self, quantize):
        _require_logical_layout()
        x, w, _ = self._inputs()
        x, w = x.to("neuron"), w.to("neuron")
        swizzled = torch.ops.neuron.quantize_mx_nki(w, torch.float8_e4m3fn)
        logical = _logical_encoding(w, False, quantize)
        out_packed = torch.ops.neuron.prequantized_mx_scaled_mm_nki(
            x, *swizzled, torch.bfloat16, torch.float8_e4m3fn
        )
        out_logical = torch.ops.neuron.prequantized_mx_scaled_mm_nki(
            x, *logical, torch.bfloat16, torch.float8_e4m3fn, logical_layout=True
        )
        assert tuple(out_logical.shape) == (self.M, self.N)
        assert torch.equal(out_logical.to("cpu"), out_packed.to("cpu"))

    @_QUANTIZERS
    def test_dgrad_matmul_matches_packed(self, quantize):
        """The two-op dgrad: grad_x = dY @ W with W's K-by-F (dim -2) encoding."""
        _require_logical_layout()
        _, w, dy = self._inputs()
        w, dy = w.to("neuron"), dy.to("neuron")
        swizzled = torch.ops.neuron.quantize_mx_nki(w, torch.float8_e4m3fn, True)
        logical = _logical_encoding(w, True, quantize)
        out_packed = torch.ops.neuron.prequantized_mx_scaled_mm_nki(
            dy, *swizzled, torch.bfloat16, torch.float8_e4m3fn
        )
        out_logical = torch.ops.neuron.prequantized_mx_scaled_mm_nki(
            dy,
            *logical,
            torch.bfloat16,
            torch.float8_e4m3fn,
            logical_layout=True,
            rhs_k_by_f=True,
        )
        assert tuple(out_logical.shape) == (self.M, self.K)
        assert torch.equal(out_logical.to("cpu"), out_packed.to("cpu"))

    @_QUANTIZERS
    def test_fused_backward_matches_packed(self, quantize):
        _require_logical_layout()
        x, w, dy = (t.to("neuron") for t in self._inputs())
        swizzled = torch.ops.neuron.quantize_mx_nki(w, torch.float8_e4m3fn, True)
        logical = _logical_encoding(w, True, quantize)
        ref = torch.ops.neuron.prequantized_mx_linear_backward_nki(
            dy, *swizzled, x, torch.bfloat16
        )
        got = torch.ops.neuron.prequantized_mx_linear_backward_nki(
            dy, *logical, x, torch.bfloat16, torch.float8_e4m3fn, logical_layout=True
        )
        for g, r in zip(got, ref):
            assert torch.equal(g.to("cpu"), r.to("cpu"))


class TestMXFP8GracefulFailure:
    """Unsupported inputs must raise a clear, user-facing ValueError from the
    op body rather than fail with an opaque compiler/lowering error. Validation
    runs on the eager path; under torch.compile the compiler lowers via
    register_fake so the body is not on the runtime path."""

    def _dev(self, *shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="neuron")

    # --- quantize_mx ---
    def test_quantize_mx_k_not_multiple_of_block(self):
        with pytest.raises(ValueError, match="multiple of block_size"):
            torch.ops.aten.quantize_mx(
                self._dev(64, 500), -1, _BLOCK, torch.float8_e4m3fn, 0
            )

    def test_quantize_mx_unsupported_dtype(self):
        with pytest.raises(ValueError, match="MXFP8 element dtypes"):
            torch.ops.aten.quantize_mx(
                self._dev(64, 512), -1, _BLOCK, torch.float8_e4m3fnuz, 0
            )

    def test_quantize_mx_wrong_rank_1d(self):
        with pytest.raises(ValueError, match="2D"):
            torch.ops.aten.quantize_mx(
                self._dev(512), -1, _BLOCK, torch.float8_e4m3fn, 0
            )

    def test_quantize_mx_wrong_rank_3d(self):
        with pytest.raises(ValueError, match="2D"):
            torch.ops.aten.quantize_mx(
                self._dev(4, 64, 512), -1, _BLOCK, torch.float8_e4m3fn, 0
            )

    # --- fused_quantize_mx_scaled_mm ---
    def test_fused_wrong_rank(self):
        with pytest.raises(ValueError, match="2D lhs and rhs"):
            torch.ops.neuron.fused_quantize_mx_scaled_mm(
                self._dev(4, 64, 256),
                self._dev(128, 256),
                None,
                None,
                torch.bfloat16,
                torch.float8_e4m3fn,
            )

    def test_fused_contraction_mismatch(self):
        with pytest.raises(ValueError, match="contraction dims must match"):
            torch.ops.neuron.fused_quantize_mx_scaled_mm(
                self._dev(64, 256),
                self._dev(128, 512),
                None,
                None,
                torch.bfloat16,
                torch.float8_e4m3fn,
            )

    def test_fused_unsupported_fp8_dtype(self):
        with pytest.raises(ValueError, match="fp8_dtype must be one of"):
            torch.ops.neuron.fused_quantize_mx_scaled_mm(
                self._dev(64, 256),
                self._dev(128, 256),
                None,
                None,
                torch.bfloat16,
                torch.float8_e4m3fnuz,
            )

    def _dev_fp32(self, *shape):
        return torch.randn(*shape, dtype=torch.float32, device="neuron")

    # --- fp32 inputs are REJECTED, not silently downcast (A6). QuantizeMX only
    # accepts bf16/f16 high-precision inputs; verify the ops fail loudly on fp32
    # rather than hiding a downcast.
    def test_quantize_mx_fp32_input_rejected(self):
        with pytest.raises(ValueError, match="not downcast implicitly"):
            torch.ops.aten.quantize_mx(
                self._dev_fp32(64, 512), -1, _BLOCK, torch.float8_e4m3fn, 0
            )

    def test_fused_fp32_input_rejected(self):
        with pytest.raises(ValueError, match="not downcast implicitly"):
            torch.ops.neuron.fused_quantize_mx_scaled_mm(
                self._dev_fp32(64, 256),
                self._dev_fp32(128, 256),
                None,
                None,
                torch.bfloat16,
                torch.float8_e4m3fn,
            )

    # --- block_size must be 32 (A3) ---
    def test_quantize_mx_block_size_not_32(self):
        with pytest.raises(ValueError, match="block_size == 32"):
            torch.ops.aten.quantize_mx(
                self._dev(64, 512), -1, 64, torch.float8_e4m3fn, 0
            )

    # --- quantize_mx supports last or second-to-last dim; other dims rejected (A8) ---
    def test_quantize_mx_out_of_range_dim_rejected(self):
        # dim=1 is the last dim of a 2D tensor (valid); dim=2 is out of range.
        with pytest.raises(ValueError, match="last or second-to-last dim"):
            torch.ops.aten.quantize_mx(
                self._dev(64, 512), 2, _BLOCK, torch.float8_e4m3fn, 0
            )


class TestCanHandleGating:
    """Device-only structural checks of can_handle gating (no compile/execute):
    fp32 declined, non-last quantize dim declined, block_size!=32 declined."""

    def _neuron(self, *shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, device="neuron")

    def test_quantize_mx_can_handle_dim(self):
        # A8: last or second-to-last dim handled; out-of-range dim declined
        # (without IndexError -- the dim gate short-circuits before shape[dim]).
        from torchao.prototype.mx_formats.kernels import QuantizeMXMLIRImpl

        impl = QuantizeMXMLIRImpl()
        x = self._neuron(64, 512)  # both dims block-divisible by 32
        assert impl.can_handle(x, -1, _BLOCK, torch.float8_e4m3fn, 0)
        assert impl.can_handle(x, 1, _BLOCK, torch.float8_e4m3fn, 0)  # last
        assert impl.can_handle(x, -2, _BLOCK, torch.float8_e4m3fn, 0)  # second-to-last
        assert impl.can_handle(x, 0, _BLOCK, torch.float8_e4m3fn, 0)  # second-to-last
        assert not impl.can_handle(x, 2, _BLOCK, torch.float8_e4m3fn, 0)  # out of range

    def test_quantize_mx_can_handle_rejects_fp32_and_bad_block(self):
        # A6 + A3 at the lowering-gate level.
        from torchao.prototype.mx_formats.kernels import QuantizeMXMLIRImpl

        impl = QuantizeMXMLIRImpl()
        assert not impl.can_handle(
            self._neuron(64, 512, dtype=torch.float32),
            -1,
            _BLOCK,
            torch.float8_e4m3fn,
            0,
        )
        assert not impl.can_handle(
            self._neuron(64, 512), -1, 64, torch.float8_e4m3fn, 0
        )

    def test_fused_can_handle_rejects_fp32(self):
        # A6: fused lowering declines fp32 high-precision inputs.
        from torchao.prototype.mx_formats.kernels import FusedQuantizeMXScaledMMMLIRImpl

        impl = FusedQuantizeMXScaledMMMLIRImpl()
        lhs = self._neuron(64, 256, dtype=torch.float32)
        rhs = self._neuron(128, 256, dtype=torch.float32)
        assert not impl.can_handle(
            lhs, rhs, None, None, torch.bfloat16, torch.float8_e4m3fn
        )


class TestMXFP8Backward:
    """The ops are forward-only building blocks -- neither registers an autograd
    formula. torchao wraps them in its own autograd.Function (dgrad / wgrad are
    themselves MXFP8 matmuls), so the ops are intentionally non-differentiable at
    the op level. These tests lock that in: backward raises a clear error rather
    than silently producing a wrong gradient."""

    def test_fused_backward_raises_clear_error(self):
        lhs = torch.randn(
            64, 256, dtype=torch.bfloat16, device="neuron", requires_grad=True
        )
        rhs = torch.randn(
            128, 256, dtype=torch.bfloat16, device="neuron", requires_grad=True
        )
        out = torch.ops.neuron.fused_quantize_mx_scaled_mm(
            lhs, rhs, None, None, torch.bfloat16, torch.float8_e4m3fn
        )
        with pytest.raises(RuntimeError, match="no autograd formula was registered"):
            out.sum().backward()

    def test_quantize_mx_is_nondifferentiable(self):
        x = torch.randn(
            64, 512, dtype=torch.bfloat16, device="neuron", requires_grad=True
        )
        data, _scale = torch.ops.aten.quantize_mx(
            x, -1, _BLOCK, torch.float8_e4m3fn, 0
        )
        with pytest.raises(RuntimeError):
            data.float().sum().backward()



# -- aten::_scaled_mm DTensor strategy (no collectives needed) -----------------


def _scaled_mm_args(scale_dtype, bias):
    from torch.distributed.tensor._dtensor_spec import TensorMeta

    def meta(shape, dtype):
        stride = (shape[1], 1) if len(shape) == 2 else (1,)
        return TensorMeta(torch.Size(shape), stride, dtype)

    M, K, N = 128, 512, 256
    fp8 = torch.float8_e4m3fn
    if scale_dtype == torch.float8_e8m0fnu:
        sa, sb = meta((M, K // 32), scale_dtype), meta((N, K // 32), scale_dtype)
    else:  # rowwise
        sa, sb = meta((M, 1), scale_dtype), meta((1, N), scale_dtype)
    b = meta((N,), torch.bfloat16) if bias else None
    # mat1, mat2, scale_a, scale_b, bias, scale_result
    return (meta((M, K), fp8), meta((K, N), fp8), sa, sb, b, None)


def _registered_scaled_mm_strategy(args):
    from torch.distributed.tensor import DTensor

    op = torch.ops.aten._scaled_mm.default
    info = DTensor._op_dispatcher.sharding_propagator.op_single_dim_strategy_funcs[op]
    return info.func(op, args, {})


@pytest.mark.parametrize("bias", [False, True])
def test_mx_scaled_mm_strategy_partial_only_without_bias(bias):
    from torch.distributed.tensor import Partial

    strategies = _registered_scaled_mm_strategy(
        _scaled_mm_args(torch.float8_e8m0fnu, bias)
    )
    assert any(isinstance(s[0], Partial) for s in strategies) == (not bias)
    assert all(len(s) == 5 + bias for s in strategies)


def test_rowwise_scaled_mm_keeps_torch_strategy():
    from torch.distributed.tensor._ops._matrix_ops import scaled_mm_single_dim_strategy

    args = _scaled_mm_args(torch.float32, False)
    op = torch.ops.aten._scaled_mm.default
    # _ShardingPlaceholder has no __eq__.
    assert repr(_registered_scaled_mm_strategy(args)) == repr(
        scaled_mm_single_dim_strategy(op, args, {})
    )
