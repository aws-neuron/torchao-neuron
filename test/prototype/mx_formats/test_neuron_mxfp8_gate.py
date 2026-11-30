# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Non-trn3 importability gate for the MXFP8 quantize/fused ops.

Importing ``torchao.prototype.mx_formats.kernels`` must NOT crash on a non-trn3
platform, and the trn3-only MXFP8 ops must NOT register there. The op-registration
block in ``kernels.py`` is trn3-gated; on CPU and on trn2 it is a no-op, so importing
torchao stays safe for trn2 tests that never touch MXFP8.

This module runs on any non-trn3 platform -- CPU CI and trn2 -- and asserts (a) the
imports succeed with no exception, and (b) neither op leaked. The positive
(registered-on-trn3) case is covered by test_neuron_mxfp8_ops.py.
"""

import pytest
import torch


def _is_trn3() -> bool:
    try:
        from torch_neuronx.utils import get_platform_target

        return get_platform_target().startswith("trn3")
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    _is_trn3(),
    reason="registered-on-trn3 case is covered by test_neuron_mxfp8_ops.py",
)


def test_kernels_import_does_not_crash():
    # The importability / no-crash check: importing the MXFP8 kernels (and the
    # mx_tensor module that uses them) must succeed off trn3 -- the trn3-gated
    # registration block is a no-op here, so it can't crash trn2 tests.
    import torchao.prototype.mx_formats.kernels  # noqa: F401
    import torchao.prototype.mx_formats.mx_tensor  # noqa: F401


def test_mxfp8_ops_not_registered_off_trn3():
    # aten::quantize_mx and neuron::fused_quantize_mx_scaled_mm are registered only
    # by the trn3-gated kernels block; they must be absent here. quantize_mx is not
    # a real aten op -- the aten:: namespace is temporary (reuses the shipped
    # AtenQuantizeMxOp compiler matcher), so off trn3 it must not be present.
    import torchao.prototype.mx_formats.kernels  # noqa: F401

    aten_ns = getattr(torch.ops, "aten", None)
    if aten_ns is not None:
        assert not hasattr(aten_ns, "quantize_mx")
    # Guard for the neuron namespace not existing at all off trn3.
    neuron_ns = getattr(torch.ops, "neuron", None)
    if neuron_ns is not None:
        assert not hasattr(neuron_ns, "fused_quantize_mx_scaled_mm")


def test_scaled_mm_sharding_untouched_off_trn3():
    # The MX _scaled_mm strategy wraps torch's single-dim one only on trn3; off trn3
    # torch's must still be registered as is, with no register_sharding rule beside it.
    import torchao.prototype.mx_formats.kernels  # noqa: F401
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._ops._matrix_ops import scaled_mm_single_dim_strategy

    prop = DTensor._op_dispatcher.sharding_propagator
    op = torch.ops.aten._scaled_mm.default
    assert prop.op_single_dim_strategy_funcs[op].func is scaled_mm_single_dim_strategy
    assert op not in prop.op_strategy_funcs
