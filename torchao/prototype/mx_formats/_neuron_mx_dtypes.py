# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron (trn3) MXFP8 dtype constants and c10::ScalarType mapping.

The dtype constants are torchao-local (pure torch) and match the neuron graph
compiler's MXFP8 lowering contract (TorchToNeuron.cpp): E4M3FN / E5M2 element
dtypes and e8m0 block scales, with bf16/f16 high-precision inputs for the
quantizing ops. The scalar-type map reuses torch_neuronx's shared
TORCH_DTYPE_TO_SCALAR_TYPE, augmenting the currently-missing float8 entries.
"""

import torch

# fp8 element dtypes for quantized operands and the fp8_dtype argument. Same set
# for quantize_mx, _scaled_mm, and fused_quantize_mx_scaled_mm.
SUPPORTED_MXFP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

# High-precision input dtypes the quantizing ops accept (bf16 or f16 only; the
# compiler rejects f32).
SUPPORTED_MX_INPUT_DTYPES = (torch.bfloat16, torch.float16)

# Block-scale element dtype, shared by all MX ops.
MX_SCALE_DTYPE = torch.float8_e8m0fnu

# MXFP8 block size (elements per scale factor).
MX_BLOCK_SIZE = 32

# torch.dtype -> c10::ScalarType enum int. Reuse torch_neuronx's shared table and add
# the fp8 entries it currently omits (setdefault so upstream wins if it adds them).
# TODO(mxfp8): drop the fp8 augmentation once torch_neuronx.dtype_utils maps them.
# Imported only from the trn3-gated block in kernels.py, so the import is safe.
from torch_neuronx.dtype_utils import TORCH_DTYPE_TO_SCALAR_TYPE

_TORCH_DTYPE_TO_SCALAR_TYPE = dict(TORCH_DTYPE_TO_SCALAR_TYPE)
_TORCH_DTYPE_TO_SCALAR_TYPE.setdefault(torch.float8_e4m3fn, 24)  # Float8_e4m3fn
_TORCH_DTYPE_TO_SCALAR_TYPE.setdefault(torch.float8_e5m2, 23)  # Float8_e5m2


def torch_dtype_to_scalar_type(dtype: torch.dtype) -> int | None:
    """Convert a ``torch.dtype`` to its ``c10::ScalarType`` int, or None."""
    return _TORCH_DTYPE_TO_SCALAR_TYPE.get(dtype)
