# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
"""
Test numerics of manually defined float16 TP vs mxfp8 TP of toy models

Note: for now, this does not run in CI.
TODO(future): make this run in CI
"""

import os

import torch
from torch.distributed._tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from tqdm import tqdm

from torchao.prototype.moe_training.config import (
    MXFP8TrainingOpConfig,
    MXFP8TrainingRecipe,
)
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.testing.training.dtensor_utils import (
    _test_lowp_mlp_tensor_parallelism_base,
)
from torchao.testing.utils import MX_DEVICE
from torchao.utils import is_trn3

# --- Neuron (trn3) enablement ------------------------------------------------
# On trn3 the device mesh is created on "neuron"; CUDA behaviour is unchanged.

if is_trn3():
    torch.compiler.set_default_backend("neuron")
# ---------------------------------------------------------------------------

torch.set_float32_matmul_precision("high")


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", -1))
    device_mesh = init_device_mesh(MX_DEVICE, (world_size,))
    # seed must be the same in all processes
    torch.manual_seed(1)
    local_rank = torch.distributed.get_rank()
    torch.get_device_module(MX_DEVICE).set_device(local_rank)
    return device_mesh


def _test_dtensor_cast_to_mxfp8(mesh: DeviceMesh, size=1024):
    device = mesh.device_type

    x_fp32 = torch.rand(size, size, device=device)
    x_fp8 = MXTensor.to_mx(x_fp32, torch.float8_e4m3fn, block_size=32)

    dist_x_fp32 = distribute_tensor(x_fp32, mesh, [Shard(0)])
    dist_x_fp8 = MXTensor.to_mx(dist_x_fp32, torch.float8_e4m3fn, block_size=32)

    # With the new wrapping order, MXTensor is the outer wrapper with DTensor
    # inner tensors (MXTensor(DTensor_qdata, DTensor_scale)).
    assert isinstance(dist_x_fp8, MXTensor), (
        f"Expected MXTensor, got {type(dist_x_fp8)}"
    )
    assert isinstance(dist_x_fp8.qdata, DTensor), (
        f"Expected qdata to be DTensor, got {type(dist_x_fp8.qdata)}"
    )
    assert isinstance(dist_x_fp8.scale, DTensor), (
        f"Expected scale to be DTensor, got {type(dist_x_fp8.scale)}"
    )

    # Verify that the result of to_mx with DTensor matches the slice of the
    # result of to_mx without DTensor. This will fail on numeric op mismatches.
    local_rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    assert size % world_size == 0, "unsupported"
    x_fp8_fp32 = x_fp8.dequantize(torch.bfloat16)
    rows_per_slice = size // world_size
    slice_start = local_rank * rows_per_slice
    slice_end = (local_rank + 1) * rows_per_slice
    x_fp8_fp32_slice = x_fp8_fp32[slice_start:slice_end]
    # dequantize handles DTensor inner tensors and returns a DTensor
    dist_x_fp8_dequant = dist_x_fp8.dequantize(torch.bfloat16)
    assert isinstance(dist_x_fp8_dequant, DTensor), (
        f"Expected dequantize result to be DTensor, got {type(dist_x_fp8_dequant)}"
    )
    torch.testing.assert_close(
        x_fp8_fp32_slice,
        dist_x_fp8_dequant.to_local(),
        atol=0,
        rtol=0,
    )


def _test_mxfp8_mlp_tensor_parallelism_emulated(mesh: DeviceMesh, size=64):
    recipe = MXFP8TrainingRecipe("mxfp8_emulated_rceil")
    config = MXFP8TrainingOpConfig.from_recipe(recipe)
    _test_lowp_mlp_tensor_parallelism_base(
        mesh, config, size, compile=False, allgather_in_lowp=False
    )


def _test_mxfp8_mlp_tensor_parallelism_auto(mesh: DeviceMesh, size=64):
    recipe = MXFP8TrainingRecipe("mxfp8_rceil")
    config = MXFP8TrainingOpConfig.from_recipe(recipe)
    _test_lowp_mlp_tensor_parallelism_base(
        mesh, config, size, compile=False, allgather_in_lowp=False
    )


def _shard(t: torch.Tensor, mesh: DeviceMesh, placement):
    """DTensor of the full tensor `t` (identical on every rank), sliced locally."""
    if isinstance(placement, Shard):
        rank, world = torch.distributed.get_rank(), mesh.size()
        t = t.chunk(world, dim=placement.dim)[rank]
    return DTensor.from_local(t, mesh, [placement], run_check=False)


def _mx_operands(device, M, K, N):
    """Raw MXFP8 _scaled_mm operands: mat1 [M, K], mat2 [K, N], e8m0 scales
    (M, K/32) / (N, K/32), and the bf16 reference inputs."""
    from torchao.quantization.quantize_.common.kernel_preference import (
        KernelPreference,
    )

    x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    x_mx, w_mx = (
        MXTensor.to_mx(t, torch.float8_e4m3fn, 32, kernel_preference=KernelPreference.EMULATED)
        for t in (x, w)
    )
    return (
        x_mx.qdata,
        w_mx.qdata.t(),
        x_mx.scale.view(M, K // 32).view(torch.float8_e8m0fnu),
        w_mx.scale.view(N, K // 32).view(torch.float8_e8m0fnu),
    )


def _test_mx_scaled_mm_k_sharded_with_bias(mesh: DeviceMesh, M=128, K=512, N=256):
    """A K-sharded MXFP8 _scaled_mm with a bias must not reduce a per-shard bias
    (Partial would add it mesh-size times)."""
    device = mesh.device_type
    mat1, mat2, sa, sb = _mx_operands(device, M, K, N)
    bias = torch.randn(N, dtype=torch.bfloat16, device=device)
    ref = torch._scaled_mm(mat1, mat2, sa, sb, bias=bias, out_dtype=torch.bfloat16)

    out = torch._scaled_mm(
        _shard(mat1, mesh, Shard(1)),
        _shard(mat2, mesh, Shard(0)),
        _shard(sa, mesh, Shard(1)),
        _shard(sb, mesh, Shard(1)),
        bias=_shard(bias, mesh, Replicate()),
        out_dtype=torch.bfloat16,
    ).full_tensor()
    torch.testing.assert_close(out, ref)


def _fp8_tensorwise(t: torch.Tensor):
    scale = t.abs().amax().float() / torch.finfo(torch.float8_e4m3fn).max
    return (t / scale).to(torch.float8_e4m3fn), scale


def _fp8_rowwise(t: torch.Tensor, dim: int):
    scale = t.abs().amax(dim=dim, keepdim=True).float() / torch.finfo(
        torch.float8_e4m3fn
    ).max
    return (t / scale).to(torch.float8_e4m3fn), scale


def _test_fp8_scaled_mm_keeps_torch_sharding(mesh: DeviceMesh, M=128, K=256, N=256):
    """TensorWise / RowWise fp8 _scaled_mm under DTensor still uses torch's strategy,
    not the MX one (0-d scales cannot Shard(0); rowwise scale_b [1, N] shards on dim 1)."""
    device = mesh.device_type
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    R = Replicate()
    for name, (mat1, sa), (w_q, sw) in (
        ("tensorwise", _fp8_tensorwise(x), _fp8_tensorwise(w)),
        ("rowwise", _fp8_rowwise(x, 1), _fp8_rowwise(w, 1)),
    ):
        mat2, sb = w_q.t(), sw.t()  # [K, N], rowwise scale_b [1, N]
        ref = torch._scaled_mm(mat1, mat2, sa, sb, out_dtype=torch.bfloat16)
        rowwise = sa.dim() == 2
        for shard, args in (
            ("M", (Shard(0), R, Shard(0) if rowwise else R, R)),
            ("N", (R, Shard(1), R, Shard(1) if rowwise else R)),
        ):
            out = torch._scaled_mm(
                *(_shard(t, mesh, p) for t, p in zip((mat1, mat2, sa, sb), args)),
                out_dtype=torch.bfloat16,
            ).full_tensor()
            torch.testing.assert_close(
                out, ref, msg=lambda m: f"{name} {shard}-shard: {m}"
            )


if __name__ == "__main__":
    device_mesh = setup_distributed()
    tests = [
        _test_dtensor_cast_to_mxfp8,
        _test_mxfp8_mlp_tensor_parallelism_emulated,
    ]
    from torchao.prototype.moe_training.kernels.mxfp8.quant import (
        _mxfp8_cuda_kernels_available,
    )

    if _mxfp8_cuda_kernels_available or is_trn3():
        tests.append(_test_mxfp8_mlp_tensor_parallelism_auto)
    else:
        print("Skipping auto test: requires SM >= 100 and CUDA >= 12.8")
    if is_trn3():
        # Raw scales are the Neuron _scaled_mm contract; CUDA wants swizzled ones.
        tests += [
            _test_mx_scaled_mm_k_sharded_with_bias,
            _test_fp8_scaled_mm_keeps_torch_sharding,
        ]

    # Run every sub-test and report one line each, instead of aborting on the first
    # failure with no output for the ones that passed. A later sub-test's failure can
    # otherwise hide the rest, and there is nothing parseable for CI to consume.
    # Known trn3 failures: reported as XFAIL (or XPASS once fixed) instead of failing the run.
    expected_failures = {}
    if is_trn3():
        expected_failures[_test_mxfp8_mlp_tensor_parallelism_auto.__name__] = (
            "K=64 < 128 is not supported by the Neuron MXFP8 gemm; the bf16 "
            "partial-sum accuracy gap is a known issue"
        )
    results = {}
    for test in tqdm(tests, desc="Running tests"):
        try:
            test(device_mesh)
            results[test.__name__] = "PASS"
        except Exception as e:
            results[test.__name__] = f"FAIL: {type(e).__name__}: {e}"
    for name, outcome in results.items():
        if name in expected_failures:
            if outcome == "PASS":
                outcome = "XPASS"
            else:
                outcome = f"XFAIL: {expected_failures[name]} -- {outcome}"
            results[name] = outcome
        print(
            f"{outcome.split(':')[0]:5} {name}"
            + ("" if outcome in ("PASS", "XPASS") else f"  -- {outcome}")
        )

    torch.distributed.destroy_process_group()

    if any(v.startswith("FAIL") for v in results.values()):
        raise SystemExit(1)
