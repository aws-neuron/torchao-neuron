# Neuron fused MXFP8 linear

Fused MXFP8 dense-linear training on Trainium (trn3): bf16 operands go into a single
Neuron op that quantizes to MXFP8 internally and runs the scaled matmul. Lives in
`torchao.prototype.mx_formats.neuron_mxfp8`; the kernel is chosen by
`NeuronMXFP8BackendOptions`.

The path is a **module swap**: a Linear's `forward` calls `neuron_fused_mx_linear`,
which runs the `_NeuronFusedMXFP8Linear` autograd Function. It is invoked from the module
forward rather than a tensor-subclass `__torch_function__`, so it is captured under
`torch.compile`.

## Usage

```python
import torch
from torchao.prototype.mx_formats.neuron_mxfp8 import (
    neuron_fused_mx_linear,
    NeuronMXFP8BackendOptions,
    NkiKernelOptions,
    NeuronLowering,
    QuantScheme,
)

opts = NeuronMXFP8BackendOptions(            # optional; tunes the kernel
    lowering=NeuronLowering.NKI,            # NKI (default) or MLIR
    nki=NkiKernelOptions(
        quant_scheme=QuantScheme.WRAPX,     # 1x32 (default) or wrapX
        fused_backward=False,               # default; True is opt-in
    ),
)

# input @ weight.T (+ bias), fused quantize + scaled matmul, autograd-aware.
out = neuron_fused_mx_linear(input, weight, bias, opts, tuned_configs=None)
```

In torchtitan, recipes use torchtitan's `MXFP8LinearConverter` with `backend_options`;
on Neuron it swaps matching decoder linears to `NeuronMXFP8FusedLinear` (in
`torchtitan_neuron`), which calls this in its forward.

## Quant schemes

- `1x32`: 32 consecutive elements on the contraction dim form a quantization group. The
  swizzle is done with the PE engine or a tensor copy on SBUF.
- `wrapX`: quantization groups are formed by splitting the tile's contraction dim into 4
  and taking the first 8 elements from each quadrant. The swizzle is done by the fast DMA
  transpose directly through the DMA engine.

## How options affect dispatch

`resolve_backend_options` turns `NeuronMXFP8BackendOptions` into the scalar op args used
by the autograd Function:

| option | effect |
|---|---|
| `lowering=NKI` | forward `neuron::fused_quantize_mx_scaled_mm_nki` |
| `lowering=MLIR` | forward `neuron::fused_quantize_mx_scaled_mm` (block_scaled_dot) |
| `nki.quant_scheme` | `1x32` (default) or `wrapX`, see above |
| `nki.disable_dma_transpose=True` | transpose via dma_copy + nc_transpose (PE) instead of a DMA transpose; 1x32 only (rejected with wrapX) |
| `nki.fused_backward` (default `False`, opt-in, NKI only) | `True` fuses the two backward matmuls (dX, dW) into one fused backward kernel call (requires K % 128 == 0); `False` (or MLIR) runs them as two calls to the forward op |
| `tuned_configs=<path>` (argument, not an option) | tuned matmul_mxfp8 config JSON, threaded to the NKI ops |
