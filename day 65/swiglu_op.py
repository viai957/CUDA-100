"""torch.autograd wrapper and a drop-in SwiGLU MLP around the day-65 CUDA kernels."""
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
_ext = load(
    "swiglu_ext",
    sources=[str(HERE / "binding.cpp"), str(HERE / "swiglu.cu")],
    verbose=True,
)


class SwiGLUFunction(torch.autograd.Function):
    """(..., 2H) packed [gate | up]  ->  (..., H) = silu(gate) * up."""

    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        x = x.contiguous()
        ctx.save_for_backward(x)
        return _ext.forward(x)

    @staticmethod
    def backward(ctx, grad_out: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        return _ext.backward(grad_out.contiguous(), x)


def swiglu(x: Tensor) -> Tensor:
    return SwiGLUFunction.apply(x)


class CudaSwiGLUMLP(nn.Module):
    """down(swiglu(gate_up(x))) with a single fused gate/up projection."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(swiglu(self.gate_up(x)))
