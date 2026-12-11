"""torch.autograd wrapper around the day-63 CUDA Switch MoE forward/backward kernels."""
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
_ext = load(
    "switch_moe_train_ext",
    sources=[str(HERE / "binding.cpp"), str(HERE / "switch_moe.cu")],
    verbose=True,
)


class SwitchMoEFunction(torch.autograd.Function):
    """out, aux_loss, expert_index, slot = f(x, w_gate, b_gate, w1, b1, w2, b2, capacity_factor)."""

    @staticmethod
    def forward(ctx, x, w_gate, b_gate, w1, b1, w2, b2, capacity_factor):
        out, aux, expert_index, slot, probs, gate, counts, expert_in, pre, hidden, expert_out = _ext.forward(
            x.contiguous(),
            w_gate.contiguous(),
            b_gate.contiguous(),
            w1.contiguous(),
            b1.contiguous(),
            w2.contiguous(),
            b2.contiguous(),
            capacity_factor,
        )
        ctx.save_for_backward(
            x, w_gate, w1, w2, probs, expert_index, gate, slot, counts, expert_in, pre, hidden, expert_out
        )
        ctx.mark_non_differentiable(expert_index, slot)
        return out, aux, expert_index, slot

    @staticmethod
    def backward(ctx, grad_out, grad_aux, _grad_expert_index, _grad_slot):
        x, w_gate, w1, w2, probs, expert_index, gate, slot, counts, expert_in, pre, hidden, expert_out = (
            ctx.saved_tensors
        )
        dx, dw_gate, db_gate, dw1, db1, dw2, db2 = _ext.backward(
            grad_out.contiguous(),
            grad_aux.contiguous(),
            x.contiguous(),
            w_gate.contiguous(),
            w1.contiguous(),
            w2.contiguous(),
            probs,
            expert_index,
            gate,
            slot,
            counts,
            expert_in,
            pre,
            hidden,
            expert_out,
        )
        return dx, dw_gate, db_gate, dw1, db1, dw2, db2, None


class CudaSwitchMoE(nn.Module):
    """Trainable Switch layer backed by the CUDA kernels (fp32, CUDA tensors only).

    forward(x) -> (out, aux_loss); train on `task_loss + 0.01 * aux_loss`.
    """

    def __init__(self, dim: int, num_experts: int, mult: int = 4, capacity_factor: float = 1.25) -> None:
        super().__init__()
        hidden = dim * mult
        self.capacity_factor = capacity_factor
        self.w_gate = nn.Parameter(torch.randn(num_experts, dim) / dim**0.5)
        self.b_gate = nn.Parameter(torch.zeros(num_experts))
        self.w1 = nn.Parameter(torch.randn(num_experts, hidden, dim) / dim**0.5)
        self.b1 = nn.Parameter(torch.zeros(num_experts, hidden))
        self.w2 = nn.Parameter(torch.randn(num_experts, dim, hidden) / hidden**0.5)
        self.b2 = nn.Parameter(torch.zeros(num_experts, dim))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out, aux, _, _ = SwitchMoEFunction.apply(
            x, self.w_gate, self.b_gate, self.w1, self.b1, self.w2, self.b2, self.capacity_factor
        )
        return out, aux
