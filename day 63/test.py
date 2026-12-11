"""Gradient check of the CUDA Switch MoE backward against PyTorch autograd, plus a training run.

Run on a machine with an NVIDIA GPU and nvcc:  python test.py
"""
import math
import sys

import torch
import torch.nn.functional as F

from switch_moe_op import CudaSwitchMoE, SwitchMoEFunction

DEVICE = "cuda"
GRAD_NAMES = ["x", "w_gate", "b_gate", "w1", "b1", "w2", "b2"]


def reference_switch_moe(x, w_gate, b_gate, w1, b1, w2, b2, capacity_factor):
    """Differentiable PyTorch version of the layer (same math as the notebook, dropout off)."""
    num_tokens = x.size(0)
    num_experts = w_gate.size(0)

    probs = F.softmax(x @ w_gate.T + b_gate, dim=-1)
    gate, expert_index = probs.max(dim=-1)

    capacity = math.ceil(capacity_factor * num_tokens / num_experts)
    assignment = F.one_hot(expert_index, num_experts)
    slot = ((assignment.cumsum(0) - 1) * assignment).sum(-1)
    keep = slot < capacity
    aux_loss = num_experts * (assignment.float().mean(0) * probs.mean(0)).sum()

    out = torch.zeros_like(x)
    for e in range(num_experts):
        ids = ((expert_index == e) & keep).nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            continue
        hidden = F.gelu(x[ids] @ w1[e].T + b1[e])
        out[ids] = (hidden @ w2[e].T + b2[e]) * gate[ids, None]
    return out, aux_loss, expert_index, keep


def make_problem(tokens, dim, hidden, experts, seed):
    """Random leaf tensors, re-seeded until no token has a near-tied top-2 router score."""
    for attempt in range(50):
        g = torch.Generator(device=DEVICE).manual_seed(seed + attempt)
        x = torch.randn(tokens, dim, device=DEVICE, generator=g)
        w_gate = torch.randn(experts, dim, device=DEVICE, generator=g) * 0.5
        b_gate = torch.randn(experts, device=DEVICE, generator=g) * 0.1
        w1 = torch.randn(experts, hidden, dim, device=DEVICE, generator=g) / math.sqrt(dim)
        b1 = torch.randn(experts, hidden, device=DEVICE, generator=g) * 0.1
        w2 = torch.randn(experts, dim, hidden, device=DEVICE, generator=g) / math.sqrt(hidden)
        b2 = torch.randn(experts, dim, device=DEVICE, generator=g) * 0.1
        if experts == 1:
            break
        top2 = F.softmax(x @ w_gate.T + b_gate, dim=-1).topk(2, dim=-1).values
        if (top2[:, 0] - top2[:, 1]).min() > 1e-4:
            break
    tensors = [x, w_gate, b_gate, w1, b1, w2, b2]
    return [t.clone().requires_grad_() for t in tensors], g


def grads_of(fn, tensors, upstream, aux_coef):
    for t in tensors:
        t.grad = None
    out, aux, *_ = fn(*tensors)
    ((out * upstream).sum() + aux_coef * aux).backward()
    return out.detach(), aux.detach(), [t.grad.clone() for t in tensors]


CONFIGS = [
    # tokens, dim, hidden, experts, capacity_factor
    (256, 64, 256, 4, 1.25),
    (1000, 40, 100, 5, 1.0),  # sizes that are not multiples of the tile / thread counts
    (2048, 128, 512, 8, 1.0),  # forces dropped tokens
    (512, 32, 128, 32, 2.0),  # max experts
    (777, 48, 192, 3, 0.5),  # heavy dropping
    (64, 16, 64, 1, 1.0),  # single expert
]

failures = []
for tokens, dim, hidden, experts, cf in CONFIGS:
    label = f"T={tokens} D={dim} H={hidden} E={experts} cf={cf}"
    tensors, gen = make_problem(tokens, dim, hidden, experts, seed=0)
    upstream = torch.randn(tokens, dim, device=DEVICE, generator=gen)
    aux_coef = 0.37

    ref_out, ref_aux, ref_grads = grads_of(
        lambda *a: reference_switch_moe(*a, cf), tensors, upstream, aux_coef
    )
    out, aux, grads = grads_of(
        lambda *a: SwitchMoEFunction.apply(*a, cf), tensors, upstream, aux_coef
    )
    torch.cuda.synchronize()

    bad = []
    if not torch.allclose(out, ref_out, atol=2e-3, rtol=2e-3):
        bad.append("out")
    if not torch.allclose(aux, ref_aux, rtol=1e-4, atol=1e-6):
        bad.append("aux")
    rel_errs = []
    for name, got, ref in zip(GRAD_NAMES, grads, ref_grads):
        rel = ((got - ref).abs().max() / (ref.abs().max() + 1e-9)).item()
        rel_errs.append(rel)
        if rel > 2e-3:
            bad.append(f"d{name}")
    status = "FAIL" if bad else "PASS"
    print(f"{status}  {label}  worst grad rel err={max(rel_errs):.2e}" + (f"  bad: {bad}" if bad else ""))
    if bad:
        failures.append((label, bad))


# ---------------------------------------------------------------- training run
print("\n" + "=" * 60)
print("Training a CudaSwitchMoE to regress a fixed random target")
print("=" * 60)
torch.manual_seed(0)
layer = CudaSwitchMoE(dim=64, num_experts=4, mult=2, capacity_factor=2.0).to(DEVICE)
opt = torch.optim.Adam(layer.parameters(), lr=3e-3)
x = torch.randn(512, 64, device=DEVICE)
target = torch.randn(512, 64, device=DEVICE)

losses = []
for step in range(1, 201):
    out, aux = layer(x)
    mse = F.mse_loss(out, target)
    opt.zero_grad()
    (mse + 0.01 * aux).backward()
    opt.step()
    losses.append(mse.item())
    if step == 1 or step % 50 == 0:
        print(f"step {step:3d}  mse {mse.item():.4f}  aux {aux.item():.3f}")
if not losses[-1] < 0.8 * losses[0]:
    failures.append(("training", [f"mse {losses[0]:.4f} -> {losses[-1]:.4f}"]))

if failures:
    print("\nFAILED:", failures)
    sys.exit(1)
print("\nAll gradient checks passed.")
