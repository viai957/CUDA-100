"""Correctness + timing for the CUDA Switch MoE layer against a PyTorch reference.

Run on a machine with an NVIDIA GPU and nvcc:  python test.py
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
sources = [str(HERE / "binding.cpp"), str(HERE / "switch_moe.cu")]
switch = load("switch_moe_ext", sources=sources, verbose=True)
print("Custom CUDA extension loaded.")

DEVICE = "cuda"


def reference_switch_moe(x, w_gate, b_gate, w1, b1, w2, b2, capacity_factor):
    """Same math as SwitchRouter + SwitchMoE in the PyTorch notebook (dropout off)."""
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
    return out, aux_loss, expert_index, keep, capacity


def make_problem(tokens, dim, hidden, experts, seed):
    """Random inputs, re-seeded until no token has a near-tied top-2 router score.

    A near tie could flip between this and the CUDA kernel's accumulation order, which
    would change routing (and everything downstream) for reasons that are not bugs.
    """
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
    return x, w_gate, b_gate, w1, b1, w2, b2


CONFIGS = [
    # tokens, dim, hidden, experts, capacity_factor
    (256, 64, 256, 4, 1.25),
    (1000, 40, 100, 5, 1.0),  # sizes that are not multiples of the 16x16 tile / 256 threads
    (2048, 128, 512, 8, 1.0),  # forces dropped tokens
    (512, 32, 128, 32, 2.0),  # max experts
    (777, 48, 192, 3, 0.5),  # heavy dropping
    (64, 16, 64, 1, 1.0),  # single expert
]

failures = []
for tokens, dim, hidden, experts, cf in CONFIGS:
    label = f"T={tokens} D={dim} H={hidden} E={experts} cf={cf}"
    args = make_problem(tokens, dim, hidden, experts, seed=0)

    ref_out, ref_aux, ref_idx, ref_keep, capacity = reference_switch_moe(*args, cf)
    out, aux, idx, slot = switch.switch_moe(*args, cf)
    torch.cuda.synchronize()

    kept = slot < capacity
    checks = {
        "expert_index": torch.equal(idx.long(), ref_idx),
        "keep mask": torch.equal(kept, ref_keep),
        "output": torch.allclose(out, ref_out, atol=2e-3, rtol=2e-3),
        "aux loss": torch.allclose(aux, ref_aux, rtol=1e-4, atol=1e-6),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    detail = f"max|diff|={(out - ref_out).abs().max().item():.2e} dropped={int((~kept).sum())}"
    print(f"{status}  {label}  {detail}")
    if status == "FAIL":
        failures.append((label, [name for name, ok in checks.items() if not ok]))


def time_ms(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


print("\n" + "=" * 60)
print("Timing (ms per forward, lower is better)")
print("=" * 60)
for tokens, dim, hidden, experts, cf in [(4096, 256, 1024, 8, 1.25), (16384, 512, 2048, 16, 1.25)]:
    args = make_problem(tokens, dim, hidden, experts, seed=1)
    t_ref = time_ms(lambda: reference_switch_moe(*args, cf))
    t_cuda = time_ms(lambda: switch.switch_moe(*args, cf))
    print(f"T={tokens} D={dim} H={hidden} E={experts}: pytorch {t_ref:.3f}  cuda {t_cuda:.3f}  "
          f"speedup {t_ref / t_cuda:.2f}x")

if failures:
    print("\nFAILED:", failures)
    sys.exit(1)
print("\nAll correctness checks passed.")
