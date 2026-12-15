"""Correctness, gradient and bandwidth test for the fused SwiGLU CUDA kernels.

Run on a machine with an NVIDIA GPU and nvcc:  python test.py
"""
import sys

import torch
import torch.nn.functional as F

from swiglu_op import CudaSwiGLUMLP, swiglu

DEVICE = "cuda"


def reference_swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def aligned_input(rows, two_h, misalign):
    """float32 (rows, two_h) tensor whose data pointer is `misalign` floats off a 16-byte boundary."""
    base = torch.randn(rows * two_h + 4, device=DEVICE) * 3.0
    return base[misalign : misalign + rows * two_h].view(rows, two_h)


failures = []

# ------------------------------------------------------------ forward + backward vs autograd
# (rows, H, misalign): H % 4 != 0 and misaligned pointers exercise the scalar fallback.
CASES = [
    (1, 4, 0),
    (3, 7, 0),
    (257, 30, 0),
    (1000, 1001, 0),
    (64, 128, 0),  # fully vectorised path
    (64, 128, 1),  # misaligned base pointer -> scalar path
    (4096, 1024, 0),
    (5, 2048, 3),
]
for rows, hidden, misalign in CASES:
    label = f"rows={rows} H={hidden} misalign={misalign}"
    x = aligned_input(rows, 2 * hidden, misalign)
    upstream = torch.randn(rows, hidden, device=DEVICE)

    x_ref = x.clone().requires_grad_()
    out_ref = reference_swiglu(x_ref)
    (out_ref * upstream).sum().backward()

    x_cuda = x.clone().requires_grad_()
    out = swiglu(x_cuda)
    (out * upstream).sum().backward()
    torch.cuda.synchronize()

    checks = {
        "forward": torch.allclose(out, out_ref, atol=1e-4, rtol=1e-4),
        "backward": torch.allclose(x_cuda.grad, x_ref.grad, atol=1e-4, rtol=1e-4),
        "finite": bool(torch.isfinite(out).all() and torch.isfinite(x_cuda.grad).all()),
    }
    bad = [name for name, ok in checks.items() if not ok]
    detail = f"fwd|diff|={(out - out_ref).abs().max().item():.1e} bwd|diff|={(x_cuda.grad - x_ref.grad).abs().max().item():.1e}"
    print(f"{'FAIL' if bad else 'PASS'}  {label}  {detail}" + (f"  bad: {bad}" if bad else ""))
    if bad:
        failures.append((label, bad))

# ------------------------------------------------------------ extreme values stay finite
extreme = torch.tensor([[-1000.0, -88.0, 0.0, 88.0, 1000.0, 1.0, 2.0, 3.0, -1.0, 5.0]], device=DEVICE)
extreme_out = swiglu(extreme.clone().requires_grad_())
print(f"{'PASS' if torch.isfinite(extreme_out).all() else 'FAIL'}  extreme inputs finite: {extreme_out.tolist()}")
if not torch.isfinite(extreme_out).all():
    failures.append(("extreme", ["non-finite"]))

# ------------------------------------------------------------ 3-D input and the MLP module
x3 = torch.randn(2, 5, 64, device=DEVICE)
if not torch.allclose(swiglu(x3), reference_swiglu(x3), atol=1e-5):
    failures.append(("3-D input", ["forward"]))

torch.manual_seed(0)
mlp = CudaSwiGLUMLP(dim=64, hidden=96).to(DEVICE)
tokens = torch.randn(50, 64, device=DEVICE)
ref_out = mlp.down(reference_swiglu(mlp.gate_up(tokens)))
mlp_out = mlp(tokens)
mlp_out.square().mean().backward()
grads_cuda = [p.grad.clone() for p in mlp.parameters()]
mlp.zero_grad()
ref_out.square().mean().backward()
grads_ref = [p.grad.clone() for p in mlp.parameters()]
mlp_ok = torch.allclose(mlp_out, ref_out, atol=1e-5) and all(
    torch.allclose(a, b, atol=1e-5, rtol=1e-4) for a, b in zip(grads_cuda, grads_ref)
)
print(f"{'PASS' if mlp_ok else 'FAIL'}  CudaSwiGLUMLP output and parameter grads match the reference")
if not mlp_ok:
    failures.append(("mlp", ["output/grads"]))


# ------------------------------------------------------------ bandwidth
def time_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


print("\n" + "=" * 70)
print("Timing (ms) and effective bandwidth, fp32")
print("=" * 70)
for rows, hidden in [(8192, 2048), (8192, 4096)]:
    x = torch.randn(rows, 2 * hidden, device=DEVICE)
    dout = torch.randn(rows, hidden, device=DEVICE)
    fwd_bytes = rows * 3 * hidden * 4  # read gate+up, write out
    bwd_bytes = rows * 5 * hidden * 4  # read dout+gate+up, write dgate+dup

    t_ref_f = time_ms(lambda: reference_swiglu(x))
    t_cuda_f = time_ms(lambda: swiglu(x))
    xg = x.clone().requires_grad_()
    out_g = reference_swiglu(xg)
    t_ref_b = time_ms(lambda: torch.autograd.grad(out_g, xg, dout, retain_graph=True))
    xc = x.clone().requires_grad_()
    out_c = swiglu(xc)
    t_cuda_b = time_ms(lambda: torch.autograd.grad(out_c, xc, dout, retain_graph=True))

    print(f"rows={rows} H={hidden}")
    print(f"  forward : pytorch {t_ref_f:.3f}  cuda {t_cuda_f:.3f}  speedup {t_ref_f / t_cuda_f:.2f}x"
          f"  ({fwd_bytes / (t_cuda_f * 1e6):.0f} GB/s)")
    print(f"  backward: pytorch {t_ref_b:.3f}  cuda {t_cuda_b:.3f}  speedup {t_ref_b / t_cuda_b:.2f}x"
          f"  ({bwd_bytes / (t_cuda_b * 1e6):.0f} GB/s)")

if failures:
    print("\nFAILED:", failures)
    sys.exit(1)
print("\nAll checks passed.")
