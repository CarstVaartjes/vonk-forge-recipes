"""Local addition (nemotron-image): relu(x)^2 in one Triton kernel instead of relu + square (two kernels a call)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _relu2_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m).to(tl.float32)
    x = tl.maximum(x, 0.0)
    tl.store(o_ptr + offs, (x * x).to(o_ptr.dtype.element_ty), mask=m)


def relu2(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    if not (x.is_contiguous() and out.is_contiguous()) or x.numel() != out.numel():
        return torch.square(torch.relu(x), out=out)
    n = x.numel()
    if n:
        _relu2_kernel[(triton.cdiv(n, 1024),)](x, out, n, BLOCK=1024)
    return out
