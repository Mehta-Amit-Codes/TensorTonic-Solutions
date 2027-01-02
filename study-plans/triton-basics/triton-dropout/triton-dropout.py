import torch
import triton
import triton.language as tl


@triton.jit
def dropout_kernel(
    x_ptr, mask_ptr, out_ptr,
    n, p,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n                                              # tail mask: partial tiles never read or write out of bounds
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    keep = tl.load(mask_ptr + offs, mask=m, other=0.0)
    scale = 1.0 / (1.0 - p)                                   # inverted-dropout scale
    tl.store(out_ptr + offs, x * keep * scale, mask=m)


def solve(x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, p: float) -> None:
    """
    Launch the dropout kernel: 1D grid over the input vector.
    """
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    dropout_kernel[grid](
        x, mask, out,
        n, p,
        BLOCK_SIZE=BLOCK_SIZE,
    )