import torch
import triton
import triton.language as tl


@triton.jit
def logsumexp_kernel(x_ptr, out_ptr, x_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                                            # one program per row
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols                                              # padded columns are masked out
    x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)                                             # row max (padding is -inf, so it never wins)
    m_safe = tl.where(m == float("-inf"), 0.0, m)                     # avoids inf - inf = NaN on an all -inf row
    e = tl.where(mask, tl.exp(x - m_safe), 0.0)                       # padded lanes contribute exactly 0
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + row, m_safe + tl.log(s))                       # add the max back after the log


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch logsumexp_kernel with one program per row.
    """
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    logsumexp_kernel[grid](
        x, out, x.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )