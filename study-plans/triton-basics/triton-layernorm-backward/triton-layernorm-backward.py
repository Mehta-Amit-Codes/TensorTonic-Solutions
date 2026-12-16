import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_bwd_kernel(
    x_ptr, gamma_ptr, dy_ptr,
    dx_ptr, dgamma_ptr, dbeta_ptr,
    stride_x_row, stride_dy_row, stride_dx_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Masked loads: tail lanes read 0.0, so they add nothing to any sum below.
    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy_row + offs, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Recompute forward statistics for this row.
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)          # zero the tail so it doesn't pollute the variance
    var = tl.sum(xc * xc, axis=0) / N           # population variance
    rstd = 1.0 / tl.sqrt(var + eps)
    xhat = xc * rstd                            # exactly 0 on masked lanes

    # Backward: two row reductions, then dx.
    dyn = dy * gamma                            # 0 on masked lanes because gamma was loaded as 0
    c1 = tl.sum(dyn, axis=0) / N
    c2 = tl.sum(dyn * xhat, axis=0) / N
    dx = rstd * (dyn - c1 - xhat * c2)
    tl.store(dx_ptr + row * stride_dx_row + offs, dx, mask=mask)

    # Cross-row reductions via atomics (buffers are pre-zeroed on the host).
    tl.atomic_add(dgamma_ptr + offs, dy * xhat, mask=mask)
    tl.atomic_add(dbeta_ptr + offs, dy, mask=mask)


def solve(
    x: torch.Tensor, gamma: torch.Tensor, dy: torch.Tensor,
    dx_out: torch.Tensor, dgamma_out: torch.Tensor, dbeta_out: torch.Tensor,
    eps: float,
) -> None:
    """Launch the LayerNorm backward kernel: one program per row, atomic reductions for dgamma and dbeta."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    dgamma_out.zero_()
    dbeta_out.zero_()
    grid = (M,)
    layernorm_bwd_kernel[grid](
        x, gamma, dy,
        dx_out, dgamma_out, dbeta_out,
        x.stride(0), dy.stride(0), dx_out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )