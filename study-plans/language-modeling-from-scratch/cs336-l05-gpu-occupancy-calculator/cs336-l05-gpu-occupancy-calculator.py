def gpu_occupancy(
    threads_per_block: int, registers_per_thread: int, shared_mem_per_block: int,
    max_threads_per_sm: int, max_warps_per_sm: int, max_blocks_per_sm: int,
    max_registers_per_sm: int, max_shared_mem_per_sm: int, warp_size: int = 32,
) -> dict:
    """
    Returns a dict: blocks_per_sm (int), resident_warps (int), occupancy (float).
    """
    w = (threads_per_block + warp_size - 1) // warp_size   # ceil without floats
    eff_threads = w * warp_size

    b = min(
        max_threads_per_sm // eff_threads,
        max_warps_per_sm // w,
        max_blocks_per_sm,
    )

    regs_per_block = registers_per_thread * eff_threads
    if regs_per_block > 0:
        b = min(b, max_registers_per_sm // regs_per_block)

    if shared_mem_per_block > 0:
        b = min(b, max_shared_mem_per_sm // shared_mem_per_block)

    resident_warps = b * w
    occupancy = resident_warps / max_warps_per_sm

    return {
        "blocks_per_sm": int(b),
        "resident_warps": int(resident_warps),
        "occupancy": float(occupancy),
    }
