import nki
import nki.isa as nisa
import nki.language as nl


# `picked` keeps `x` where `keep` is nonzero, else -5, with each row's maximum in `top`;
# `offsets` holds column - row, an iota with a negative channel multiplier.
@nki.jit
def kernel(x, keep):
    flags = nl.ndarray((2, 3), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.dma_copy(dst=flags, src=keep)
    data = nl.ndarray((2, 3), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=data, src=x)
    chosen = nl.ndarray((2, 3), dtype=nl.float32, buffer=nl.sbuf)
    best = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.select_reduce(
        chosen,
        flags,
        data,
        -5.0,
        reduce_res=best,
        reduce_cmd=nisa.reduce_cmd.reset_reduce,
        reduce_op=nl.maximum,
    )
    columns = nl.ndarray((2, 3), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(columns, [[1, 3]], 0, channel_multiplier=-1)
    picked = nl.ndarray((2, 3), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=picked, src=chosen)
    top = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=top, src=best)
    offsets = nl.ndarray((2, 3), dtype=nl.int32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=offsets, src=columns)
    return picked, top, offsets
