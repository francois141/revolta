import nki
import nki.isa as nisa
import nki.language as nl


# `out` holds `x`, whose contents the call gives: negative integers included.
@nki.jit
def kernel(x):
    tile = nl.ndarray((1, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    out = nl.ndarray((1, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tile)
    return out
