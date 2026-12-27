import nki
import nki.isa as nisa
import nki.language as nl


# `nonzero_with_count` over 17 partitions of `x`, of which it reads and writes 0 and 16 only.
@nki.jit
def kernel(x):
    tile = nl.ndarray((17, 4), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    found = nl.ndarray((17, 5), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=found, src=tile, index_offset=2, padding_val=-1)
    out = nl.ndarray((2, 5), dtype=nl.int32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:1, :], src=found[0:1, :])
    nisa.dma_copy(dst=out[1:2, :], src=found[16:17, :])
    return out
