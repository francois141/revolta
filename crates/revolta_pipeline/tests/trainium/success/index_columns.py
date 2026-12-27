import nki
import nki.isa as nisa
import nki.language as nl


# A gather of 256 rows by a [128, 2] index tile, read a column at a time as `nki.simulate`
# reads it: partition p of `out` holds the rows that index elements [2p % 128, 2p // 128] and
# [(2p + 1) % 128, (2p + 1) // 128] name.
@nki.jit
def kernel(x, rows):
    index = nl.ndarray((128, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=index, src=rows)
    tile = nl.ndarray((128, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x.ap([[1, 256], [1, 1]], 0, vector_offset=index, indirect_dim=0))
    out = nl.ndarray((128, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tile)
    return out
