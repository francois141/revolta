import nki
import nki.isa as nisa
import nki.language as nl


# Two rows of `x` from the row `start` holds, under oob_mode.skip: from row 3 of 4, the
# second row is past the end and skipped, as nki.simulate skips it.
@nki.jit
def kernel(x, start):
    first = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=first, src=start)
    rows = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.memset(rows, 0.0)
    nisa.dma_copy(
        dst=rows,
        src=x.ap([[2, 2], [1, 2]], scalar_offset=first, indirect_dim=0),
        oob_mode=nisa.oob_mode.skip,
    )
    out = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=rows)
    return out
