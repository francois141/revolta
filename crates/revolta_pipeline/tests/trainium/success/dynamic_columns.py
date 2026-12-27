import nki
import nki.isa as nisa
import nki.language as nl


# Each core copies its own column of `x` at a run-time start row into one shared output,
# and its first row into row 0: the cores' DMAs touch disjoint elements, though each may
# reach any row.
@nki.jit
def kernel(x, start):
    column = nl.program_id(0)
    first = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=first, src=start)
    tile = nl.ndarray((2, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=tile,
        src=x.ap([[2, 2], [1, 1]], offset=column, scalar_offset=first, indirect_dim=0),
    )
    out = nl.ndarray((3, 2), dtype=x.dtype, buffer=nl.shared_hbm, name="out")
    nisa.dma_copy(dst=out[0:1, column : column + 1], src=tile[0:1, :])
    nisa.dma_copy(
        dst=out.ap([[2, 2], [1, 1]], offset=column, scalar_offset=first, indirect_dim=0),
        src=tile,
    )
    return out
