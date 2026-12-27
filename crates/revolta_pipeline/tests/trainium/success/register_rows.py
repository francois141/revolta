import nki
import nki.isa as nisa
import nki.language as nl


# A row count and a start row loaded into registers: `count - 1 >> 1` is 1 for a count of
# 3, so rows 1 to 3 of `x` land in the first three rows, and the last stays zero.
@nki.jit
def kernel(x, count):
    rows_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows_sbuf, src=count)
    start_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=start_sbuf, data=rows_sbuf, op0=nl.add, operand0=-1, op1=nl.right_shift, operand1=1
    )
    rows = nisa.register_alloc()
    nisa.register_load(rows, rows_sbuf)
    start = nisa.scalar_load(start_sbuf)

    tile = nl.ndarray((4, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.memset(tile, 0.0)
    nisa.dma_copy(
        dst=tile.ap([[2, rows], [1, 2]]),
        src=x.ap([[2, rows], [1, 2]], scalar_offset=start, indirect_dim=0),
    )
    out = nl.ndarray((4, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tile)
    return out
