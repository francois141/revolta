import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa import constants


# DMAs at run-time rows, returned together: `gathered` reads rows 5 and 2 of `x` (row 7 is
# out of bounds, and skipped), `window` two rows from row 3, `scattered` puts row 1 of `x`
# at 2 and row 0 at 0, over rows 3 to 5.
@nki.jit
def kernel(x, rows, start, places, dtype: nl.DType | None = None):
    row = nl.ndarray((3, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=rows, priority=1)
    tile = nl.ndarray((3, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=tile,
        src=x.ap([[2, 3], [1, 2]], vector_offset=row, indirect_dim=0),
        oob_mode=constants.oob_mode.skip,
    )
    gathered = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=gathered[0:1, :], src=tile[0:1, :])
    nisa.dma_copy(dst=gathered[1:2, :], src=tile[2:3, :])

    first = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=first, src=start)
    span = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=span, src=x.ap([[2, 2], [1, 2]], scalar_offset=first))
    window = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=window, src=span)

    place = nl.ndarray((2, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=place, src=places)
    pair = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=pair, src=x[0:2, :])
    scattered = nl.ndarray((3, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=scattered, src=x[3:6, :])
    nisa.dma_copy(dst=scattered.vector_select(0, place), src=pair)
    return gathered, window, scattered
