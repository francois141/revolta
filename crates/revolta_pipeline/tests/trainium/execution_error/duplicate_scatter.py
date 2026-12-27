import nki
import nki.isa as nisa
import nki.language as nl


# Rows 0 and `second` of `x` scattered to `out` at the rows `places` names.
@nki.jit
def kernel(x, places, second):
    place = nl.ndarray((2, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=place, src=places)
    pair = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=pair[0:1, :], src=x[0:1, :])
    nisa.dma_copy(dst=pair[1:2, :], src=x[second : second + 1, :])
    out = nl.ndarray((3, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=x)
    nisa.dma_copy(dst=out.vector_select(0, place), src=pair)
    return out
