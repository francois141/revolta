import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(x):
    tile = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    out = nl.ndarray((3, 1), dtype=x.dtype, buffer=nl.shared_hbm)
    for row, op in ((0, nl.log), (1, nl.sign), (2, nl.silu_dx)):
        result = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
        nisa.activation(dst=result, op=op, data=tile)
        nisa.dma_copy(dst=out[row : row + 1, :], src=result)
    return out
