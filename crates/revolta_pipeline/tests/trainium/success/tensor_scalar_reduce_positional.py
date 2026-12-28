import nki
import nki.isa as nisa
import nki.language as nl


# A tensor_scalar_reduce given its dst by position: each row's maximum of 2x.
@nki.jit
def kernel(x):
    tile = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    scaled = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    row_max = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(
        scaled,
        data=tile,
        op0=nl.multiply,
        operand0=2.0,
        reduce_op=nl.maximum,
        reduce_res=row_max,
    )
    out = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=row_max)
    return out
