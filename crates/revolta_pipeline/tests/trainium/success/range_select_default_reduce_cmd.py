import nki
import nki.isa as nisa
import nki.language as nl


# A range_select given a reduce_res but no reduce_cmd resets its accumulator, NKI's default:
# each row's maximum over columns 0 and 1.
@nki.jit
def kernel(x):
    tile = nl.ndarray((2, 3), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    lower = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(lower, 0.0)
    upper = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(upper, 1.0)
    kept = nl.ndarray((2, 3), dtype=x.dtype, buffer=nl.sbuf)
    row_max = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.range_select(
        kept,
        tile,
        nl.greater_equal,
        nl.less_equal,
        lower,
        upper,
        reduce_res=row_max,
        reduce_op=nl.maximum,
    )
    out = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=row_max)
    return out
