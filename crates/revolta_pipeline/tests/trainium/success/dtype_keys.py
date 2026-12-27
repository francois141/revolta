import nki
import nki.isa as nisa
import nki.language as nl

# NKI's dtypes are strings: a table keyed by `nl` dtypes answers for a tensor's dtype and for
# its name, so a float32 `x` copies 4 columns and leaves the last 2 zero.
WIDTHS = {nl.bfloat16: 2, nl.float32: 4}


@nki.jit
def kernel(x):
    width = WIDTHS.get(x.dtype, 0)
    assert WIDTHS["float32"] == width and str(x.dtype) == "float32"
    tile = nl.ndarray((1, 6), dtype="float32", buffer=nl.sbuf)
    nisa.memset(tile, 0.0)
    nisa.dma_copy(dst=tile[:, 0:width], src=x[:, 0:width])
    out = nl.ndarray((1, 6), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tile)
    return out
