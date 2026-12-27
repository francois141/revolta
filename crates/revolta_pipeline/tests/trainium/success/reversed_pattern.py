import nki
import nki.isa as nisa
import nki.language as nl


# `flipped` holds each row of `a` back to front, read through a negative step; `rows`
# holds `a`'s rows in reverse order, written through one.
@nki.jit
def kernel(a, rows):
    t = nl.ndarray((2, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=a.ap([[3, 2], [-1, 3]], offset=2))
    flipped = nl.ndarray((2, 3), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=flipped, src=t)
    u = nl.ndarray((2, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=u, src=a)
    nisa.dma_copy(dst=rows.ap([[-3, 2], [1, 3]], offset=3), src=u)
    return flipped
