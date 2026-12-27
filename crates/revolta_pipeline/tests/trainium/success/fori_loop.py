import nki
import nki.isa as nisa
import nki.language as nl


# A rolled loop: its body, traced once, declares `tile` once and runs at each iteration
# value, `out` row `i` copied from `x` row `2 * i + 1`.
@nki.jit
def kernel(x):
    out = nl.ndarray((4, 2), dtype=x.dtype, buffer=nl.shared_hbm)

    def body(i):
        tile = nl.ndarray((1, 2), dtype=x.dtype, buffer=nl.sbuf)
        row = x.ap([[2, 1], [1, 2]], 0, scalar_offset=2 * i + 1, indirect_dim=0)
        nisa.dma_copy(dst=tile, src=row)
        nisa.dma_copy(
            dst=out.ap([[2, 1], [1, 2]], 0, scalar_offset=i, indirect_dim=0), src=tile
        )

    nl.fori_loop(0, 4, body)
    return out
