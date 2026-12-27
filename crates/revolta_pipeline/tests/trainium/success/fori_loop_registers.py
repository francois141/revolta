import nki
import nki.isa as nisa
import nki.language as nl


# A rolled loop whose trip count is a register and whose row is an integer function of the
# iteration value and a register: for a count of 3 and a start of 1, `out` rows 0 to 2 copy
# `x` rows 1, 3 and 4, the last trip moved back by `(i + 1) // trips`.
@nki.jit
def kernel(x, count):
    count_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=count_sbuf, src=count)
    start_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=start_sbuf, data=count_sbuf, op0=nl.add, operand0=-2)
    trips = nisa.register_alloc()
    nisa.register_load(trips, count_sbuf)
    start = nisa.scalar_load(start_sbuf)
    out = nl.ndarray((3, 2), dtype=x.dtype, buffer=nl.shared_hbm)

    def body(i):
        row = start + i * 2 - (i + 1) // trips
        tile = nl.ndarray((1, 2), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=x.ap([[2, 1], [1, 2]], 0, scalar_offset=row, indirect_dim=0))
        nisa.dma_copy(
            dst=out.ap([[2, 1], [1, 2]], 0, scalar_offset=i, indirect_dim=0), src=tile
        )

    nl.fori_loop(0, trips, body)
    return out
