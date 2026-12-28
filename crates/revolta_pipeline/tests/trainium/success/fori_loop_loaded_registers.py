import nki
import nki.isa as nisa
import nki.language as nl


# Each iteration loads its segment's start, length and destination from row `j` of `table`
# into registers, and an inner loop of that length copies the segment: rows (5, 1, 0) and
# (1, 2, 1) gather `x` rows 5, 1 and 2.
@nki.jit
def kernel(x, table):
    out = nl.ndarray((3, 1), dtype=x.dtype, buffer=nl.shared_hbm)

    def segment(j):
        row = nl.ndarray((1, 3), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=row, src=table.ap([[3, 1], [1, 3]], 0, scalar_offset=j, indirect_dim=0)
        )
        start = nisa.scalar_load(row.ap([[3, 1], [1, 1]], 0))
        length = nisa.scalar_load(row.ap([[3, 1], [1, 1]], 1))
        first = nisa.scalar_load(row.ap([[3, 1], [1, 1]], 2))

        def copy(i):
            tile = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=tile,
                src=x.ap([[1, 1], [1, 1]], 0, scalar_offset=start + i, indirect_dim=0),
            )
            nisa.dma_copy(
                dst=out.ap(
                    [[1, 1], [1, 1]], 0, scalar_offset=first + i, indirect_dim=0
                ),
                src=tile,
            )

        nl.fori_loop(0, length, copy)

    nl.fori_loop(0, 2, segment)
    return out
