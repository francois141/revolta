import nki
import nki.isa as nisa
import nki.language as nl


# Each core writes its half of `whole`; the last core copies all of it once both halves are there.
@nki.jit
def kernel(a, ordered=True):
    core = nl.program_id()
    rows = a.shape[0] // nl.num_programs()
    whole = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)

    half = nl.ndarray((rows, a.shape[1]), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=half, src=a[core * rows : (core + 1) * rows, :])
    nisa.dma_copy(dst=whole[core * rows : (core + 1) * rows, :], src=half)
    if ordered:
        nisa.core_barrier(whole, (0, 1))

    if core == nl.num_programs() - 1:
        nisa.dma_copy(dst=out, src=whole)
    return out
