import nki
import nki.isa as nisa
import nki.language as nl


# Returns `out` with its last row never written.
@nki.jit
def kernel(a):
    out = nl.ndarray((a.shape[0] + 1, a.shape[1]), dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[: a.shape[0], :], src=a)
    return out
