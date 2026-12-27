import nki
import nki.isa as nisa
import nki.language as nl


# `out` is `x` doubled; the second copy's dependency on the first is a scheduling hint.
@nki.jit
def kernel(x):
    t = nl.ndarray((2, 2), dtype=nl.float32, buffer=nl.sbuf)
    load = nisa.dma_copy(dst=t, src=x)
    doubled = nisa.tensor_scalar(dst=t, data=t, op0=nl.multiply, operand0=2.0)
    doubled.depends_on(load, kind=nisa.dependency.schedule)
    out = nl.ndarray((2, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=t)
    return out
