import nki
import nki.isa as nisa
import nki.language as nl


# grouped_mm's row masking: zero the elements of `a` where `mask` is zero.
@nki.jit
def kernel(a, mask):
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    m = nl.ndarray(mask.shape, dtype=nl.uint8, buffer=nl.sbuf)
    nisa.dma_copy(dst=m, src=mask)
    nisa.tensor_copy_predicated(x, 0.0, m, reverse_pred=True)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=x)
    return out
