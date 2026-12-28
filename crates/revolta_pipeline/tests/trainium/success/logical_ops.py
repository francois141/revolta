import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(x, y):
    a = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    b = nl.ndarray((1, 1), dtype=y.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    nisa.dma_copy(dst=b, src=y)
    out = nl.ndarray((3, 1), dtype=x.dtype, buffer=nl.shared_hbm)
    for row, op in ((0, nl.logical_and), (1, nl.logical_or), (2, nl.logical_xor)):
        result = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=result, data1=a, data2=b, op=op)
        nisa.dma_copy(dst=out[row : row + 1, :], src=result)
    return out
