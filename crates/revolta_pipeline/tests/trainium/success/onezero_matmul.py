import nki
import nki.isa as nisa
import nki.language as nl


# A copy of a constant where a mask is set, then a matmul whose stationary operand the kernel
# promises holds only 0s and 1s, products that fold to them: out[n, f] = sum over k of s[k, n] * t[k, f].
@nki.jit
def kernel(x, mask, s):
    t = nl.ndarray((2, 3), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    flags = nl.ndarray((2, 3), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.dma_copy(dst=flags, src=mask)
    nisa.tensor_copy_predicated(t, 7.5, flags)
    stationary = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=stationary, src=s)
    nisa.tensor_scalar(dst=stationary, data=stationary, op0=nl.multiply, operand0=1)
    product = nl.ndarray((2, 3), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=product, stationary=stationary, moving=t, is_stationary_onezero=True)
    result = nl.ndarray((2, 3), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=result, src=product)
    out = nl.ndarray((2, 3), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out
