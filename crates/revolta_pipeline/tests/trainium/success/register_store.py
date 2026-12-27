import nki
import nki.isa as nisa
import nki.language as nl


# A loop of step 2 from `count - (count >> 1 << 1)`, 1 for a count of 5, to `count`: each
# iteration copies two rows of `x` from row `i` and stores `i` in row `i // 2` of `seen`.
@nki.jit
def kernel(x, count):
    count_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=count_sbuf, src=count)
    even = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=even, data=count_sbuf, op0=nl.right_shift, operand0=1, op1=nl.left_shift, operand1=1
    )
    odd = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=odd, data1=count_sbuf, data2=even, op=nl.subtract)

    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    first = nl.ndarray((1, 2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=first, src=x[0:1, :])
    nisa.dma_copy(dst=out[0:1, :], src=first)
    seen = nl.ndarray((2, 1), dtype=nl.int32, buffer=nl.shared_hbm)

    def body(i):
        rows = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=x.ap([[2, 2], [1, 2]], scalar_offset=i, indirect_dim=0))
        nisa.dma_copy(dst=out.ap([[2, 2], [1, 2]], scalar_offset=i, indirect_dim=0), src=rows)
        held = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.register_store(held, i)
        nisa.dma_copy(dst=seen.ap([[1, 1], [1, 1]], scalar_offset=i // 2, indirect_dim=0), src=held)

    nl.fori_loop(nisa.scalar_load(odd), nisa.scalar_load(count_sbuf), body, step=2)
    return out, seen
