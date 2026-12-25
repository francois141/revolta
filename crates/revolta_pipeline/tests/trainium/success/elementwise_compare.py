import nki
import nki.isa as nisa
import nki.language as nl


# Comparisons as elementwise ops, 1 where they hold: `flags` keeps the elements of `x` below
# their neighbour in `y`, `known` marks the positions equal to 2, moved from a flat pattern.
@nki.jit
def kernel(x, y):
    a = nl.ndarray((1, 4), dtype=x.dtype, buffer=nl.sbuf)
    b = nl.ndarray((1, 4), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x.ap([[1, 4]]))
    nisa.dma_copy(dst=b, src=y.ap([[1, 4]]))

    below = nl.ndarray((1, 4), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=below, data1=a, data2=b, op=nl.less)
    flags = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=flags, src=below)

    position = nl.ndarray((1, 4), dtype=x.dtype, buffer=nl.sbuf)
    nisa.iota(dst=position, pattern=[[1, 4]], offset=0)
    nisa.tensor_scalar(
        dst=position,
        data=position,
        op0=nl.equal,
        operand0=2.0,
        op1=nl.multiply,
        operand1=3.0,
    )
    known = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=known, src=position)
    return flags, known
