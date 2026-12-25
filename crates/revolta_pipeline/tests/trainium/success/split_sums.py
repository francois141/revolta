import nki
import nki.isa as nisa
import nki.language as nl


# `product` contracts over the partitions and the two rows of a `double_row` matmul; `total`
# is the sum of two HBM sources by `dma_compute`.
@nki.jit
def kernel(a, b):
    left = nl.ndarray((2, 2, 1), dtype=a.dtype, buffer=nl.sbuf)
    right = nl.ndarray((2, 2, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=left, src=a)
    nisa.dma_copy(dst=right, src=b)

    psum = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=psum,
        stationary=left,
        moving=right,
        perf_mode=nisa.matmul_perf_mode.double_row,
    )
    product = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=product, src=psum)

    total = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_compute(dst=total, srcs=(a, b), scales=(1.0, 1.0), reduce_op=nl.add)
    return product, total
