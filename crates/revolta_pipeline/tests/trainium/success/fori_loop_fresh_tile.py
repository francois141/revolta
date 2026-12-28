import nki
import nki.isa as nisa
import nki.language as nl


def _square(x, rows, merged):
    a = nl.ndarray((2, 2), nl.float32, nl.sbuf)
    src = x.ap(pattern=[[2, 2], [1, 2]], offset=0, scalar_offset=rows, indirect_dim=0)
    nisa.dma_copy(dst=a, src=src)
    nisa.nc_matmul(dst=merged, stationary=a, moving=a)


def _count(n):
    count = nl.ndarray((1, 1), nl.int32, nl.sbuf)
    nisa.dma_copy(dst=count, src=n)
    trips = nisa.register_alloc()
    nisa.register_load(trips, count)
    rows = nl.ndarray((1, 1), nl.int32, nl.sbuf)
    nisa.memset(rows, 0.0)
    return trips, rows


# Each iteration's PSUM tile is a new one, so its first matmul starts a group and the
# later ones add to it: out holds each iteration's own `squares * a.T @ a`.
@nki.jit
def in_body(x, n, squares=1):
    out = nl.ndarray((4, 2), nl.float32, nl.shared_hbm)
    trips, rows = _count(n)

    def body(_i):
        merged = nl.ndarray((2, 2), nl.float32, nl.psum)
        for _ in range(squares):
            _square(x, rows, merged)
        res = nl.ndarray((2, 2), nl.float32, nl.sbuf)
        nisa.tensor_copy(dst=res, src=merged)
        dst = out.ap(pattern=[[2, 2], [1, 2]], offset=0, scalar_offset=rows, indirect_dim=0)
        nisa.dma_copy(dst=dst, src=res)
        nisa.tensor_scalar(rows, rows, nl.add, 2)

    nl.fori_loop(0, trips, body)
    return out


# One PSUM tile for every iteration: the matmuls accumulate into it.
@nki.jit
def before_loop(x, n):
    out = nl.ndarray((2, 2), nl.float32, nl.shared_hbm)
    trips, rows = _count(n)
    merged = nl.ndarray((2, 2), nl.float32, nl.psum)

    def body(_i):
        _square(x, rows, merged)
        nisa.tensor_scalar(rows, rows, nl.add, 2)

    nl.fori_loop(0, trips, body)
    res = nl.ndarray((2, 2), nl.float32, nl.sbuf)
    nisa.tensor_copy(dst=res, src=merged)
    nisa.dma_copy(dst=out, src=res)
    return out
