import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np


# `out` is `x` plus a constant that `nl.shared_constant` embeds in shared HBM.
@nki.jit
def kernel(x):
    table = nl.shared_constant(np.array([[1.5, -2.0]], dtype=np.float32))
    tile = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=table)
    data = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=data, src=x)
    nisa.tensor_tensor(dst=data, data1=data, data2=tile, op=nl.add)
    out = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=data)
    return out
