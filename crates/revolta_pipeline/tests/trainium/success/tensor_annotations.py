import nki
import nki.isa as nisa
import nki.language as nl


class Inputs(nl.NKIObject):
    value: nl.NkiTensor | None = None


def copy(dst: nl.NkiTensor, src: nl.NkiTensor | None = None):
    assert isinstance(dst, nl.NkiTensor)
    assert isinstance(src, nl.NkiTensor)
    assert not isinstance(1, nl.NkiTensor)
    nisa.dma_copy(dst=dst, src=src)


@nki.jit
def kernel(x: nl.NkiTensor) -> nl.NkiTensor:
    inputs = Inputs()
    inputs.value = x
    tile = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.sbuf)
    copy(tile, inputs.value[:, 1:3])

    out = nl.ndarray((2, 2), dtype=x.dtype, buffer=nl.shared_hbm)
    copy(out.reshape((2, 2)), tile)
    return out
