import pytest
import revolta


def test_tracing_resolves_sibling_imports_and_infers_shapes(tmp_path):
    (tmp_path / "tiles.py").write_text(
        """from nki import jit
import nki.language as nl

@jit
def copy_tile(a, out):
    nl.store(out, value=nl.load(a))
"""
    )
    kernel = tmp_path / "kernel.py"
    kernel.write_text(
        """from nki import jit
from tiles import copy_tile

@jit(mode="auto")
def copy_rows(a, out):
    assert a.shape == (2, 4)
    assert out.shape == (2, 4)
    for row in reversed(range(a.shape[0])):
        copy_tile(a[row:row+1, :], out[row:row+1, :])
"""
    )

    result = revolta.verify_kernel(
        kernel,
        spec="dim N; array a[N]; array out[N]; out[i] = a[i];",
        dims={"N": 8},
    )
    assert result.race_verdict == "PASS"
    assert result.spec_verdict == "EQUIVALENT"

    wrong_shape = {"shapes": {"a": [1, 4], "out": [2, 4]}}
    with pytest.raises(revolta.RevoltaError, match=r"kernel\.py:6: assertion failed"):
        revolta.verify_race(kernel, config=wrong_shape)


def test_tracing_uses_the_named_kernel_and_launch_settings(tmp_path):
    kernel = tmp_path / "kernels.py"
    kernel.write_text(
        """import nki
import nki.language as nl
import nki.isa as nisa

@nki.jit
def first():
    raise AssertionError("wrong kernel")

@nki.jit
def second(a, out, size):
    assert a.shape == size
    assert a.dtype == nl.bfloat16
    assert nl.tile_size.pmax == 2
    assert nisa.get_nc_version() == nisa.nc_version.gen4
    nl.store(out, value=nl.load(a))
"""
    )
    config = {
        "kernel": "second",
        "shapes": {"a": [2, 1], "out": [2, 1]},
        "dtypes": {"a": "bfloat16"},
        "constants": {"size": [2, 1]},
        "contents": {"a": [1, 1]},
        "tile_sizes": {"pmax": 2},
        "nc_version": 4,
    }
    result = revolta.verify_kernel(
        kernel, spec="dim N; array out[N]; out[i] = 1;", dims={"N": 2}, config=config
    )
    assert result.spec_verdict == "EQUIVALENT"

    with pytest.raises(revolta.RevoltaError, match="wrong kernel"):
        revolta.verify_race(kernel, kernel="first")
