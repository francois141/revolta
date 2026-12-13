"""End-to-end PTX shared-memory synchronization and race-detection tests.

Checks that the event-graph verifier accepts barrier-ordered shared exchanges and
rejects unsynchronized cross-thread accesses, with and without a spec to check.
"""

import json

import pytest
import revolta
from pipeline_test_support import build_config, load_fixture


# Test that shared-memory reversal with `__syncthreads()` verifies and matches its spec.
def test_shared_reverse_with_barrier_accepted():
    fixture = load_fixture("shared_reverse")

    # With 32 threads, `tid != 31 - tid` for every lane, so every read crosses threads.
    n = 32
    config = build_config(
        block=(n, 1, 1),
        arrays=[
            ("x", "in", n),
            ("y", "out", n),
        ],
        params=[
            {"ptr": "x"},
            {"ptr": "y"},
        ],
    )

    # `__syncthreads()` orders every shared store before its cross-thread load.
    solved = revolta.verify_kernel(
        fixture.ptx_path,
        config=config,
        kernel="shared_reverse_synced",
        spec=fixture.spec,
        dims={"N": n},
    )
    assert solved.isa == "NVIDIA PTX"

    race = revolta.verify_race(fixture.ptx_path, config, kernel="shared_reverse_synced")
    assert json.loads(str(race)) == {"isa": "NVIDIA PTX", "race_verdict": "PASS"}
    assert "NVIDIA PTX kernel" in race.report


# Test that omitting `__syncthreads()` is rejected as a shared-memory data race.
def test_shared_reverse_without_barrier_rejected_as_race():
    fixture = load_fixture("shared_reverse")

    n = 32
    config = build_config(
        block=(n, 1, 1),
        arrays=[
            ("x", "in", n),
            ("y", "out", n),
        ],
        params=[
            {"ptr": "x"},
            {"ptr": "y"},
        ],
    )

    # The graph checks fail before the outputs are compared with the spec.
    with pytest.raises(revolta.GraphCheckError):
        revolta.verify_kernel(
            fixture.ptx_path,
            config=config,
            kernel="shared_reverse_racy",
            spec=fixture.spec,
            dims={"N": n},
        )


# Test that two lanes writing one shared slot before a barrier still write-write race.
def test_shared_write_write_before_barrier_rejected():
    fixture = load_fixture("shared_reverse")

    n = 32
    config = build_config(
        block=(n, 1, 1),
        arrays=[
            ("x", "in", n),
            ("y", "out", n),
        ],
        params=[
            {"ptr": "x"},
            {"ptr": "y"},
        ],
    )

    # A barrier after both writes orders writes before reads, not write 0 vs. write 1.
    with pytest.raises(revolta.GraphCheckError):
        revolta.verify_race(fixture.ptx_path, config, kernel="shared_write_write_racy")


# Test that `mbarrier` + `cp.async.bulk` passes when `expect_tx` precedes `arrive`
# and fails `PREFIX` when another thread arrives unordered with `expect_tx`.
def test_mbarrier_async_copy_prefix_ordering():
    fixture = load_fixture("mbarrier_async_copy")

    m = 8
    n = 64
    config = build_config(
        block=(n, 1, 1),
        arrays=[
            ("src", "in", m),
            ("out", "out", n),
        ],
        params=[
            {"ptr": "src"},
            {"ptr": "out"},
        ],
    )

    # Producer announces both 16-byte copies before arriving on the same thread.
    accepted = revolta.verify_kernel(
        fixture.ptx_path,
        config=config,
        kernel="mbarrier_ordered_prefix",
        spec=fixture.spec,
        dims={"M": m, "N": n},
    )
    assert accepted.isa == "NVIDIA PTX"

    # Unordered arrival on thread 1 lets `{arrive}` fire phase 0 before `expect_tx`.
    with pytest.raises(revolta.GraphCheckError):
        revolta.verify_kernel(
            fixture.ptx_path,
            config=config,
            kernel="mbarrier_early_reset_racy",
            spec=fixture.spec,
            dims={"M": m, "N": n},
        )
