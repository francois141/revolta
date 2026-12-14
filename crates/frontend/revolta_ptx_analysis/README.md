# revolta_ptx_analysis

Symbolically executes one thread block (CTA) of an NVIDIA PTX kernel and
records its memory accesses, synchronization and asynchronous operations.

Pass a parsed module, an optional kernel name and a `PtxAnalysisConfig` to
`analyze`. The result contains an event graph. `symbolic_outputs()` returns
the written values or explains why they are unavailable.

Addresses, branch conditions and synchronization parameters must be concrete.
[The pipeline](../../revolta_pipeline) checks the recorded execution.

## Tests

Run `just ptx` from the repository root.
