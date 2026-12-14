# pipeline_tests

End-to-end Python tests for PTX parsing, synchronization and output
equivalence through the [`revolta` bindings](../integration/revolta_py).
The tests check that the three standalone scripts match the [README](../../README.md)
snippets and run the [five quickstart examples](../../examples/quickstart/example.py)
in isolation. They compare the output with the README preview and check that
both PTX rejections print Revolta's full error messages.

## Tests

Run `./scripts/test-python.sh` from the repository root. It rebuilds the
bindings and runs pytest against the committed PTX files. The tests for
the full workspace installer and Clang setup use local stand-ins for external
tools. They require no Clang, Lean, Mathlib download or Claude Code login.
