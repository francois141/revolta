# revolta_trainium_analysis

Analyzes an AWS Trainium NKI kernel written in Python. It produces symbolic
outputs and a graph of memory accesses and instruction dependencies for one
kernel instance on one core.

Supply tensor shapes in `TrainiumAnalysisConfig` or declare them in the
[kernel’s shape assertions](../../revolta_pipeline/tests/trainium/success/add.py).
The parser supports a subset of Python. For kernels that need Python imports
or other language features, `Tracer::trace` executes the code under CPython
with NumPy. Only trace trusted code.

## Tests

Run `just trainium` from the repository root to prepare Python and run the suite.
