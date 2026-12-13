<p align="center">
  <img src="revolta-logo.png" alt="Revolta architecture: NVIDIA PTX, AMD Assembly, and AWS Trainium NKI frontends feed a shared Race Detector &amp; Extractor, which branches to independent Fast Canonical Solver and Powerful Lean Solver backends." width="60%">
</p>

<h1 align="center">Prove race freedom. Extract Lean expressions.</h1>

<p align="center">
  <strong>Multi-ISA · Multi-Solver · Assembly to Lean</strong><br>
  Analyze accelerator kernels automatically. Choose the Fast Canonical Solver or the Powerful Lean Solver.
</p>

<p align="center">
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-2024-f97316?style=flat-square" alt="Rust edition 2024"></a>
  <a href="#prove-sigmoid-in-lean"><img src="https://img.shields.io/badge/Lean-4-2563eb?style=flat-square" alt="Lean 4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-65a30d?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#quick-start">Python quick start</a> ·
  <a href="#prove-sigmoid-in-lean">Prove sigmoid in Lean</a> ·
  <a href="#frontends">Frontends</a>
</p>

---

> [!WARNING]
> **Under active development.** We are actively building Revolta, and not everything is ready yet. Features, instruction support, and solver workflows may change.

## Quick start

### Install

Rust and [uv](https://docs.astral.sh/uv/) are all the examples below need. The rest is only for [proving in Lean](#prove-sigmoid-in-lean): Lean, a Mathlib project in `~/mathlib-project` (`lake exe cache get` downloads Mathlib's prebuilt files, a few GB, instead of building it for hours) and Claude Code.

```bash
# Rust and uv
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh && . "$HOME/.cargo/env"
curl -LsSf https://astral.sh/uv/install.sh | sh && . "$HOME/.local/bin/env"

# Lean solver only: Lean (elan), a Mathlib project, and Claude Code
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh && . "$HOME/.elan/env"
(cd ~ && lake +leanprover-community/mathlib4:lean-toolchain new mathlib-project math)
(cd ~/mathlib-project && lake exe cache get)
curl -fsSL https://claude.ai/install.sh | bash
claude  # Log in once, then exit.
```

Run each example from the repository root. No accelerator is needed.

Each example checks `out[i] = a[i] + b[i]` for one kernel using [add.spec](examples/quickstart/add.spec). Pass the spec's path directly as `spec="examples/quickstart/add.spec"`; paths are relative to the directory you run Python from. `revolta.verify_kernel` returns only for a kernel that is race free and equal to its spec; anything else raises an exception.

The examples print the result directly with `print(result)`, which produces an indented JSON summary. `result.race_verdict` comes from the graph checks, and `result.spec_verdict` comes from the solver's result. A failed graph or canonical check raises an exception before the summary is printed. In the launch configuration, each array is listed explicitly: `"kind": "in"` marks an input and `"kind": "out"` marks an output.

### NVIDIA PTX

This [PTX example](examples/quickstart/verify_add_ptx.py) checks 128 elements with 128 threads.

```bash
uv run --package revolta python examples/quickstart/verify_add_ptx.py
```

```python
import revolta

config = {
    "block": 128,
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [128]},
        {"name": "b", "kind": "in", "dtype": "f32", "shape": [128]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [128]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "b"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "examples/quickstart/add.ptx",
    spec="examples/quickstart/add.spec",
    config=config,
    dims={"N": 128},
)

print(result)
```

Expected output:

```json
{
  "isa": "NVIDIA PTX",
  "backend": "canonical",
  "race_verdict": "PASS",
  "spec_verdict": "EQUIVALENT"
}
```

### AMD gfx950

This [AMD example](examples/quickstart/verify_add_amd.py) checks 64 elements with one wave of 64 work-items.

```bash
uv run --package revolta python examples/quickstart/verify_add_amd.py
```

```python
import revolta

config = {
    "block": 64,
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [64]},
        {"name": "b", "kind": "in", "dtype": "f32", "shape": [64]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [64]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "b"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "crates/revolta_pipeline/tests/amd/success/add.s",
    spec="examples/quickstart/add.spec",
    config=config,
    dims={"N": 64},
)

print(result)
```

Expected output:

```json
{
  "isa": "AMD gfx950",
  "backend": "canonical",
  "race_verdict": "PASS",
  "spec_verdict": "EQUIVALENT"
}
```

### AWS Trainium NKI

This [Trainium example](examples/quickstart/verify_add_nki.py) checks a 16×16 tensor. The kernel declares its tensor shapes, so no launch configuration is needed.

```bash
uv run --package revolta python examples/quickstart/verify_add_nki.py
```

```python
import revolta

# Trainium reads the 16 x 16 tensor shapes from the kernel, so no config is needed.
result = revolta.verify_kernel(
    "crates/revolta_pipeline/tests/trainium/success/add.py",
    spec="examples/quickstart/add.spec",
    dims={"N": 256},
)

print(result)
```

Expected output:

```json
{
  "isa": "AWS Trainium NKI",
  "backend": "canonical",
  "race_verdict": "PASS",
  "spec_verdict": "EQUIVALENT"
}
```

`revolta.verify_kernel` selects the frontend by file extension and uses the Fast Canonical Solver by default. It first checks the kernel's event graph, then its outputs against the spec. A race, a deadlock or a check that cannot decide raises `revolta.GraphCheckError`; outputs not proved equal to the spec raise `revolta.EquivalenceError`; a kernel, launch or spec that cannot be read or run raises `revolta.RevoltaError`, the base class of the other two. On the result, `result.outputs` contains the extracted expressions, and `print(result.report)` shows them with every graph check. `revolta.verify_race(path, config)` runs the graph checks alone, without a spec. Race checks run for every frontend: for AMD over one workgroup's LDS accesses and barriers, and for Trainium over one core's instructions, ordered where the Neuron compiler is assumed to order them (read after write and write after read, tracked by address, with `nc_matmul` accumulations commuting).

## Prove sigmoid in Lean

`revolta.verify_kernel(..., backend="lean")` turns a kernel and its expected formula into Lean propositions, one per output, and, given an `output_dir`, has [Claude Code](https://claude.com/claude-code) prove them. This [script](examples/lean/prove_sigmoid_amd.py) proves the [AMD sigmoid kernel](examples/lean/sigmoid_4096.cl) against [sigmoid.spec](examples/lean/sigmoid.spec) over **4096 elements**: one workgroup of 1024 work-items, each computing four outputs. Revolta runs the kernel's [gfx950 assembly](examples/lean/sigmoid_4096.s), checks its event graph, and writes 4096 propositions to `challenge.lean`. Claude Code then writes `proof.lean` until Revolta's own check accepts it.

It needs the Lean part of [Install](#install): the Mathlib project, passed as `REVOLTA_LEAN_PROJECT` (or `lean_project=`), and Claude Code, logged in. Claude Code runs on your login, so no API key is needed.

```python
import revolta

config = {
    "block": 1024,  # One workgroup; each work-item computes four outputs.
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [4096]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [4096]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "examples/lean/sigmoid_4096.s",
    spec="examples/lean/sigmoid.spec",
    config=config,
    dims={"N": 4096},
    backend="lean",
    tolerance="1/1000",
    output_dir="target/lean/sigmoid_amd_4096",
    log_level="info",  # Print each step, then the time and cost.
)

print(result)
```

Run it from the repository root:

```bash
REVOLTA_LEAN_PROJECT=~/mathlib-project uv run --package revolta python examples/lean/prove_sigmoid_amd.py
```

The tolerance is required. For inputs above 87.34, the compiled kernel computes `exp(64 - a)` and scales it by the f32 rounding of `e^-64`, so over the reals its output is close to `1 / (1 + exp(-a))` but not equal to it. Each proposition states exactly that:

```lean
def out_0 : Prop :=
  ∀ (a_0 : ℝ),
    let x0 := Real.exp (if (87.3365478515625 : ℝ) < a_0 then (64 : ℝ) - a_0 else -a_0)
    |((1 : ℝ) + (if (87.3365478515625 : ℝ) < a_0 then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))⁻¹ - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-a_0)))| ≤ (0.001 : ℝ)
```

`result.proof.proved` comes from Revolta's final check, never from Claude. The check requires the proof to compile, to give each `RevoltaChallenge.out_i` a theorem of exactly that type, to use no axioms beyond `propext`, `Classical.choice` and `Quot.sound`, and to pass `leanchecker`'s replay in Lean's kernel. See [revolta_lean](crates/backend/revolta_lean) for details. A race or a deadlock in the kernel raises `revolta.GraphCheckError` before any proof starts.

With `verbose=True`, each step is printed as it happens, with the clock time and the time elapsed: the analysis and each of the ten graph checks, the challenge generated and compiled, Claude Code starting the proof, every proof it writes and checks, and the final verdict. A last summary gives the total time, the agent's turns and time, the cost (Claude Code's estimate at API prices) and the tokens used. The same figures are on `result.proof`: `duration_seconds`, `turns`, `cost_usd` and `usage`.

The script writes `challenge.lean`, `proof.lean` and Claude's `transcript.jsonl` to `target/lean/sigmoid_amd_4096`. A previous run took about six minutes, most of it spent importing Mathlib and checking the proof. To write the propositions without proving them, leave out `output_dir`: `result.lean` is the module and `result.proof` is `None`, as in this [script](examples/lean/extract_sigmoid.py).

<details>
<summary><strong>Open the challenge.lean Revolta writes</strong></summary>

One definition per output, `out_0` to `out_4095`, each over its own input `a_i`. Claude must prove every one of them, and may not edit this file.

```lean
import Mathlib

/-!
Generated by Revolta: each definition states that one output element of the candidate
is within 0.001 of the same element of the baseline. Each input element `a[i]` is the real `a_i`.
Prove `theorem <name> : RevoltaChallenge.<name>` in another module without editing this file.
-/

noncomputable section

namespace RevoltaChallenge

/-- `out[0]` -/
def out_0 : Prop :=
  ∀ (a_0 : ℝ),
    let x0 := Real.exp (if (87.3365478515625 : ℝ) < a_0 then (64 : ℝ) - a_0 else -a_0)
    |((1 : ℝ) + (if (87.3365478515625 : ℝ) < a_0 then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))⁻¹ - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-a_0)))| ≤ (0.001 : ℝ)

/-- `out[1]` -/
def out_1 : Prop :=
  ∀ (a_1 : ℝ),
    let x0 := Real.exp (if (87.3365478515625 : ℝ) < a_1 then (64 : ℝ) - a_1 else -a_1)
    |((1 : ℝ) + (if (87.3365478515625 : ℝ) < a_1 then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))⁻¹ - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-a_1)))| ≤ (0.001 : ℝ)

/-- `out[2]` -/
def out_2 : Prop :=
  ∀ (a_2 : ℝ),
    let x0 := Real.exp (if (87.3365478515625 : ℝ) < a_2 then (64 : ℝ) - a_2 else -a_2)
    |((1 : ℝ) + (if (87.3365478515625 : ℝ) < a_2 then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))⁻¹ - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-a_2)))| ≤ (0.001 : ℝ)

-- ... out_3 to out_4094, the same statement over a_3 to a_4094 ...

/-- `out[4095]` -/
def out_4095 : Prop :=
  ∀ (a_4095 : ℝ),
    let x0 := Real.exp (if (87.3365478515625 : ℝ) < a_4095 then (64 : ℝ) - a_4095 else -a_4095)
    |((1 : ℝ) + (if (87.3365478515625 : ℝ) < a_4095 then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))⁻¹ - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-a_4095)))| ≤ (0.001 : ℝ)

end RevoltaChallenge

end
```

</details>

<details>
<summary><strong>Open a proof.lean written by Claude Code</strong></summary>

Claude proves one general lemma, `key`, and states every output as an instance of it.

```lean
import challenge

namespace RevoltaProofs

theorem aux (x y : ℝ) (hx0 : 0 ≤ x) (hx : x ≤ 0.001) (hy0 : 0 ≤ y) (hy : y ≤ 0.001) :
    |(1 + x)⁻¹ - (1 : ℝ) / (1 + y)| ≤ 0.001 := by
  have h1 : (1 + x) ≠ 0 := by positivity
  have h2 : (1 + y) ≠ 0 := by positivity
  rw [one_div, inv_sub_inv h1 h2, abs_le]
  have hp : 0 < (1 + x) * (1 + y) := by positivity
  constructor
  · rw [le_div_iff₀ hp]; nlinarith [mul_nonneg hx0 hy0]
  · rw [div_le_iff₀ hp]; nlinarith [mul_nonneg hx0 hy0]

theorem key : ∀ (a : ℝ),
    let x0 := Real.exp (if (87.3365478515625 : ℝ) < a then (64 : ℝ) - a else -a)
    |((1 : ℝ) + (if (87.3365478515625 : ℝ) < a then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))⁻¹ - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-a)))| ≤ (0.001 : ℝ) := by
  intro a
  dsimp only
  by_cases h : (87.3365478515625 : ℝ) < a
  · rw [if_pos h, if_pos h]
    have he1 : Real.exp (64 - a) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    have hep : 0 < Real.exp (64 - a) := Real.exp_pos _
    have hc : (3330985 / 2 ^ 114 : ℝ) ≤ 0.001 := by norm_num
    have hc0 : (0 : ℝ) ≤ (3330985 / 2 ^ 114 : ℝ) := by norm_num
    have hx : (3330985 / 2 ^ 114 : ℝ) * Real.exp (64 - a) ≤ 0.001 :=
      (mul_le_of_le_one_right hc0 he1).trans hc
    have hx0 : 0 ≤ (3330985 / 2 ^ 114 : ℝ) * Real.exp (64 - a) := by positivity
    have hea : Real.exp a = Real.exp (a / 4) ^ 4 := by
      rw [← Real.exp_nat_mul]; congr 1; push_cast; ring
    have he4 : 1 + a / 4 ≤ Real.exp (a / 4) := by linarith [Real.add_one_le_exp (a / 4)]
    have he22 : 22 ≤ Real.exp (a / 4) := by linarith
    have he2 : 484 ≤ Real.exp (a / 4) ^ 2 := by nlinarith
    have he1000 : 1000 ≤ Real.exp a := by rw [hea]; nlinarith
    have hy : Real.exp (-a) ≤ 0.001 := by
      rw [Real.exp_neg, inv_le_comm₀ (Real.exp_pos a) (by norm_num)]
      norm_num; linarith
    exact aux _ _ hx0 hx (Real.exp_pos _).le hy
  · rw [if_neg h, if_neg h, one_div, sub_self, abs_zero]
    norm_num

theorem out_0 : RevoltaChallenge.out_0 := key
theorem out_1 : RevoltaChallenge.out_1 := key
-- ... one line per output ...
theorem out_4095 : RevoltaChallenge.out_4095 := key

end RevoltaProofs
```

</details>

## Frontends

Give Revolta a kernel file. It automatically chooses how to read it from the file extension:

| Your file | Revolta reads it as | What you provide |
| --- | --- | --- |
| `kernel.ptx` | [NVIDIA PTX](crates/frontend/revolta_ptx_analysis) | Thread layout, arrays, and kernel arguments |
| `kernel.s` | [AMD gfx950 assembly](crates/frontend/revolta_amd_analysis) | Workgroup size, arrays, and kernel arguments |
| `kernel.py` | [AWS Trainium NKI](crates/frontend/revolta_trainium_analysis) | Tensor shapes in the kernel itself |

The calls stay the same for every target: use `revolta.verify_kernel(...)` to check the expected formula (with `backend="lean"` to generate Lean proof obligations instead), or `revolta.verify_race(...)` for the race checks alone. On the CLI, use `revolta verify-kernel` or `revolta verify-race` followed by the file path.

For PTX and AMD, the **launch configuration** tells Revolta how the kernel runs: how many threads it has, where its arrays are, and which arguments it receives. The **specification** describes what it should compute. For example, `"block": 128` launches 128 threads in a block, while `dims={"N": 128}` gives the mathematical spec a value for `N`. Trainium gets its tensor shapes from the kernel, so it needs no launch configuration.

The launch configuration is a set of JSON keys: a `dict` passed as `config` in Python, or a JSON file passed as `--config FILE` on the CLI (Python's `config` also takes that file's path).

| What you want to set | Launch key |
| --- | --- |
| Threads per block / workgroup | `"block": 128` |
| An array's name, direction, element type, and shape | `"arrays": [{"name": "a", "kind": "in", "dtype": "f32", "shape": [128]}]` |
| An array pointer argument | `"params": [{"ptr": "a"}]` |

The rest is set on the call:

| What you want to set | Python | CLI |
| --- | --- | --- |
| A specific kernel in the file | `kernel="name"` | `--kernel name` |
| The expected formula | `spec="examples/quickstart/add.spec"` | `--spec examples/quickstart/add.spec` |
| A dimension used by the formula | `dims={"N": 128}` | `--dim N=128` |
| Lean proof obligations instead of the canonical solver | `backend="lean"` | `--lean` |
| Maximum absolute error for Lean extraction | `tolerance="1/1000"` | `--tolerance 1/1000` |
| Where to save the Lean module | `Path("challenge.lean").write_text(result.lean)` | `--output challenge.lean` |

Pass `config` to `verify_kernel` with `config=config`, or to `verify_race` after the kernel path, as in the quickstart. List one entry per array, and the kernel arguments in their declaration order; arrays are laid out in memory automatically unless one gives a `base`. A [JSON launch file](examples/lean/sigmoid_amd.json) can also name the kernel, the spec path, and its dimensions, so the CLI needs no `--spec` or `--dim` then. `verify_kernel` always requires a specification; both Python and the CLI also accept inline spec text.

## Citation · BibTeX

```bibtex
@misc{revolta,
      title={Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels}, 
      author={Francois Costa and Mark Chen and Merritt Vassallo and Christos Kozyrakis and Thomas Bourgeat and Alex Aiken and Charly Castes and Azalia Mirhoseini},
      year={2026},
      eprint={2612.14258},
      archivePrefix={arXiv},
      primaryClass={cs.PL},
      url={https://arxiv.org/abs/2612.14258}, 
}
```

```bibtex
@misc{aicompiler,
      title={AI as a Compiler: Compiling Triton kernels without the Triton compiler},
      author={François Costa and Charly Castes and Thomas Bourgeat and Azalia Mirhoseini},
      year={2026},
      eprint={2609.36800},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.36800},
}
```

```bibtex
@article{volta,
  author    = {Driscoll, Benjamin and Dubey, Kshitij and Wei, Anjiang and Kayal, Neeraj and Sharma, Rahul and Aiken, Alex},
  title     = {Equivalence Checking of {ML} {GPU} Kernels},
  journal   = {Proc. ACM Program. Lang.},
  volume    = {10},
  number    = {OOPSLA2},
  articleno = {338},
  numpages  = {28},
  year      = {2026},
  doi       = {10.1145/3839470}
}
```
