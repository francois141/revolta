<p align="center">
  <img src="revolta-logo.png" alt="Revolta architecture: NVIDIA PTX, AMD Assembly, and AWS Trainium NKI frontends feed a shared Race Detector &amp; Extractor, which branches to independent Fast Canonical Solver and Powerful Lean Solver backends." width="60%">
</p>

<h1 align="center">Verify NVIDIA, AMD and Trainium kernels</h1>

<p align="center">
  <strong>Multi-ISA · Multi-Solver · Assembly to Lean</strong><br>
  Analyze accelerator kernels automatically. Choose the Fast Canonical Solver or the Powerful Lean Solver.
</p>

<p align="center">
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-2024-f97316?style=flat-square" alt="Rust edition 2024"></a>
  <a href="#sigmoid-example-with-lean"><img src="https://img.shields.io/badge/Lean-4-2563eb?style=flat-square" alt="Lean 4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-65a30d?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#hello-revolta">Hello Revolta</a> ·
  <a href="#nvidia-ptx-example">PTX</a> ·
  <a href="#amd-assembly-example">AMD</a> ·
  <a href="#aws-trainium-nki-example">Trainium</a> ·
  <a href="#sigmoid-example-with-lean">Prove sigmoid in Lean</a> ·
  <a href="#documentation">Docs</a>
</p>

---

## Hello Revolta

With [Rust](https://rustup.rs/), [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just) installed, you can verify NVIDIA PTX, AMD and AWS Trainium vector addition kernels on your CPU.
The [quickstart](examples/quickstart/example.py) compares their symbolic outputs, then shows how Revolta catches a wrong sum and a data race in PTX.

From the repository root, install Revolta once and run the examples.
The first installation downloads several GB of prebuilt Mathlib files.

```bash
# Build the CLI and Python bindings and set up Trainium tracing, Lean, Mathlib and Claude Code.
just install

# Verify three addition kernels and see Revolta catch a wrong sum and a data race.
just quickstart
```

<details>
<summary><strong>Expected output</strong></summary>

```text
Revolta  ·  Vector addition

── Specification (add.spec) ─────────────────────────────────────────────

dim N;
array a[N];
array b[N];
array out[N];

out[i] = a[i] + b[i];

── Correct results ──────────────────────────────────────────────────────

Kernel   Target              N  Races  Spec        First output
───────  ────────────────  ───  ─────  ──────────  ──────────────────────
add.ptx  NVIDIA PTX        128  PASS   EQUIVALENT  out[0] = (a[0] + b[0])
add.s    AMD gfx950         64  PASS   EQUIVALENT  out[0] = (a[0] + b[0])
add.py   AWS Trainium NKI  256  PASS   EQUIVALENT  out[0] = (a[0] + b[0])

── Expected errors ──────────────────────────────────────────────────────

add_wrong.ptx  ·  EquivalenceError
the outputs are not proved equal to the spec: 128 element(s) refuted by a numeric counterexample, first out[0]
out[0] = (a[0] - b[0])

add_race.ptx  ·  GraphCheckError
the graph checks rejected the kernel
  data races (happens-before closure)                     FAIL
      write-write race on global byte 0x30000
        e2     t0           line 26: st.global.f32 [%out_i], %sum;
        e7     t1           line 30: @%thread_one st.global.f32 [%out], %sum;

─────────────────────────────────────────────────────────────────────────
3 verified  ·  2 rejected as expected
```

</details>

## NVIDIA PTX example

The [PTX script](examples/quickstart/verify_add_ptx.py) checks 128 elements
with 128 threads.

```bash
just ptx_example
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


## AMD assembly example

This [AMD example](examples/quickstart/verify_add_amd.py) checks 64 elements
with one wave of 64 work-items. Use the lowercase `.s` extension for AMD assembly.

```bash
just amd_example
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
    "examples/quickstart/add.s",
    spec="examples/quickstart/add.spec",
    config=config,
    dims={"N": 64},
)

print(result)
```


## AWS Trainium NKI example

This [Trainium example](examples/quickstart/verify_add_nki.py) checks a 16×16 tensor. The kernel declares its tensor shapes, so no launch configuration is needed.

```bash
just trainium_example
```

```python
import revolta

# Trainium reads the 16 x 16 tensor shapes from the kernel, so no config is needed.
result = revolta.verify_kernel(
    "examples/quickstart/add.py",
    spec="examples/quickstart/add.spec",
    dims={"N": 256},
)

print(result)
```



## Sigmoid example with lean

The [AMD sigmoid kernel](examples/lean/sigmoid_4096.cl) computes **4096 outputs**
in one workgroup of 1024 work-items. Revolta checks the [assembly](examples/lean/sigmoid_4096.s)
for races and compares its outputs with [sigmoid.spec](examples/lean/sigmoid.spec).
All 4096 elements share the same formula, so one Lean proposition covers them all.
With `output_dir` set, Revolta asks [Claude Code](https://claude.com/claude-code)
to write a proof and checks the result in Lean.

`just install` sets up Lean for this repository. Run the
[proof example](examples/lean/prove_sigmoid_amd.py) from the repository root.

```bash
just lean_example
```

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

The compiled kernel uses rounded constants to compute the exponential.
`tolerance="1/1000"` asks Lean to bound the absolute error by 0.001 for every
input. The generated statement in `challenge.lean` is quantified over a single
real variable `v0`, which stands for the corresponding input at each index.

```lean
def out_0 : Prop :=
  ∀ (v0 : ℝ),
    let x0 := Real.exp (((12102203 / 2 ^ 23 : ℝ) * (if (87.3365478515625 : ℝ) < v0 then (64 : ℝ) - v0 else -v0)) * Real.log (2 : ℝ))
    |((1 : ℝ) / ((1 : ℝ) + (if (87.3365478515625 : ℝ) < v0 then (3330985 / 2 ^ 114 : ℝ) * x0 else x0))) - ((1 : ℝ) / ((1 : ℝ) + Real.exp (-v0)))| ≤ (0.001 : ℝ)
```

<details>
<summary><strong>Claude Code's proof for a simplified sigmoid formula</strong></summary>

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

## Documentation

> We plan to publish detailed documentation on how to use Revolta soon.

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
