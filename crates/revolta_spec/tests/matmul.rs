//! End to end: a matmul spec compiled, instantiated and unfolded, checked against a
//! hand-built reference by the kernel equivalence checker.

use std::collections::HashMap;

use revolta_equivalence::{EquivCheckOptions, EquivOutcome, check_output_equivalence};
use revolta_expr::{ExprArena, Lowering, SymbolicOutputs};
use revolta_spec::{Sample, unfold};

const MATMUL_SPEC: &str = "
dims M, N, K
input A[M, K], B[K, N]
output C[M, N]

C = A @ B
";

fn dims(m: u64, n: u64, k: u64) -> HashMap<String, u64> {
    HashMap::from([
        ("M".to_string(), m),
        ("N".to_string(), n),
        ("K".to_string(), k),
    ])
}

#[test]
fn parsed_matmul_spec_matches_a_hand_built_reference() {
    let spec = revolta_spec::compile(MATMUL_SPEC).expect("the spec compiles");
    let instance =
        revolta_spec::instantiate(&spec, &dims(2, 2, 3), &HashMap::new()).expect("instantiates");
    let spec_output = unfold(&instance, Sample::All)
        .expect("should unfold")
        .lower(Lowering::Folded)
        .unwrap();

    let mut arena = ExprArena::new();
    let a = arena.intern_string("A");
    let b = arena.intern_string("B");
    let mut elems = Vec::new();
    for i in 0u64..2 {
        for j in 0u64..2 {
            let mut acc = arena.int(0);
            for k in 0u64..3 {
                let av = arena.input_element(a, i * 3 + k);
                let bv = arena.input_element(b, k * 2 + j);
                let term = arena.mul(av, bv);
                acc = arena.add(acc, term);
            }
            elems.push((i * 2 + j, acc));
        }
    }
    let hand_built = SymbolicOutputs {
        arena,
        outputs: vec![("C".to_string(), elems)],
    };

    let report = check_output_equivalence(
        &spec_output,
        &hand_built,
        &["C".to_string()],
        &EquivCheckOptions::default(),
    )
    .unwrap();
    assert!(matches!(report.outcome, EquivOutcome::Equivalent));
    assert_eq!(report.elements_checked, 4);
}
