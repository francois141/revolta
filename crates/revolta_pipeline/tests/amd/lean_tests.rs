//! Extract Lean challenge modules for AMD fixture kernels (run by `./scripts/extract-lean.sh`).

use std::collections::HashMap;
use std::path::Path;

use crate::common;
use common::amd::{WORKITEMS, array};
use revolta_amd_analysis::ArrayKind;
use revolta_amd_analysis::OutputType::F32;
use revolta_lean::{Claim, Domain, to_lean};
use revolta_spec::extract_expressions_from_spec;
use rug::Rational;

// Within 1/1000 rather than exact equality: past `a > 87.34` the kernel rescales by f32(e^-64).
#[test]
fn the_sigmoid_kernel_is_stated_within_a_thousandth_of_its_formula() {
    let arrays = [
        array("a", 0x10000, ArrayKind::Input),
        array("out", 0x20000, ArrayKind::Output(F32)),
    ];
    let candidate = common::amd::outputs("success/sigmoid", &arrays).unwrap();
    let spec =
        std::fs::read_to_string(common::amd::fixture("success/sigmoid").with_extension("spec"))
            .unwrap();
    let dims = HashMap::from([("N".to_string(), u64::from(WORKITEMS))]);
    let baseline = extract_expressions_from_spec(&spec, &dims)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let lean = to_lean(
        &candidate,
        &baseline,
        &["out".to_string()],
        &Claim::Within(Rational::from((1, 1000))),
        &Domain::AllReals,
        "RevoltaChallenge",
    )
    .unwrap();

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lean");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("sigmoid.lean"), &lean.text).unwrap();

    let last = WORKITEMS - 1;
    assert_eq!(lean.statements, 1);
    assert_eq!(lean.text.matches("\ndef out_0 : Prop :=").count(), 1);
    assert_eq!(lean.text.matches("| ≤ (0.001 : ℝ)\n").count(), 1);
    assert!(lean.text.contains(&format!(
        "`out[0]` to `out[{last}]`; at `out[0]`, `v0` is `a[0]`"
    )));
}
