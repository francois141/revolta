//! Real kernels' specs written twice: element by element, and with tensor-level sugar.
//! Each pair must give equal outputs.

mod common;

use common::{assert_equivalent, dims, indices, outcome, unfolded};
use revolta_equivalence::EquivOutcome;

fn assert_same_outputs(elementwise: &str, tensor_level: &str, values: &[(&str, u64)]) {
    assert_equivalent(
        &unfolded(elementwise, values),
        &unfolded(tensor_level, values),
    );
}

#[test]
fn gemm_with_bias_and_relu() {
    let header = "dims M, N, K\ninput x[M, K], w[N, K], bias[N]\noutput y[M, N]\n";
    assert_same_outputs(
        &format!("{header}y[m, n] = max(sum(x[m, k] * w[n, k] for k) + bias[n], 0)"),
        &format!("{header}y = relu(x @ w.T + bias)"),
        &[("M", 2), ("N", 3), ("K", 4)],
    );
}

#[test]
fn silu_and_mul() {
    let header = "dims T, D\ninput input[T, 2, D]\noutput out[T, D]\n";
    assert_same_outputs(
        &format!(
            "{header}out[t, i] = input[t, 0, i] / (1 + exp(-input[t, 0, i])) * input[t, 1, i]"
        ),
        &format!("{header}out = silu(input[:, 0]) * input[:, 1]"),
        &[("T", 2), ("D", 3)],
    );
}

#[test]
fn moe_sum() {
    let header = "dims T, K, H\ninput input[T, K, H]\noutput out[T, H]\n";
    assert_same_outputs(
        &format!("{header}out[t, h] = sum(input[t, k, h] for k)"),
        &format!("{header}out = sum(input, dim=1)"),
        &[("T", 2), ("K", 3), ("H", 2)],
    );
}

#[test]
fn rms_norm_of_one_row() {
    let header = "dims M, N, Row
input x[M, N], gamma[N]
output y[N]

eps = 0.00000095367431640625    # 2^-20
";
    assert_same_outputs(
        &format!("{header}y[j] = x[Row, j] * gamma[j] / sqrt(sum(x[Row, k] ** 2 for k) / N + eps)"),
        &format!("{header}r = x[Row]\ny = r * gamma / sqrt(mean(r ** 2) + eps)"),
        &[("M", 3), ("N", 4), ("Row", 1)],
    );
}

#[test]
fn group_norm_first_pass() {
    let header = "dims CG, P\ninput x[CG, P]\noutput mean_acc[1], square_mean_acc[1]\n";
    let elementwise = format!(
        "{header}mean_acc[i] = sum(x[c, p] for c for p)
square_mean_acc[i] = sum(x[c, p] ** 2 for c for p)"
    );
    let tensor_level = format!("{header}mean_acc = sum(x)\nsquare_mean_acc = sum(x ** 2)");
    assert_same_outputs(&elementwise, &tensor_level, &[("CG", 2), ("P", 3)]);
}

#[test]
fn causal_extend_attention() {
    let header = "dims E, P, NB, D
input  q[E, D], k_extend[E, D], v_extend[E, D]
input  k_buffer[NB, D], v_buffer[NB, D]
output o[E, D]

# prefix slot j is kv_indices[j] = NB - 1 - j
";
    let elementwise = format!(
        "{header}s_prefix[i, j] = exp(sum(q[i, c] * k_buffer[NB - 1 - j, c] for c) / 8)
s_extend[i, j] = exp(sum(q[i, c] * k_extend[j, c] for c) / 8)

# query i sees the whole prefix and extend keys 0..i
o[i, d] = (sum(s_prefix[i, j] * v_buffer[NB - 1 - j, d] for j in range(P))
           + sum(s_extend[i, j] * v_extend[j, d] for j in range(i + 1)))
        / (sum(s_prefix[i, j] for j in range(P))
           + sum(s_extend[i, j] for j in range(i + 1)))"
    );
    let tensor_level = format!(
        "{header}k_prefix[j, c] = k_buffer[NB - 1 - j, c]
v_prefix[j, c] = v_buffer[NB - 1 - j, c]

keys   = cat(k_prefix[:P], k_extend)          # [P + E, D]
values = cat(v_prefix[:P], v_extend)
p      = exp(q @ keys.T / 8)

# query i sees the whole prefix and extend keys 0..i
o[i, d] = sum(p[i, j] * values[j, d] for j in range(P + i + 1))
        / sum(p[i, j] for j in range(P + i + 1))"
    );
    let sizes = [("E", 2), ("P", 2), ("NB", 3), ("D", 2)];
    assert_same_outputs(&elementwise, &tensor_level, &sizes);

    let off_by_one = tensor_level.replace("range(P + i + 1)", "range(P + i)");
    assert_ne!(off_by_one, tensor_level);
    let verdict = outcome(
        &unfolded(&elementwise, &sizes),
        &unfolded(&off_by_one, &sizes),
    );
    assert!(!matches!(verdict, EquivOutcome::Equivalent), "{verdict:?}");
}

#[test]
fn hash_moe_routing() {
    let header = "dims T, E, K, V
param  scale
input  gating_output[T, E]
index  input_ids[T], tid2eid[V, K]
output topk_weights[T, K], topk_indices[T, K]
";
    let elementwise = format!(
        "{header}
softplus20(x) = where(x > 20, x, log(1 + exp(x)))

expert[t, j]       = tid2eid[input_ids[t], j]
score[t, j]        = sqrt(softplus20(gating_output[t, expert[t, j]]))
total[t]           = sum(score[t, j] for j)
topk_weights[t, j] = score[t, j] * scale / where(total[t] > 0, total[t], 1)
topk_indices[t, j] = expert[t, j]"
    );
    let tensor_level = format!(
        "{header}
experts = tid2eid[input_ids]                                  # [T, K]
scores  = sqrt(softplus(gather(gating_output, experts, dim=1), threshold=20))
total   = sum(scores, dim=1)

topk_weights[t, j] = scores[t, j] * scale / where(total[t] > 0, total[t], 1)
topk_indices       = experts"
    );

    let sizes = dims(&[("T", 2), ("E", 4), ("K", 2), ("V", 3)]);
    let ids = indices(&[("input_ids", &[2, 0]), ("tid2eid", &[0, 1, 2, 3, 3, 1])]);
    let extract = |source: &str| revolta_spec::extract_expressions(source, &sizes, &ids).unwrap();
    assert_equivalent(&extract(&elementwise), &extract(&tensor_level));
}

#[test]
fn average_pooling() {
    let header =
        "dims C, H, W, S\ninput in_tensor[C, H, W]\noutput out_tensor[C, H // S, W // S]\n";
    assert_same_outputs(
        &format!(
            "{header}out_tensor[c, i, j] = mean(in_tensor[c, i * S + a, j * S + b]
                           for a in range(S) for b in range(S))"
        ),
        &format!(
            "{header}out_tensor = mean(in_tensor.reshape(C, H // S, S, W // S, S), dim=(2, 4))"
        ),
        &[("C", 2), ("H", 4), ("W", 6), ("S", 2)],
    );
}

#[test]
fn transpose() {
    let header = "dims P, X, Y\ninput in_tensor[P, X, Y]\noutput out_tensor[P, Y, X]\n";
    assert_same_outputs(
        &format!("{header}out_tensor[p, j, i] = in_tensor[p, i, j]"),
        &format!("{header}out_tensor = in_tensor.permute(0, 2, 1)"),
        &[("P", 2), ("X", 3), ("Y", 2)],
    );
}

#[test]
fn gather_by_index() {
    let header = "dims P, F, K\ninput data_tensor[P, F]\nindex index_tensor[1, K]\noutput out_tensor[P, K]\n";
    let sizes = dims(&[("P", 2), ("F", 4), ("K", 3)]);
    let ids = indices(&[("index_tensor", &[3, 0, 2])]);
    let extract = |source: &str| revolta_spec::extract_expressions(source, &sizes, &ids).unwrap();
    assert_equivalent(
        &extract(&format!(
            "{header}out_tensor[p, i] = data_tensor[p, index_tensor[0, i]]"
        )),
        &extract(&format!(
            "{header}out_tensor = data_tensor[:, index_tensor[0]]"
        )),
    );
}

#[test]
fn kv_cache_write() {
    let source = "dims T, H, D, X, BS, NB
input  key[T, H, D], value[T, H, D]
output key_cache[NB, H, D // X, BS, X], value_cache[NB, H, D, BS]

key_cache[n, h, i, o, j] = key[n, h, i * X + j]
value_cache[n, h, d, o]  = value[n, h, d]";
    let outputs = unfolded(
        source,
        &[("T", 2), ("H", 1), ("D", 4), ("X", 2), ("BS", 1), ("NB", 2)],
    );
    let sizes: Vec<usize> = outputs.outputs.iter().map(|(_, e)| e.len()).collect();
    assert_eq!(sizes, [8, 8]);
}
