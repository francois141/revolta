// `v_xor` and `v_lshlrev` with a WORD_1 destination or a byte source, and the 32-bit SDWA
// comparisons; output `k` holds `out[64k + i]`.
__kernel void sdwa_words(__global const float *a, __global const float *b,
                         __global float *out) {
    unsigned i = __builtin_amdgcn_workitem_id_x();
    unsigned p, sign = 0x8000, word = 0x00403f80, shifted, mask = 0xffff0040;
    float h[3];
    __asm__ volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p) : "v"(a[i]), "v"(b[i]));
    // Flipping the low bf16's sign and widening it: `-a`.
    __asm__ volatile(
        "v_xor_b32_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD"
        : "=v"(h[0]) : "v"(p), "s"(sign));
    // Byte 2 of the word is `0x40`, shifted to `0x40000000`: `2`.
    __asm__ volatile(
        "v_lshlrev_b32_sdwa %0, 24, %1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2"
        : "=v"(h[1]) : "v"(word));
    // The two words' bytes are equal though the words are not: `b`.
    __asm__ volatile(
        "v_cmp_eq_u32_sdwa vcc, %1, %2 src0_sel:BYTE_2 src1_sel:BYTE_0\n\t"
        "v_cndmask_b32_e32 %0, %3, %4, vcc"
        : "=v"(h[2]) : "v"(word), "v"(mask), "v"(a[i]), "v"(b[i]) : "vcc");
    for (int k = 0; k < 3; ++k)
        out[64 * k + i] = h[k];
}
