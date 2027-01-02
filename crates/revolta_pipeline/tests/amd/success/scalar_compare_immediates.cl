// `s_cmpk_*_i32` sign-extends its 16-bit immediate and `s_cmpk_*_u32` zero-extends it.
#define COMPARE(op, value, immediate, column) do { \
    unsigned scc; \
    __asm__ volatile( \
        "s_mov_b32 %0, " #value "\n\t" \
        #op " %0, " #immediate "\n\t" \
        "s_cselect_b32 %0, 1, 0" \
        : "=&s"(scc) : : "scc"); \
    row[column] = scc; \
} while (0)

__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void scalar_compare_immediates(global unsigned *restrict out) {
    global unsigned *row = out + 2 * __builtin_amdgcn_workitem_id_x();

    COMPARE(s_cmpk_gt_i32, -1, 0xffc0, 0);
    COMPARE(s_cmpk_gt_u32, 0xffd0, 0xffc0, 1);
}
