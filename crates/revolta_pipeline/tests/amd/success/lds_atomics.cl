// Every work-item adds 1 to one LDS word, then reads it back after its own wait but without a
// barrier: ordered on a single wave, a race between two.
__kernel void lds_atomics(__global unsigned *out) {
    __local unsigned count[1];
    unsigned i = __builtin_amdgcn_workitem_id_x();
    if (i == 0)
        count[0] = 0;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    unsigned total;
    __asm__ volatile(
        "ds_add_u32 %1, %2\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "ds_read_b32 %0, %1\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&v"(total) : "v"(&count[0]), "v"(1));
    out[i] = total;
}
