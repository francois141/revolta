// A four-dword buffer access past the end of its buffer is range-checked per dword: lane `i`
// copies `a[i..i + 4]` to `out[4i..4i + 4]`, both buffers ending inside a lane's access.
__kernel void buffer_components(__global const float *a, __global float *out) {
    unsigned i = __builtin_amdgcn_workitem_id_x();
    unsigned load = 4 * i, store = 16 * i;
    ulong from = (ulong)a, to = (ulong)out;
    uint4 source = (uint4)((uint)from, (uint)(from >> 32) & 0xffff, 64 * 4, 0x20000);
    uint4 target = (uint4)((uint)to, (uint)(to >> 32) & 0xffff, 62 * 16 + 8, 0x20000);
    uint4 words;
    __asm__ volatile(
        "buffer_load_dwordx4 %0, %1, %3, 0 offen\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "buffer_store_dwordx4 %0, %2, %4, 0 offen"
        : "=&v"(words) : "v"(load), "v"(store), "s"(source), "s"(target));
}
