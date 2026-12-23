; Hand-written for gfx950: C = A * B for a 16 x 128 E4M3 A and a 128 x 16 E4M3 B, stored transposed
; as `[N, K]`, with one v_mfma_f32_16x16x128_f8f6f4. Lane `l` holds row `l % 16` of A and of B's
; transpose over the 32 K elements from `32 * (l / 16)`, and receives rows `4 * (l / 16)` to
; `4 * (l / 16) + 3` of C's column `l % 16`.
	.amdgcn_target "amdgcn-amd-amdhsa--gfx950:xnack-"
	.amdhsa_code_object_version 6
	.text
	.protected	mfma_fp8_matmul
	.globl	mfma_fp8_matmul
	.p2align	8
	.type	mfma_fp8_matmul,@function
mfma_fp8_matmul:
	s_load_dwordx4 s[4:7], s[0:1], 0x0
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	v_and_b32_e32 v1, 15, v0
	v_lshrrev_b32_e32 v16, 4, v0
	v_lshlrev_b32_e32 v17, 2, v1
	v_add_lshl_u32 v18, v17, v16, 5
	s_waitcnt lgkmcnt(0)
	global_load_dwordx4 v[0:3], v18, s[4:5]
	global_load_dwordx4 v[4:7], v18, s[4:5] offset:16
	global_load_dwordx4 v[8:11], v18, s[6:7]
	global_load_dwordx4 v[12:15], v18, s[6:7] offset:16
	v_lshl_or_b32 v16, v16, 8, v17
	s_waitcnt vmcnt(0)
	v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], 0
	s_nop 7
	s_nop 7
	s_nop 7
	global_store_dword v16, a0, s[0:1]
	global_store_dword v16, a1, s[0:1] offset:64
	global_store_dword v16, a2, s[0:1] offset:128
	global_store_dword v16, a3, s[0:1] offset:192
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel mfma_fp8_matmul
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 24
		.amdhsa_next_free_sgpr 8
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	mfma_fp8_matmul, .Lfunc_end0-mfma_fp8_matmul
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     4
    .args:
      - .address_space:  global
        .is_const:       true
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .max_flat_workgroup_size: 64
    .name:           mfma_fp8_matmul
    .private_segment_fixed_size: 0
    .sgpr_count:     8
    .sgpr_spill_count: 0
    .symbol:         mfma_fp8_matmul.kd
    .vgpr_count:     24
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx950:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
