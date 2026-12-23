; Hand-written for gfx950: the 16-bit, saturating, 64-bit shift, bit search, sign extension and
; byte- or word-selecting SDWA instructions on concrete words, and the words of VCC and EXEC as
; sources. Each writes one row.
	.amdgcn_target "amdgcn-amd-amdhsa--gfx950:xnack-"
	.text
	.globl	integer_ops
	.p2align	8
	.type	integer_ops,@function
integer_ops:
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mul_u32_u24_e32 v1, 0x12345, v0
	v_mul_i32_i24_e32 v2, -7, v0
	s_waitcnt lgkmcnt(0)
	s_ff1_i32_b32 s4, 24
	s_ff1_i32_b64 s5, 0
	s_sext_i32_i8 s6, 0x1f0
	s_sext_i32_i16 s7, 0x18000
	s_flbit_i32_b32 s8, 24
	v_cmp_lt_u32_e32 vcc, 35, v0
	v_mbcnt_lo_u32_b32 v3, exec_lo, 0
	v_mbcnt_hi_u32_b32 v3, exec_hi, v3
	v_lshlrev_b32_e32 v4, 2, v3
	v_mul_lo_u16_e64 v5, v1, v2
	global_store_dword v4, v5, s[0:1] offset:0
	v_mul_lo_u16_e32 v5, v1, v2
	global_store_dword v4, v5, s[0:1] offset:256
	v_lshlrev_b16_e32 v5, 3, v1
	global_store_dword v4, v5, s[0:1] offset:512
	v_min_i16_e32 v5, v1, v2
	global_store_dword v4, v5, s[0:1] offset:768
	v_max_u16_e32 v5, v1, v2
	global_store_dword v4, v5, s[0:1] offset:1024
	v_lshlrev_b32_e64 v5, s4, v1
	global_store_dword v4, v5, s[0:1] offset:1280
	v_add_u32_e64 v5, v1, v2 clamp
	global_store_dword v4, v5, s[0:1] offset:1536
	v_sub_u32_e64 v5, v0, 9 clamp
	global_store_dword v4, v5, s[0:1] offset:1792
	v_sub_u32_e64 v5, v0, 9
	global_store_dword v4, v5, s[0:1] offset:2048
	v_and_b32_e32 v5, vcc_hi, v1
	global_store_dword v4, v5, s[0:1] offset:2304
	v_and_b32_e32 v5, vcc_lo, v1
	global_store_dword v4, v5, s[0:1] offset:2560
	v_ffbh_u32_e32 v5, v0
	global_store_dword v4, v5, s[0:1] offset:2816
	v_ffbl_b32_e32 v5, v0
	global_store_dword v4, v5, s[0:1] offset:3072
	v_mov_b32_e32 v8, v1
	v_mov_b32_e32 v9, v2
	v_lshrrev_b64 v[6:7], 5, v[8:9]
	global_store_dword v4, v6, s[0:1] offset:3328
	v_ashrrev_i64 v[6:7], 37, v[8:9]
	v_add_u32_e32 v4, 0xe00, v4
	global_store_dword v4, v6, s[0:1] offset:0
	global_store_dword v4, v7, s[0:1] offset:256
	v_mov_b32_e32 v5, s4
	global_store_dword v4, v5, s[0:1] offset:512
	v_mov_b32_e32 v5, s5
	global_store_dword v4, v5, s[0:1] offset:768
	v_mov_b32_e32 v5, s6
	global_store_dword v4, v5, s[0:1] offset:1024
	v_mov_b32_e32 v5, s7
	global_store_dword v4, v5, s[0:1] offset:1280
	v_mov_b32_e32 v5, s8
	global_store_dword v4, v5, s[0:1] offset:1536
	v_mul_lo_u16_sdwa v5, v1, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:DWORD
	global_store_dword v4, v5, s[0:1] offset:1792
	v_lshrrev_b32_sdwa v5, v0, v2 dst_sel:BYTE_1 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
	global_store_dword v4, v5, s[0:1] offset:2048
	v_add_u32_sdwa v5, sext(v2), v1 dst_sel:BYTE_2 dst_unused:UNUSED_SEXT src0_sel:BYTE_0 src1_sel:BYTE_2
	global_store_dword v4, v5, s[0:1] offset:2304
	v_mov_b32_e32 v5, v1
	v_sub_u16_sdwa v5, v0, v2 dst_sel:BYTE_3 dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:WORD_1
	global_store_dword v4, v5, s[0:1] offset:2560
	v_bitop3_b16 v5, v1, v2, v0 bitop3:0xec
	global_store_dword v4, v5, s[0:1] offset:2816
	v_cmp_gt_u16_e64 s[10:11], v1, v2
	v_cndmask_b32_e64 v5, 0, 1, s[10:11]
	global_store_dword v4, v5, s[0:1] offset:3072
	v_cmp_lt_i16_e32 vcc, v2, v1
	v_cndmask_b32_e64 v5, 0, 1, vcc
	global_store_dword v4, v5, s[0:1] offset:3328
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel integer_ops
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 8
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
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 40
		.amdhsa_accum_offset 32
		.amdhsa_reserve_vcc 1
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
	.size	integer_ops, .Lfunc_end0-integer_ops
