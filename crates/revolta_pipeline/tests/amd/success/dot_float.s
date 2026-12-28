	.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
	.text
dot_float:
	s_load_dwordx4 s[0:3], s[0:1], 0
	s_waitcnt lgkmcnt(0)
	global_load_dwordx2 v[2:3], v0, s[0:1]
	v_mov_b32_e32 v1, 0x40003f80
	s_mov_b32 s4, 0x40004000
	v_dot2_f32_f16 v4, v1, s4, 1.0
	v_dot2_f32_bf16 v5, v1, s4, 1.0
	global_store_dwordx2 v0, v[4:5], s[2:3]

	v_dot2c_f32_f16_e32 v4, 0x40004000, v1
	v_dot2c_f32_bf16_e64 v5, v1, s4
	global_store_dwordx2 v0, v[4:5], s[2:3] offset:8

	v_dot2_f32_f16_e64 v4, v1, v1, 0
	v_dot2c_f32_bf16 v5, v0, v0
	global_store_dwordx2 v0, v[4:5], s[2:3] offset:16

	s_waitcnt vmcnt(0)
	v_cvt_pk_f16_f32 v4, v2, v3
	v_cvt_pk_bf16_f32 v5, v2, v3
	v_mov_b32_e32 v6, 0x00003c00
	v_mov_b32_e32 v7, 0x3f800000
	v_dot2_f32_f16 v4, v4, v6, 0
	v_dot2_f32_bf16 v5, v5, v7, 0
	global_store_dwordx2 v0, v[4:5], s[2:3] offset:24

	v_dot2_f32_f16 v4, 0x3118, 1.0, 0
	v_dot2_f32_bf16 v5, 0.15915494, 1.0, 0
	global_store_dwordx2 v0, v[4:5], s[2:3] offset:32
	s_endpgm

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel dot_float
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 0
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 5
		.amdhsa_accum_offset 8
	.end_amdhsa_kernel
