	.amdgcn_target "amdgcn-amd-amdhsa--gfx950:xnack-"
	.text
	.globl ww_race
	.type ww_race,@function
ww_race:
	s_load_dwordx4 s[0:3], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v2, 2, v0
	global_load_dword v1, v2, s[0:1]
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 63, v0
	v_lshlrev_b32_e32 v3, 2, v3
	global_store_dword v3, v1, s[2:3]
	s_endpgm
.Lfunc_end_ww_race:
	.size ww_race, .Lfunc_end_ww_race-ww_race
	.amdhsa_kernel ww_race
		.amdhsa_group_segment_fixed_size 512
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 6
		.amdhsa_next_free_sgpr 9
	.end_amdhsa_kernel
