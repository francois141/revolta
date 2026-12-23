	.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
	.amdhsa_code_object_version 6
	.text
	.protected	scalar_compare_immediates ; -- Begin function scalar_compare_immediates
	.globl	scalar_compare_immediates
	.p2align	8
	.type	scalar_compare_immediates,@function
scalar_compare_immediates:              ; @scalar_compare_immediates
; %bb.0:
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	;;#ASMSTART
	s_mov_b32 s2, -1
	s_cmpk_gt_i32 s2, 0xffc0
	s_cselect_b32 s2, 1, 0
	;;#ASMEND
	v_lshlrev_b32_e32 v0, 3, v0
	v_mov_b32_e32 v1, s2
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[0:1]
	;;#ASMSTART
	s_mov_b32 s2, 0xffd0
	s_cmpk_gt_u32 s2, 0xffc0
	s_cselect_b32 s2, 1, 0
	;;#ASMEND
	s_nop 0
	v_mov_b32_e32 v1, s2
	global_store_dword v0, v1, s[0:1] offset:4
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel scalar_compare_immediates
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
		.amdhsa_next_free_vgpr 2
		.amdhsa_next_free_sgpr 3
		.amdhsa_accum_offset 4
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
	.size	scalar_compare_immediates, .Lfunc_end0-scalar_compare_immediates
                                        ; -- End function
	.set scalar_compare_immediates.num_vgpr, 2
	.set scalar_compare_immediates.num_agpr, 0
	.set scalar_compare_immediates.numbered_sgpr, 3
	.set scalar_compare_immediates.private_seg_size, 0
	.set scalar_compare_immediates.uses_vcc, 0
	.set scalar_compare_immediates.uses_flat_scratch, 0
	.set scalar_compare_immediates.has_dyn_sized_stack, 0
	.set scalar_compare_immediates.has_recursion, 0
	.set scalar_compare_immediates.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 144
; TotalNumSgprs: 9
; NumVgprs: 2
; NumAgprs: 0
; TotalNumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 9
; NumVGPRsForWavesPerEU: 2
; AccumOffset: 4
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 0
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	__clang_ocl_kern_imp_scalar_compare_immediates ; -- Begin function __clang_ocl_kern_imp_scalar_compare_immediates
	.globl	__clang_ocl_kern_imp_scalar_compare_immediates
	.p2align	2
	.type	__clang_ocl_kern_imp_scalar_compare_immediates,@function
__clang_ocl_kern_imp_scalar_compare_immediates: ; @__clang_ocl_kern_imp_scalar_compare_immediates
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v2, 0x3ff, v31
	v_lshlrev_b32_e32 v2, 3, v2
	v_mov_b32_e32 v3, 0
	v_lshl_add_u64 v[0:1], v[0:1], 0, v[2:3]
	;;#ASMSTART
	s_mov_b32 s0, -1
	s_cmpk_gt_i32 s0, 0xffc0
	s_cselect_b32 s0, 1, 0
	;;#ASMEND
	s_nop 0
	v_mov_b32_e32 v2, s0
	global_store_dword v[0:1], v2, off
	;;#ASMSTART
	s_mov_b32 s0, 0xffd0
	s_cmpk_gt_u32 s0, 0xffc0
	s_cselect_b32 s0, 1, 0
	;;#ASMEND
	s_nop 0
	v_mov_b32_e32 v2, s0
	global_store_dword v[0:1], v2, off offset:4
	s_waitcnt vmcnt(0)
	s_setpc_b64 s[30:31]
.Lfunc_end1:
	.size	__clang_ocl_kern_imp_scalar_compare_immediates, .Lfunc_end1-__clang_ocl_kern_imp_scalar_compare_immediates
                                        ; -- End function
	.set __clang_ocl_kern_imp_scalar_compare_immediates.num_vgpr, 32
	.set __clang_ocl_kern_imp_scalar_compare_immediates.num_agpr, 0
	.set __clang_ocl_kern_imp_scalar_compare_immediates.numbered_sgpr, 32
	.set __clang_ocl_kern_imp_scalar_compare_immediates.private_seg_size, 0
	.set __clang_ocl_kern_imp_scalar_compare_immediates.uses_vcc, 0
	.set __clang_ocl_kern_imp_scalar_compare_immediates.uses_flat_scratch, 0
	.set __clang_ocl_kern_imp_scalar_compare_immediates.has_dyn_sized_stack, 0
	.set __clang_ocl_kern_imp_scalar_compare_immediates.has_recursion, 0
	.set __clang_ocl_kern_imp_scalar_compare_immediates.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 164
; TotalNumSgprs: 38
; NumVgprs: 32
; NumAgprs: 0
; TotalNumVgprs: 32
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 32
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 32
	.text
	.ident	"Homebrew clang version 21.1.8"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .actual_access:  write_only
        .address_space:  global
        .is_restrict:    true
        .offset:         0
        .size:           8
        .type_name:      'uint*'
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 8
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 64
    .name:           scalar_compare_immediates
    .private_segment_fixed_size: 0
    .reqd_workgroup_size:
      - 64
      - 1
      - 1
    .sgpr_count:     9
    .sgpr_spill_count: 0
    .symbol:         scalar_compare_immediates.kd
    .uses_dynamic_stack: false
    .vgpr_count:     2
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx950
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
