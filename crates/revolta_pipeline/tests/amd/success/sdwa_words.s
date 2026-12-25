	.amdgcn_target "amdgcn-amd-amdhsa--gfx950:xnack-"
	.amdhsa_code_object_version 6
	.text
	.protected	sdwa_words              ; -- Begin function sdwa_words
	.globl	sdwa_words
	.p2align	8
	.type	sdwa_words,@function
sdwa_words:                             ; @sdwa_words
; %bb.0:
	s_load_dwordx4 s[4:7], s[0:1], 0x0
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	v_lshlrev_b32_e32 v0, 2, v0
	s_mov_b32 s2, 0x8000
	v_mov_b32_e32 v3, 0x403f80
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[4:5]
	global_load_dword v2, v0, s[6:7]
	v_mov_b32_e32 v6, 0xffff0040
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_cvt_pk_bf16_f32 v1, v1, v2
	;;#ASMEND
	s_nop 0
	;;#ASMSTART
	v_xor_b32_sdwa v1, v1, s2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
	;;#ASMEND
	;;#ASMSTART
	v_lshlrev_b32_sdwa v2, 24, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
	;;#ASMEND
	global_load_dword v4, v0, s[6:7]
	global_load_dword v5, v0, s[4:5]
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_cmp_eq_u32_sdwa vcc, v3, v6 src0_sel:BYTE_2 src1_sel:BYTE_0
	v_cndmask_b32_e32 v3, v5, v4, vcc
	;;#ASMEND
	global_store_dword v0, v1, s[0:1]
	global_store_dword v0, v2, s[0:1] offset:256
	global_store_dword v0, v3, s[0:1] offset:512
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel sdwa_words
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
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 8
		.amdhsa_accum_offset 8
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
	.size	sdwa_words, .Lfunc_end0-sdwa_words
                                        ; -- End function
	.set sdwa_words.num_vgpr, 7
	.set sdwa_words.num_agpr, 0
	.set sdwa_words.numbered_sgpr, 8
	.set sdwa_words.private_seg_size, 0
	.set sdwa_words.uses_vcc, 1
	.set sdwa_words.uses_flat_scratch, 0
	.set sdwa_words.has_dyn_sized_stack, 0
	.set sdwa_words.has_recursion, 0
	.set sdwa_words.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 200
; TotalNumSgprs: 14
; NumVgprs: 7
; NumAgprs: 0
; TotalNumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 7
; AccumOffset: 8
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 1
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	__clang_ocl_kern_imp_sdwa_words ; -- Begin function __clang_ocl_kern_imp_sdwa_words
	.globl	__clang_ocl_kern_imp_sdwa_words
	.p2align	2
	.type	__clang_ocl_kern_imp_sdwa_words,@function
__clang_ocl_kern_imp_sdwa_words:        ; @__clang_ocl_kern_imp_sdwa_words
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v6, 0x3ff, v31
	v_lshlrev_b32_e32 v6, 2, v6
	v_mov_b32_e32 v7, 0
	v_lshl_add_u64 v[2:3], v[2:3], 0, v[6:7]
	v_lshl_add_u64 v[0:1], v[0:1], 0, v[6:7]
	global_load_dword v8, v[2:3], off
	global_load_dword v9, v[0:1], off
	s_mov_b32 s0, 0x8000
	v_mov_b32_e32 v10, 0x403f80
	v_mov_b32_e32 v11, 0xffff0040
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_cvt_pk_bf16_f32 v8, v9, v8
	;;#ASMEND
	s_nop 0
	;;#ASMSTART
	v_xor_b32_sdwa v8, v8, s0 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
	;;#ASMEND
	;;#ASMSTART
	v_lshlrev_b32_sdwa v9, 24, v10 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
	;;#ASMEND
	global_load_dword v2, v[2:3], off
	global_load_dword v3, v[0:1], off
	v_lshl_add_u64 v[0:1], v[4:5], 0, v[6:7]
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_cmp_eq_u32_sdwa vcc, v10, v11 src0_sel:BYTE_2 src1_sel:BYTE_0
	v_cndmask_b32_e32 v2, v3, v2, vcc
	;;#ASMEND
	global_store_dword v[0:1], v8, off
	global_store_dword v[0:1], v9, off offset:256
	global_store_dword v[0:1], v2, off offset:512
	s_waitcnt vmcnt(0)
	s_setpc_b64 s[30:31]
.Lfunc_end1:
	.size	__clang_ocl_kern_imp_sdwa_words, .Lfunc_end1-__clang_ocl_kern_imp_sdwa_words
                                        ; -- End function
	.set __clang_ocl_kern_imp_sdwa_words.num_vgpr, 32
	.set __clang_ocl_kern_imp_sdwa_words.num_agpr, 0
	.set __clang_ocl_kern_imp_sdwa_words.numbered_sgpr, 32
	.set __clang_ocl_kern_imp_sdwa_words.private_seg_size, 0
	.set __clang_ocl_kern_imp_sdwa_words.uses_vcc, 1
	.set __clang_ocl_kern_imp_sdwa_words.uses_flat_scratch, 0
	.set __clang_ocl_kern_imp_sdwa_words.has_dyn_sized_stack, 0
	.set __clang_ocl_kern_imp_sdwa_words.has_recursion, 0
	.set __clang_ocl_kern_imp_sdwa_words.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 224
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
      - .address_space:  global
        .is_const:       true
        .offset:         0
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .offset:         8
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           sdwa_words
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         sdwa_words.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx950:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
