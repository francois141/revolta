	.amdgcn_target "amdgcn-amd-amdhsa--gfx950:xnack-"
	.amdhsa_code_object_version 6
	.text
	.protected	buffer_components       ; -- Begin function buffer_components
	.globl	buffer_components
	.p2align	8
	.type	buffer_components,@function
buffer_components:                      ; @buffer_components
; %bb.0:
	s_load_dwordx4 s[0:3], s[0:1], 0x0
	s_mov_b32 s7, 0x20000
	v_lshlrev_b32_e32 v4, 2, v0
	v_lshlrev_b32_e32 v5, 4, v0
	s_movk_i32 s6, 0x100
	s_waitcnt lgkmcnt(0)
	s_and_b32 s5, s1, 0xffff
	s_mov_b32 s4, s0
	s_and_b32 s9, s3, 0xffff
	s_movk_i32 s10, 0x3e8
	s_mov_b32 s8, s2
	s_mov_b32 s11, s7
	;;#ASMSTART
	buffer_load_dwordx4 v[0:3], v4, s[4:7], 0 offen
	s_waitcnt vmcnt(0)
	buffer_store_dwordx4 v[0:3], v5, s[8:11], 0 offen
	;;#ASMEND
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel buffer_components
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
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
		.amdhsa_next_free_vgpr 6
		.amdhsa_next_free_sgpr 12
		.amdhsa_accum_offset 8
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
	.size	buffer_components, .Lfunc_end0-buffer_components
                                        ; -- End function
	.set buffer_components.num_vgpr, 6
	.set buffer_components.num_agpr, 0
	.set buffer_components.numbered_sgpr, 12
	.set buffer_components.private_seg_size, 0
	.set buffer_components.uses_vcc, 0
	.set buffer_components.uses_flat_scratch, 0
	.set buffer_components.has_dyn_sized_stack, 0
	.set buffer_components.has_recursion, 0
	.set buffer_components.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 116
; TotalNumSgprs: 18
; NumVgprs: 6
; NumAgprs: 0
; TotalNumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 18
; NumVGPRsForWavesPerEU: 6
; AccumOffset: 8
; Occupancy: 8
; WaveLimiterHint : 0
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
	.protected	__clang_ocl_kern_imp_buffer_components ; -- Begin function __clang_ocl_kern_imp_buffer_components
	.globl	__clang_ocl_kern_imp_buffer_components
	.p2align	2
	.type	__clang_ocl_kern_imp_buffer_components,@function
__clang_ocl_kern_imp_buffer_components: ; @__clang_ocl_kern_imp_buffer_components
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v6, v0
	v_and_b32_e32 v0, 0x3ff, v31
	v_mov_b32_e32 v9, 0x20000
	v_lshlrev_b32_e32 v14, 2, v0
	v_lshlrev_b32_e32 v0, 4, v0
	v_and_b32_e32 v7, 0xffff, v1
	v_mov_b32_e32 v8, 0x100
	v_and_b32_e32 v3, 0xffff, v3
	v_mov_b32_e32 v4, 0x3e8
	v_mov_b32_e32 v5, v9
	;;#ASMSTART
	buffer_load_dwordx4 v[10:13], v14, v[6:9], 0 offen
	s_waitcnt vmcnt(0)
	buffer_store_dwordx4 v[10:13], v0, v[2:5], 0 offen
	;;#ASMEND
	s_setpc_b64 s[30:31]
.Lfunc_end1:
	.size	__clang_ocl_kern_imp_buffer_components, .Lfunc_end1-__clang_ocl_kern_imp_buffer_components
                                        ; -- End function
	.set __clang_ocl_kern_imp_buffer_components.num_vgpr, 32
	.set __clang_ocl_kern_imp_buffer_components.num_agpr, 0
	.set __clang_ocl_kern_imp_buffer_components.numbered_sgpr, 32
	.set __clang_ocl_kern_imp_buffer_components.private_seg_size, 0
	.set __clang_ocl_kern_imp_buffer_components.uses_vcc, 0
	.set __clang_ocl_kern_imp_buffer_components.uses_flat_scratch, 0
	.set __clang_ocl_kern_imp_buffer_components.has_dyn_sized_stack, 0
	.set __clang_ocl_kern_imp_buffer_components.has_recursion, 0
	.set __clang_ocl_kern_imp_buffer_components.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 120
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
        .offset:         8
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           buffer_components
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         buffer_components.kd
    .uses_dynamic_stack: false
    .vgpr_count:     6
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx950:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
