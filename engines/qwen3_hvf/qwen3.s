// ============================================================================
// qwen3.s — Bare-Metal ARM64 OS Kernel for Qwen3-4B (Q8T4 SDOT + SMMLA + Metal)
// ============================================================================
// 100% Pure AArch64 Assembly (ARMv8.6 FEAT_I8MM SMMLA + DotProd SDOT + SMP).
// Zero Linux kernel. Zero UEFI. Zero C. Zero libc.
//
// Upgrades in v2:
//   1. Lossless Q8T4 Cache-Aligned Weight Layout:
//      4 rows x 32 cols contiguous 128B-aligned int8 blocks (`ldp` + `prfm`)
//      paired with contiguous 4xfp16 scale vectors (`ldr d4, [x9], #8`) —
//      100% bit-identical to Q8_0 with zero cache-line splits!
//   2. 8-Token Batched Hardware `SMMLA` (`FEAT_I8MM`) Prompt Prefill:
//      Processes prompt tokens 8 at a time (`4 rows x 8 tokens` register tile),
//      reading the 4.0 GiB weights once per 8 tokens instead of 8 times!
//   3. Hybrid Zero-Copy Unified Memory Metal GPU Doorbell (`--metal`, `hvc #4`):
//      Optional paravirtualized GPU hypercall sharing Guest Physical RAM
//      zero-copy with the M4 10-core Apple GPU while keeping boot, control,
//      sampling, token decoding, and CNTVCT_EL0 timing in bare-metal EL1.
//
// Hypercall ABI:
//   hvc #0 : Poweroff / exit calling vCPU
//   hvc #1 : Console write (x0 = guest ptr, x1 = byte len)
//   hvc #2 : Read next ChatML user turn -> appends prompt tokens, returns count
//   hvc #3 : Spawn secondary SMP worker vCPUs (x0 = _ap_start entry GPA)
//   hvc #4 : Metal GPU zero-copy forward doorbell (x0=tok_ptr/tok, x1=pos, x2=batch_and_flags)
//   hvc #5 : Apple AMX zero-copy 8-token Q8T4 GEMM doorbell (x0=SMP mailbox GPA)
// ============================================================================

.global _start
.text
.align 4

// ----------------------------------------------------------------------------
// ModelDesc offsets at x28 = 0x4003_0000
// ----------------------------------------------------------------------------
.equ MD_DIM,            0x00    // 2560
.equ MD_HIDDEN_DIM,     0x08    // 9728
.equ MD_N_LAYERS,       0x10    // 36
.equ MD_N_HEADS,        0x18    // 32
.equ MD_N_KV_HEADS,     0x20    // 8
.equ MD_HEAD_DIM,       0x28    // 128
.equ MD_Q_DIM,          0x30    // 4096
.equ MD_KV_DIM,         0x38    // 1024
.equ MD_KV_MUL,         0x40    // 4
.equ MD_VOCAB_SIZE,     0x48    // 151936
.equ MD_MAX_SEQ_LEN,    0x50    // 2048
.equ MD_RMS_EPS,        0x58    // float32 1e-6f

// Global weights (Q8T4 has two pointers: _QS and _SC)
.equ MD_W_TOK_EMB_QS,   0x60
.equ MD_W_TOK_EMB_SC,   0x68
.equ MD_W_OUT_NORM,     0x70    // F32 [dim]
.equ MD_W_CLS_QS,       0x78
.equ MD_W_CLS_SC,       0x80
.equ MD_LAYER_TBL,      0x88    // 0x4003_1000 (18 * 8 = 144 bytes per layer)

// Activation buffers (sized for batch up to 8 tokens!)
.equ MD_BUF_X,          0x90    // float32[8 * 2560]  (80 KB)
.equ MD_BUF_XB,         0x98    // float32[8 * 4096]  (128 KB)
.equ MD_BUF_XB2,        0xA0    // float32[8 * 4096]  (128 KB)
.equ MD_BUF_HB,         0xA8    // float32[8 * 9728]  (312 KB)
.equ MD_BUF_HB2,        0xB0    // float32[8 * 9728]  (312 KB)
.equ MD_BUF_Q,          0xB8    // float32[8 * 4096]  (128 KB)
.equ MD_BUF_XQ8_D,      0xC0    // float32[8 * 512]   (16 KB)
.equ MD_BUF_XQ8_QS,     0xC8    // int8[8 * 16384]    (128 KB)
.equ MD_BUF_XQ8_PACK,   0xD0    // SMMLA packed int8  (128 KB)
.equ MD_BUF_ATT,        0xD8    // float32[32 * 2048] (256 KB)
.equ MD_BUF_LOGITS,     0xE0    // float32[151936]    (608 KB)
.equ MD_BUF_KCACHE,     0xE8    // 0x4400_0000        (288 MiB)
.equ MD_BUF_VCACHE,     0xF0    // 0x5600_0000        (288 MiB)

.equ MD_ROPE_COS,       0xF8
.equ MD_ROPE_SIN,       0x100
.equ MD_TOK_OFF,        0x108
.equ MD_TOK_LEN,        0x110
.equ MD_TOK_BLOB,       0x118
.equ MD_SMP_MBOX,       0x120   // 0x4004_0000
.equ MD_RNG_STATE,      0x128
.equ MD_JOB_SEQ,        0x130
.equ MD_NUM_BUF,        0x138

// LayerWeights entry offsets (18 * 8 = 144 bytes per layer)
.equ LW_ATTN_NORM,      0x00    // F32  [dim]
.equ LW_WQ_QS,          0x08    // Q8T4 [q_dim, dim] qs
.equ LW_WQ_SC,          0x10    // Q8T4 [q_dim, dim] sc
.equ LW_WK_QS,          0x18    // Q8T4 [kv_dim, dim] qs
.equ LW_WK_SC,          0x20    // Q8T4 [kv_dim, dim] sc
.equ LW_WV_QS,          0x28    // Q8T4 [kv_dim, dim] qs
.equ LW_WV_SC,          0x30    // Q8T4 [kv_dim, dim] sc
.equ LW_Q_NORM,         0x38    // F32  [head_dim]
.equ LW_K_NORM,         0x40    // F32  [head_dim]
.equ LW_WO_QS,          0x48    // Q8T4 [dim, q_dim] qs
.equ LW_WO_SC,          0x50    // Q8T4 [dim, q_dim] sc
.equ LW_FFN_NORM,       0x58    // F32  [dim]
.equ LW_WGATE_QS,       0x60    // Q8T4 [hidden_dim, dim] qs
.equ LW_WGATE_SC,       0x68    // Q8T4 [hidden_dim, dim] sc
.equ LW_WUP_QS,         0x70    // Q8T4 [hidden_dim, dim] qs
.equ LW_WUP_SC,         0x78    // Q8T4 [hidden_dim, dim] sc
.equ LW_WDOWN_QS,       0x80    // Q8T4 [dim, hidden_dim] qs
.equ LW_WDOWN_SC,       0x88    // Q8T4 [dim, hidden_dim] sc
.equ LW_STRIDE,         0x90    // 144 bytes

// Boot config offsets at 0x4002_0000
.equ CFG_RNG_SEED,      0x00
.equ CFG_TEMPERATURE,   0x08
.equ CFG_MAX_NEW_TOKS,  0x0C
.equ CFG_INTERACTIVE,   0x10
.equ CFG_N_CPUS,        0x14
.equ CFG_EOS_ID,        0x18
.equ CFG_EOT_ID,        0x1C
.equ CFG_N_PROMPT_TOKS, 0x20
.equ CFG_USE_METAL,     0x24    // 0 = pure ARM64 CPU, 1 = zero-copy Metal doorbell
.equ CFG_USE_AMX,       0x28    // 0 = pure EL1 SMMLA, 1 = zero-copy AMX doorbell (hvc #5)
.equ CFG_PROMPT_TOKS,   0x1000  // uint32[8192]

// SMP Mailbox offsets at 0x4004_0000
.equ MBOX_OUT,          0x00
.equ MBOX_XD,           0x08
.equ MBOX_XQS,          0x10    // x_qs (decode) or x_pack (batch8 SMMLA)
.equ MBOX_W_QS,         0x18
.equ MBOX_W_SC,         0x20
.equ MBOX_N,            0x28
.equ MBOX_D,            0x30
.equ MBOX_OUT_STRIDE,   0x38    // byte stride between tokens in output (d*4 or kv_dim*4)
.equ MBOX_CMD,          0x40    // 0 = SDOT 1-tok, 1 = shutdown, 2 = SMMLA 8-tok batch
.equ MBOX_X_F32,        0x48    // raw FP32 A[8, n] GPA for hvc #5 AMX doorbell
.equ MBOX_SEQ,          0x80
.equ MBOX_NEXT_GRP,     0xC0
.equ MBOX_DONE_BASE,    0x100

// ============================================================================
// 1. Bootstrap Processor (vCPU 0) Entry
// ============================================================================
_start:
    movz    x0, #0x4008, lsl #16
    add     sp, x0, #0x8000

    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb

    // Build Stage-1 Level-1 Page Table at 0x4001_0000 (1 GiB Huge Block Pages)
    movz    x1, #0x4001, lsl #16
    mov     x2, #512
.Lzero_l1:
    str     xzr, [x1], #8
    subs    x2, x2, #1
    b.ne    .Lzero_l1

    movz    x1, #0x4001, lsl #16
    // Entry 1: 0x0_4000_0000 .. 0x0_7FFF_FFFF (1 GiB Guest Scratch + KV RAM)
    movz    x2, #0x4000, lsl #16
    movk    x2, #0x0701
    str     x2, [x1, #8]

    // Entries 4..11: 0x1_0000_0000 .. 0x2_FFFF_FFFF (8 GiB Q8T4 weight region)
    mov     x3, #4
    movz    x4, #0x0001, lsl #32
    movk    x4, #0x0701
    movz    x5, #0x4000, lsl #16
.Lmap_w_1g:
    str     x4, [x1, x3, lsl #3]
    add     x4, x4, x5
    add     x3, x3, #1
    cmp     x3, #12
    b.lt    .Lmap_w_1g

    bl      enable_mmu_and_caches

    movz    x28, #0x4003, lsl #16       // Global ModelDesc pointer

    movz    x9, #0x4002, lsl #16
    ldr     x10, [x9, #CFG_RNG_SEED]
    cbnz    x10, .Lseed_ready
    mrs     x10, cntvct_el0
    orr     x10, x10, #1
.Lseed_ready:
    str     x10, [x28, #MD_RNG_STATE]
    str     xzr, [x28, #MD_JOB_SEQ]

    // Spawn secondary SMP worker vCPUs if running in CPU mode
    ldr     w11, [x9, #CFG_USE_METAL]
    cbnz    w11, .Lskip_workers
    adr     x0, _ap_start
    hvc     #3
.Lskip_workers:

    bl      print_boot_banner

    mov     x20, #0                     // Persistent KV-cache pos = 0

.Lturn_loop:
    movz    x19, #0x4002, lsl #16
    ldr     w21, [x19, #CFG_N_PROMPT_TOKS]
    cbz     w21, .Lshutdown_all

    mrs     x22, cntvct_el0             // prefill start ticks
    add     x23, x19, #CFG_PROMPT_TOKS
    mov     x24, #0                     // prompt_idx = 0

    // Check if Metal GPU doorbell mode is active
    ldr     w9, [x19, #CFG_USE_METAL]
    cbnz    w9, .Lprefill_metal

    // ---- Pure ARM64 CPU Prefill: Batched 8-token SMMLA chunks + 1-token tail ----
.Lprefill_batch8_check:
    sub     x9, x21, x24                // remaining prompt tokens
    cmp     x9, #8
    b.lt    .Lprefill_tail1_check

    // If remaining == 8, the 8th token IS the final prompt token -> need logits!
    // Process batches of 8 without logits whenever remaining > 8, or with logits on last!
    add     x0, x23, x24, lsl #2        // &prompt_tokens[prompt_idx]
    mov     x1, x20                     // start pos
    cmp     x9, #8
    cset    x2, eq                      // compute_logits_for_last = (remaining == 8)
    bl      qwen3_forward_batch8

    add     x20, x20, #8
    add     x24, x24, #8
    cmp     x24, x21
    b.lt    .Lprefill_batch8_check
    b       .Lprefill_done

.Lprefill_tail1_check:
    cmp     x24, x21
    b.ge    .Lprefill_done
.Lprefill_tail1_loop:
    ldr     w25, [x23, x24, lsl #2]
    mov     x0, x25
    mov     x1, x20
    add     x9, x24, #1
    cmp     x9, x21
    cset    x2, ge                      // compute_logits on final prompt token
    bl      qwen3_forward_single
    add     x20, x20, #1
    add     x24, x24, #1
    cmp     x24, x21
    b.lt    .Lprefill_tail1_loop
    b       .Lprefill_done

.Lprefill_metal:
    // Dispatch entire prompt batch in ONE zero-copy Metal doorbell (`hvc #4`)!
    // x0 = guest GPA of prompt_tokens[0], x1 = start_pos, x2 = (count << 1) | 1 (compute_logits)
    mov     x0, x23
    mov     x1, x20
    lsl     x2, x21, #1
    orr     x2, x2, #1
    hvc     #4
    add     x20, x20, x21

.Lprefill_done:
    mrs     x26, cntvct_el0             // decode start ticks
    sub     x27, x26, x22               // prefill_ticks

    ldr     x0, [x28, #MD_BUF_LOGITS]
    bl      sample_token
    mov     w25, w0
    mov     x24, #0                     // generated_count = 0

.Ldecode_loop:
    ldr     w10, [x19, #CFG_EOS_ID]
    cmp     w25, w10
    b.eq    .Lturn_done
    ldr     w10, [x19, #CFG_EOT_ID]
    cmp     w25, w10
    b.eq    .Lturn_done

    mov     x0, x25
    bl      emit_token_bytes
    add     x24, x24, #1

    ldr     w10, [x19, #CFG_MAX_NEW_TOKS]
    cmp     x24, x10
    b.ge    .Lturn_done
    ldr     x10, [x28, #MD_MAX_SEQ_LEN]
    cmp     x20, x10
    b.ge    .Lturn_done

    ldr     w9, [x19, #CFG_USE_METAL]
    cbnz    w9, .Ldecode_metal

    mov     x0, x25
    mov     x1, x20
    mov     x2, #1
    bl      qwen3_forward_single
    b       .Ldecode_step_done

.Ldecode_metal:
    // Store single token into prompt_tokens[0] and ring zero-copy Metal doorbell
    str     w25, [x23]
    mov     x0, x23
    mov     x1, x20
    mov     x2, #((1 << 1) | 1)         // count=1, compute_logits=1
    hvc     #4

.Ldecode_step_done:
    add     x20, x20, #1
    bl      sample_token
    mov     w25, w0
    b       .Ldecode_loop

.Lturn_done:
    mrs     x0, cntvct_el0
    sub     x0, x0, x26                 // decode_ticks
    mov     x1, x24                     // generated_count
    mov     x2, x27                     // prefill_ticks
    mov     x3, x21                     // prompt_count
    bl      print_turn_stats

    movz    x19, #0x4002, lsl #16
    ldr     w0, [x19, #CFG_INTERACTIVE]
    cbz     w0, .Lshutdown_all

    ldr     x10, [x28, #MD_MAX_SEQ_LEN]
    sub     x10, x10, #128
    cmp     x20, x10
    b.lt    .Lkv_ok
    mov     x20, #0
.Lkv_ok:
    mov     x0, x20
    hvc     #2
    cbz     x0, .Lshutdown_all
    str     w0, [x19, #CFG_N_PROMPT_TOKS]

    mrs     x9, cntvct_el0
    ldr     x10, [x28, #MD_RNG_STATE]
    eor     x10, x10, x9
    orr     x10, x10, #1
    str     x10, [x28, #MD_RNG_STATE]
    b       .Lturn_loop

.Lshutdown_all:
    movz    x19, #0x4002, lsl #16
    ldr     w9, [x19, #CFG_USE_METAL]
    cbnz    w9, .Lhalt_bsp

    ldr     x9,  [x28, #MD_SMP_MBOX]
    mov     x10, #1
    str     x10, [x9, #MBOX_CMD]
    ldr     x11, [x28, #MD_JOB_SEQ]
    add     x11, x11, #1
    str     x11, [x28, #MD_JOB_SEQ]
    add     x12, x9, #MBOX_SEQ
    stlr    x11, [x12]
    sev

.Lhalt_bsp:
    mov     x0, #0
    hvc     #0
.Lbsp_wfi:
    wfi
    b       .Lbsp_wfi

// ============================================================================
// 2. Secondary SMP Worker vCPU Entry (_ap_start, x0 = cpu_id = 1..N-1)
// ============================================================================
.align 4
_ap_start:
    mov     x19, x0
    movz    x1, #0x4008, lsl #16
    add     x1, x1, #0x8000
    add     x1, x1, x19, lsl #15
    mov     sp, x1

    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb

    movz    x1, #0x4001, lsl #16
    bl      enable_mmu_and_caches

    movz    x28, #0x4003, lsl #16
    ldr     x20, [x28, #MD_SMP_MBOX]
    add     x21, x20, #MBOX_SEQ
    add     x22, x20, #MBOX_DONE_BASE
    add     x22, x22, x19, lsl #6
    mov     x23, #0

.Lap_wait_job:
    ldar    x9, [x21]
    cmp     x9, x23
    b.ne    .Lap_got_job
    yield
    b       .Lap_wait_job

.Lap_got_job:
    mov     x23, x9
    ldr     x10, [x20, #MBOX_CMD]
    cmp     x10, #1
    b.eq    .Lap_exit
    cmp     x10, #2
    b.eq    .Lap_run_batch8

    bl      matvec_q8t4_sdot_worker
    stlr    x23, [x22]
    b       .Lap_wait_job

.Lap_run_batch8:
    bl      matmul_q8t4_batch8_smmla_worker
    stlr    x23, [x22]
    b       .Lap_wait_job

.Lap_exit:
    mov     x0, #0
    hvc     #0
.Lap_wfi:
    wfi
    b       .Lap_wfi

enable_mmu_and_caches:
    mov     x0, #0xFF
    msr     mair_el1, x0
    movz    x0, #0x3519
    movk    x0, #0x0080, lsl #16
    movk    x0, #0x0002, lsl #32
    msr     tcr_el1, x0
    msr     ttbr0_el1, x1
    dsb     ish
    isb
    mrs     x0, sctlr_el1
    orr     x0, x0, #(1 << 0)
    orr     x0, x0, #(1 << 2)
    orr     x0, x0, #(1 << 12)
    msr     sctlr_el1, x0
    dsb     ish
    isb
    ret

// ============================================================================
// 3. Lossless Q8T4 Aligned SDOT (Decode) & Batched SMMLA (Prefill) Engines
// ============================================================================

// quantize_f32_to_q8(x_f32: x0, x_d_f32: x1, x_qs_i8: x2, n: x3)
quantize_f32_to_q8:
    lsr     x4, x3, #5                  // n_blocks = n / 32
    adr     x5, .Lconsts
    ldr     s19, [x5, #0x2C]            // 127.0f
.Lq8_blk_loop:
    ldp     q0, q1, [x0, #0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    add     x0, x0, #128

    fabs    v16.4s, v0.4s
    fabs    v17.4s, v1.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v2.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v3.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v4.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v5.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v6.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v7.4s
    fmaxnm  v16.4s, v16.4s, v17.4s
    fmaxnmv s16, v16.4s

    fcmp    s16, #0.0
    b.eq    .Lq8_zero_blk

    fdiv    s17, s16, s19
    str     s17, [x1], #4
    fdiv    s18, s19, s16
    dup     v18.4s, v18.s[0]

    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v18.4s
    fmul    v2.4s, v2.4s, v18.4s
    fmul    v3.4s, v3.4s, v18.4s
    fmul    v4.4s, v4.4s, v18.4s
    fmul    v5.4s, v5.4s, v18.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v18.4s

    fcvtas  v0.4s, v0.4s
    fcvtas  v1.4s, v1.4s
    fcvtas  v2.4s, v2.4s
    fcvtas  v3.4s, v3.4s
    fcvtas  v4.4s, v4.4s
    fcvtas  v5.4s, v5.4s
    fcvtas  v6.4s, v6.4s
    fcvtas  v7.4s, v7.4s

    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h

    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h

    stp     q0, q4, [x2], #32
    subs    x4, x4, #1
    b.ne    .Lq8_blk_loop
    ret

.Lq8_zero_blk:
    str     wzr, [x1], #4
    movi    v0.16b, #0
    stp     q0, q0, [x2], #32
    subs    x4, x4, #1
    b.ne    .Lq8_blk_loop
    ret

// Quantize 8 contiguous vectors X[8, n] and transpose into SMMLA layout:
//   quantize_pack_batch8_smmla(x_base: x0, n: x1)
//   Populates:
//     MD_BUF_XQ8_D   as float32[n_blocks, 8]  (per-block scales of tok 0..7)
//     MD_BUF_XQ8_PACK as [n_blocks, 4 pairs, 4 subblocks, 16B]
quantize_pack_batch8_smmla:
    // If host AMX doorbell (--amx) is enabled, skip EL1 Q8 quantization and stash raw FP32 A[8, n] GPA
    movz    x9, #0x4002, lsl #16
    ldr     w10, [x9, #CFG_USE_AMX]
    cbz     w10, .Lqp8_do_cpu
    ldr     x11, [x28, #MD_SMP_MBOX]
    str     x0,  [x11, #MBOX_X_F32]
    ret
.Lqp8_do_cpu:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0                     // x_base
    mov     x20, x1                     // n cols
    lsr     x21, x20, #5                // n_blocks = n / 32

    // Step 1: Quantize each of the 8 vectors into temporary linear buffers:
    //   raw scales at XQ8_QS + 0x18000 (8 * n_blocks * 4)
    //   raw qs     at XQ8_QS           (8 * n)
    ldr     x22, [x28, #MD_BUF_XQ8_QS]
    add     x23, x22, #0x18000          // temp linear d[8, n_blocks]
    mov     x9, #0                      // tok = 0..7
.Lqp8_tok_loop:
    stp     x9, x21, [sp, #-16]!
    mul     x10, x9, x20
    add     x0, x19, x10, lsl #2        // &X[tok, 0]
    mul     x11, x9, x21
    add     x1, x23, x11, lsl #2        // &tmp_d[tok, 0]
    add     x2, x22, x10                // &tmp_qs[tok, 0]
    mov     x3, x20
    bl      quantize_f32_to_q8
    ldp     x9, x21, [sp], #16
    add     x9, x9, #1
    cmp     x9, #8
    b.lt    .Lqp8_tok_loop

    // Step 2: Interleave scales -> XQ8_D[b, 0..7] and 2x8 int8 tiles -> XQ8_PACK[b, p, s]
    ldr     x10, [x28, #MD_BUF_XQ8_D]   // dst_d
    ldr     x11, [x28, #MD_BUF_XQ8_PACK]// dst_pack
    mov     x12, #0                     // b = 0 .. n_blocks - 1
.Lqp8_blk_pack:
    mov     x13, #0                     // pair p = 0..3 (tok 2p, 2p+1)
.Lqp8_pair_pack:
    lsl     x14, x13, #1                // tokA = 2*p
    add     x15, x14, #1                // tokB = 2*p + 1

    // Copy d[tokA, b] and d[tokB, b] contiguously into dst_d
    mul     x16, x14, x21
    add     x16, x16, x12
    ldr     s0, [x23, x16, lsl #2]
    mul     x17, x15, x21
    add     x17, x17, x12
    ldr     s1, [x23, x17, lsl #2]
    stp     s0, s1, [x10], #8

    // Load 32 int8s of tokA and 32 int8s of tokB at block b, transpose 8B chunks
    mul     x16, x14, x20
    add     x16, x16, x12, lsl #5
    add     x16, x22, x16               // &tmp_qs[tokA, b*32]
    mul     x17, x15, x20
    add     x17, x17, x12, lsl #5
    add     x17, x22, x17               // &tmp_qs[tokB, b*32]

    ldp     q0, q1, [x16]
    ldp     q2, q3, [x17]
    trn1    v4.2d, v0.2d, v2.2d         // s=0: [tokA[0..7],   tokB[0..7]]
    trn2    v5.2d, v0.2d, v2.2d         // s=1: [tokA[8..15],  tokB[8..15]]
    trn1    v6.2d, v1.2d, v3.2d         // s=2: [tokA[16..23], tokB[16..23]]
    trn2    v7.2d, v1.2d, v3.2d         // s=3: [tokA[24..31], tokB[24..31]]
    stp     q4, q5, [x11, #0]
    stp     q6, q7, [x11, #32]
    add     x11, x11, #64

    add     x13, x13, #1
    cmp     x13, #4
    b.lt    .Lqp8_pair_pack

    add     x12, x12, #1
    cmp     x12, x21
    b.lt    .Lqp8_blk_pack

    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// Dispatch 1-token Q8T4 SDOT GEMV across all SMP cores:
//   smp_matvec_q8t4(out: x0, w_qs: x1, w_sc: x2, n: x3, d: x4)
smp_matvec_q8t4:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]

    ldr     x19, [x28, #MD_SMP_MBOX]
    movz    x9, #0x4002, lsl #16
    ldr     w20, [x9, #CFG_N_CPUS]

    ldr     x10, [x28, #MD_BUF_XQ8_D]
    ldr     x11, [x28, #MD_BUF_XQ8_QS]
    str     x0,  [x19, #MBOX_OUT]
    str     x10, [x19, #MBOX_XD]
    str     x11, [x19, #MBOX_XQS]
    str     x1,  [x19, #MBOX_W_QS]
    str     x2,  [x19, #MBOX_W_SC]
    str     x3,  [x19, #MBOX_N]
    str     x4,  [x19, #MBOX_D]
    str     xzr, [x19, #MBOX_CMD]       // cmd = 0 (1-tok SDOT)
    str     xzr, [x19, #MBOX_NEXT_GRP]

    cmp     x20, #1
    b.le    .Lsmp1_single

    ldr     x21, [x28, #MD_JOB_SEQ]
    add     x21, x21, #1
    str     x21, [x28, #MD_JOB_SEQ]
    add     x12, x19, #MBOX_SEQ
    stlr    x21, [x12]

    bl      matvec_q8t4_sdot_worker

    mov     x9, #1
    add     x10, x19, #MBOX_DONE_BASE
    add     x10, x10, #64
.Lsmp1_join:
    ldar    x11, [x10]
    cmp     x11, x21
    b.eq    .Lsmp1_next
    yield
    b       .Lsmp1_join
.Lsmp1_next:
    add     x10, x10, #64
    add     x9, x9, #1
    cmp     x9, x20
    b.lt    .Lsmp1_join
    b       .Lsmp1_ret

.Lsmp1_single:
    bl      matvec_q8t4_sdot_worker
.Lsmp1_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// Dispatch 8-token Q8T4 Batched SMMLA GEMM across all SMP cores:
//   smp_matmul_q8t4_batch8(out_base: x0, w_qs: x1, w_sc: x2, n: x3, d: x4, out_stride_bytes: x5)
smp_matmul_q8t4_batch8:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]

    ldr     x19, [x28, #MD_SMP_MBOX]
    movz    x9, #0x4002, lsl #16
    ldr     w20, [x9, #CFG_N_CPUS]

    ldr     x10, [x28, #MD_BUF_XQ8_D]
    ldr     x11, [x28, #MD_BUF_XQ8_PACK]
    str     x0,  [x19, #MBOX_OUT]
    str     x10, [x19, #MBOX_XD]
    str     x11, [x19, #MBOX_XQS]
    str     x1,  [x19, #MBOX_W_QS]
    str     x2,  [x19, #MBOX_W_SC]
    str     x3,  [x19, #MBOX_N]
    str     x4,  [x19, #MBOX_D]
    str     x5,  [x19, #MBOX_OUT_STRIDE]
    mov     x12, #2
    str     x12, [x19, #MBOX_CMD]       // cmd = 2 (8-tok SMMLA)
    str     xzr, [x19, #MBOX_NEXT_GRP]

    // If host AMX doorbell (--amx) is enabled, knock hvc #5 with SMP mailbox GPA!
    ldr     w10, [x9, #CFG_USE_AMX]
    cbz     w10, .Lsmp8_do_cpu
    mov     x0, x19
    hvc     #5
    b       .Lsmp8_ret
.Lsmp8_do_cpu:
    cmp     x20, #1
    b.le    .Lsmp8_single

    ldr     x21, [x28, #MD_JOB_SEQ]
    add     x21, x21, #1
    str     x21, [x28, #MD_JOB_SEQ]
    add     x12, x19, #MBOX_SEQ
    stlr    x21, [x12]

    bl      matmul_q8t4_batch8_smmla_worker

    mov     x9, #1
    add     x10, x19, #MBOX_DONE_BASE
    add     x10, x10, #64
.Lsmp8_join:
    ldar    x11, [x10]
    cmp     x11, x21
    b.eq    .Lsmp8_next
    yield
    b       .Lsmp8_join
.Lsmp8_next:
    add     x10, x10, #64
    add     x9, x9, #1
    cmp     x9, x20
    b.lt    .Lsmp8_join
    b       .Lsmp8_ret

.Lsmp8_single:
    bl      matmul_q8t4_batch8_smmla_worker
.Lsmp8_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// matvec_q8t4_sdot_worker — 100% Cache-Aligned Single-Stream Q8T4 SDOT Kernel
//   Reads ONE sequential 128B-aligned int8 stream (x8) + ONE 8B scale stream (x9)!
// ----------------------------------------------------------------------------
matvec_q8t4_sdot_worker:
    ldr     x1,  [x28, #MD_SMP_MBOX]
    ldr     x2,  [x1, #MBOX_D]
    lsr     x15, x2, #2                 // total 4-row groups = d / 4
    add     x16, x1, #MBOX_NEXT_GRP

    ldr     x3,  [x1, #MBOX_XD]
    ldr     x4,  [x1, #MBOX_XQS]
    ldr     x13, [x1, #MBOX_N]
    lsr     x13, x13, #5                // n_blocks = n / 32 (always even!)

    lsl     x14, x13, #7                // group_qs_bytes = n_blocks * 128
    lsl     x17, x13, #3                // group_sc_bytes = n_blocks * 8

.Lq8t4_steal:
    mov     x0, #4                      // steal 4 groups (16 rows) per atomic op
    ldadd   x0, x6, [x16]
    cmp     x6, x15
    b.ge    .Lq8t4_ret

    add     x7, x6, #4
    cmp     x7, x15
    csel    x7, x7, x15, lt
    sub     x0, x7, x6                  // num_groups in tile

    ldr     x2, [x1, #MBOX_OUT]
    add     x2, x2, x6, lsl #4          // &out[g_start * 4]
    ldr     x8, [x1, #MBOX_W_QS]
    mul     x10, x6, x14
    add     x8, x8, x10                 // &w_qs[g_start] (128B aligned!)
    ldr     x9, [x1, #MBOX_W_SC]
    mul     x10, x6, x17
    add     x9, x9, x10                 // &w_sc[g_start] (8B aligned!)

.Lq8t4_grp_loop:
    mov     x6, x4                      // x_qs_ptr
    mov     x7, x3                      // x_d_ptr
    movi    v28.4s, #0
    movi    v29.4s, #0
    lsr     x12, x13, #1                // n_blocks / 2

.Lq8t4_blk64:
    // ---- Block A (128B aligned!) ----
    ldr     s2, [x7], #4
    ldp     q0, q1, [x6], #32
    ldr     d4, [x9], #8
    prfm    pldl1strm, [x8, #512]

    ldp     q16, q17, [x8, #0]
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v0.16b
    sdot    v24.4s, v17.16b, v1.16b

    ldp     q18, q19, [x8, #32]
    movi    v25.4s, #0
    sdot    v25.4s, v18.16b, v0.16b
    sdot    v25.4s, v19.16b, v1.16b

    ldp     q20, q21, [x8, #64]
    movi    v26.4s, #0
    sdot    v26.4s, v20.16b, v0.16b
    sdot    v26.4s, v21.16b, v1.16b

    ldp     q22, q23, [x8, #96]
    add     x8, x8, #128
    movi    v27.4s, #0
    sdot    v27.4s, v22.16b, v0.16b
    sdot    v27.4s, v23.16b, v1.16b

    fcvtl   v4.4s, v4.4h
    fmul    v4.4s, v4.4s, v2.s[0]
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v28.4s, v24.4s, v4.4s

    // ---- Block B (128B aligned!) ----
    ldr     s3, [x7], #4
    ldp     q0, q1, [x6], #32
    ldr     d5, [x9], #8
    prfm    pldl1strm, [x8, #512]

    ldp     q16, q17, [x8, #0]
    movi    v30.4s, #0
    sdot    v30.4s, v16.16b, v0.16b
    sdot    v30.4s, v17.16b, v1.16b

    ldp     q18, q19, [x8, #32]
    movi    v31.4s, #0
    sdot    v31.4s, v18.16b, v0.16b
    sdot    v31.4s, v19.16b, v1.16b

    ldp     q20, q21, [x8, #64]
    movi    v26.4s, #0
    sdot    v26.4s, v20.16b, v0.16b
    sdot    v26.4s, v21.16b, v1.16b

    ldp     q22, q23, [x8, #96]
    add     x8, x8, #128
    movi    v27.4s, #0
    sdot    v27.4s, v22.16b, v0.16b
    sdot    v27.4s, v23.16b, v1.16b

    fcvtl   v5.4s, v5.4h
    fmul    v5.4s, v5.4s, v3.s[0]
    addp    v30.4s, v30.4s, v31.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v30.4s, v30.4s, v26.4s
    scvtf   v30.4s, v30.4s
    fmla    v29.4s, v30.4s, v5.4s

    subs    x12, x12, #1
    b.ne    .Lq8t4_blk64

    fadd    v28.4s, v28.4s, v29.4s
    str     q28, [x2], #16
    subs    x0, x0, #1
    b.ne    .Lq8t4_grp_loop

    b       .Lq8t4_steal

.Lq8t4_ret:
    ret

// ----------------------------------------------------------------------------
// matmul_q8t4_batch8_smmla_worker — 4-Row x 8-Token Hardware SMMLA GEMM!
//   Loads each 128B Q8T4 weight block ONCE and multiplies against 8 tokens
//   using ARMv8.6 `smmla vD.4s, vA.16b, vB.16b` (64 int8 MACs/instruction)!
// ----------------------------------------------------------------------------
matmul_q8t4_batch8_smmla_worker:
    // Save d8..d15 since we use v8..v15 as scratch registers!
    sub     sp, sp, #64
    stp     d8,  d9,  [sp, #0]
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     x1,  [x28, #MD_SMP_MBOX]
    ldr     x2,  [x1, #MBOX_D]
    lsr     x15, x2, #2                 // total 4-row groups
    add     x16, x1, #MBOX_NEXT_GRP

    ldr     x3,  [x1, #MBOX_XD]         // float32[n_blocks, 8]
    ldr     x4,  [x1, #MBOX_XQS]        // XQ8_PACK[n_blocks, 4, 64B]
    ldr     x13, [x1, #MBOX_N]
    lsr     x13, x13, #5                // n_blocks = n / 32

    lsl     x14, x13, #7                // group_qs_bytes = n_blocks * 128
    lsl     x17, x13, #3                // group_sc_bytes = n_blocks * 8

.Lsmmla_steal:
    mov     x0, #2                      // steal 2 groups (8 rows x 8 tokens)
    ldadd   x0, x6, [x16]
    cmp     x6, x15
    b.ge    .Lsmmla_ret

    add     x7, x6, #2
    cmp     x7, x15
    csel    x7, x7, x15, lt
    sub     x0, x7, x6                  // num_groups in tile

    ldr     x2, [x1, #MBOX_OUT]
    add     x2, x2, x6, lsl #4          // &out_tok0[g_start * 4]
    ldr     x8, [x1, #MBOX_W_QS]
    mul     x10, x6, x14
    add     x8, x8, x10
    ldr     x9, [x1, #MBOX_W_SC]
    mul     x10, x6, x17
    add     x9, x9, x10
    ldr     x11, [x1, #MBOX_OUT_STRIDE] // byte stride between token outputs

.Lsmmla_grp_loop:
    mov     x6, x4                      // x_pack_ptr
    mov     x7, x3                      // x_d_ptr

    // 8 accumulators for 4 rows x 8 tokens:
    //   v24..v27: rows(0,1) x pairs(0..3)
    //   v28..v31: rows(2,3) x pairs(0..3)
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

    mov     x12, x13                    // b = n_blocks
.Lsmmla_blk_loop:
    prfm    pldl1strm, [x8, #512]

    // Load 4 rows x 32 int8 weights ONCE and transpose 8B chunks into 2x8 SMMLA tiles!
    ldp     q0, q1, [x8, #0]            // r0[0..31]
    ldp     q2, q3, [x8, #32]           // r1[0..31]
    trn1    v16.2d, v0.2d, v2.2d
    trn2    v17.2d, v0.2d, v2.2d
    trn1    v18.2d, v1.2d, v3.2d
    trn2    v19.2d, v1.2d, v3.2d

    ldp     q0, q1, [x8, #64]           // r2[0..31]
    ldp     q2, q3, [x8, #96]           // r3[0..31]
    add     x8, x8, #128
    trn1    v20.2d, v0.2d, v2.2d
    trn2    v21.2d, v0.2d, v2.2d
    trn1    v22.2d, v1.2d, v3.2d
    trn2    v23.2d, v1.2d, v3.2d

    // Load 4 weight scales -> v4.4s = [dw0, dw1, dw2, dw3]
    ldr     d4, [x9], #8
    fcvtl   v4.4s, v4.4h
    zip1    v8.4s, v4.4s, v4.4s         // [dw0, dw0, dw1, dw1]
    zip2    v9.4s, v4.4s, v4.4s         // [dw2, dw2, dw3, dw3]

    // ---- Token Pair 0 (tok 0, 1) ----
    ldp     q0, q1, [x6, #0]
    ldp     q2, q3, [x6, #32]
    ldr     d10, [x7], #8
    ins     v10.d[1], v10.d[0]          // [dx0, dx1, dx0, dx1]
    movi    v11.4s, #0
    smmla   v11.4s, v16.16b, v0.16b
    smmla   v11.4s, v17.16b, v1.16b
    smmla   v11.4s, v18.16b, v2.16b
    smmla   v11.4s, v19.16b, v3.16b
    movi    v12.4s, #0
    smmla   v12.4s, v20.16b, v0.16b
    smmla   v12.4s, v21.16b, v1.16b
    smmla   v12.4s, v22.16b, v2.16b
    smmla   v12.4s, v23.16b, v3.16b
    fmul    v13.4s, v8.4s, v10.4s
    fmul    v14.4s, v9.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    fmla    v24.4s, v11.4s, v13.4s
    fmla    v28.4s, v12.4s, v14.4s

    // ---- Token Pair 1 (tok 2, 3) ----
    ldp     q0, q1, [x6, #64]
    ldp     q2, q3, [x6, #96]
    ldr     d10, [x7], #8
    ins     v10.d[1], v10.d[0]
    movi    v11.4s, #0
    smmla   v11.4s, v16.16b, v0.16b
    smmla   v11.4s, v17.16b, v1.16b
    smmla   v11.4s, v18.16b, v2.16b
    smmla   v11.4s, v19.16b, v3.16b
    movi    v12.4s, #0
    smmla   v12.4s, v20.16b, v0.16b
    smmla   v12.4s, v21.16b, v1.16b
    smmla   v12.4s, v22.16b, v2.16b
    smmla   v12.4s, v23.16b, v3.16b
    fmul    v13.4s, v8.4s, v10.4s
    fmul    v14.4s, v9.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    fmla    v25.4s, v11.4s, v13.4s
    fmla    v29.4s, v12.4s, v14.4s

    // ---- Token Pair 2 (tok 4, 5) ----
    ldp     q0, q1, [x6, #128]
    ldp     q2, q3, [x6, #160]
    ldr     d10, [x7], #8
    ins     v10.d[1], v10.d[0]
    movi    v11.4s, #0
    smmla   v11.4s, v16.16b, v0.16b
    smmla   v11.4s, v17.16b, v1.16b
    smmla   v11.4s, v18.16b, v2.16b
    smmla   v11.4s, v19.16b, v3.16b
    movi    v12.4s, #0
    smmla   v12.4s, v20.16b, v0.16b
    smmla   v12.4s, v21.16b, v1.16b
    smmla   v12.4s, v22.16b, v2.16b
    smmla   v12.4s, v23.16b, v3.16b
    fmul    v13.4s, v8.4s, v10.4s
    fmul    v14.4s, v9.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    fmla    v26.4s, v11.4s, v13.4s
    fmla    v30.4s, v12.4s, v14.4s

    // ---- Token Pair 3 (tok 6, 7) ----
    ldp     q0, q1, [x6, #192]
    ldp     q2, q3, [x6, #224]
    add     x6, x6, #256
    ldr     d10, [x7], #8
    ins     v10.d[1], v10.d[0]
    movi    v11.4s, #0
    smmla   v11.4s, v16.16b, v0.16b
    smmla   v11.4s, v17.16b, v1.16b
    smmla   v11.4s, v18.16b, v2.16b
    smmla   v11.4s, v19.16b, v3.16b
    movi    v12.4s, #0
    smmla   v12.4s, v20.16b, v0.16b
    smmla   v12.4s, v21.16b, v1.16b
    smmla   v12.4s, v22.16b, v2.16b
    smmla   v12.4s, v23.16b, v3.16b
    fmul    v13.4s, v8.4s, v10.4s
    fmul    v14.4s, v9.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    fmla    v27.4s, v11.4s, v13.4s
    fmla    v31.4s, v12.4s, v14.4s

    subs    x12, x12, #1
    b.ne    .Lsmmla_blk_loop

    // Scatter [r0, r1, r2, r3] to each of the 8 token outputs separated by `x11` bytes!
    mov     x10, x2
    uzp1    v0.4s, v24.4s, v28.4s       // tok 0: [r0, r1, r2, r3]
    uzp2    v1.4s, v24.4s, v28.4s       // tok 1
    str     q0, [x10]
    add     x10, x10, x11
    str     q1, [x10]
    add     x10, x10, x11

    uzp1    v0.4s, v25.4s, v29.4s       // tok 2
    uzp2    v1.4s, v25.4s, v29.4s       // tok 3
    str     q0, [x10]
    add     x10, x10, x11
    str     q1, [x10]
    add     x10, x10, x11

    uzp1    v0.4s, v26.4s, v30.4s       // tok 4
    uzp2    v1.4s, v26.4s, v30.4s       // tok 5
    str     q0, [x10]
    add     x10, x10, x11
    str     q1, [x10]
    add     x10, x10, x11

    uzp1    v0.4s, v27.4s, v31.4s       // tok 6
    uzp2    v1.4s, v27.4s, v31.4s       // tok 7
    str     q0, [x10]
    add     x10, x10, x11
    str     q1, [x10]

    add     x2, x2, #16                 // advance out_tok0 by 4 floats
    subs    x0, x0, #1
    b.ne    .Lsmmla_grp_loop

    b       .Lsmmla_steal

.Lsmmla_ret:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret

// Dequantize one row from Q8T4:
//   dequant_q8t4_row(out_f32: x0, w_qs: x1, w_sc: x2, row_idx: x3, dim: x4)
dequant_q8t4_row:
    lsr     x5, x4, #5                  // n_blocks = dim / 32
    lsr     x6, x3, #2                  // g = row_idx / 4
    and     x7, x3, #3                  // lane = row_idx & 3

    lsl     x8, x5, #7                  // n_blocks * 128
    mul     x8, x6, x8
    add     x1, x1, x8
    add     x1, x1, x7, lsl #5          // + lane * 32

    lsl     x9, x5, #3                  // n_blocks * 8
    mul     x9, x6, x9
    add     x2, x2, x9
    add     x2, x2, x7, lsl #1          // + lane * 2

.Ldeqt4_blk:
    ldr     h0, [x2]
    fcvt    s0, h0
    mov     x10, x1
    mov     x11, #32
.Ldeqt4_el:
    ldrsb   w12, [x10], #1
    scvtf   s1, w12
    fmul    s1, s1, s0
    str     s1, [x0], #4
    subs    x11, x11, #1
    b.ne    .Ldeqt4_el
    add     x1, x1, #128
    add     x2, x2, #8
    subs    x5, x5, #1
    b.ne    .Ldeqt4_blk
    ret

// ============================================================================
// 4. Shared Math Kernels (RMSNorm, fast_expf, Softmax, RoPE+GQA single-pos)
// ============================================================================
rmsnorm_neon:
    movi    v0.4s, #0
    mov     x4, x1
    lsr     x5, x3, #2
.Lrms_sq:
    ldr     q1, [x4], #16
    fmla    v0.4s, v1.4s, v1.4s
    subs    x5, x5, #1
    b.ne    .Lrms_sq
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    ucvtf   s1, x3
    fdiv    s0, s0, s1
    ldr     s2, [x28, #MD_RMS_EPS]
    fadd    s0, s0, s2
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    dup     v2.4s, v0.s[0]
    lsr     x5, x3, #2
.Lrms_mul:
    ldr     q1, [x1], #16
    ldr     q3, [x2], #16
    fmul    v1.4s, v1.4s, v2.4s
    fmul    v1.4s, v1.4s, v3.4s
    str     q1, [x0], #16
    subs    x5, x5, #1
    b.ne    .Lrms_mul
    ret

fast_expf:
    adr     x9, .Lconsts
    ldr     s1, [x9, #0x04]
    fcmp    s0, s1
    b.lt    .Lexp_zero
    ldr     s1, [x9, #0x08]
    fminnm  s0, s0, s1
    ldr     s1, [x9, #0x0C]
    fmul    s1, s0, s1
    frintn  s1, s1
    fcvtzs  w10, s1
    ldr     s2, [x9, #0x10]
    fmsub   s0, s1, s2, s0
    ldr     s2, [x9, #0x14]
    fmsub   s0, s1, s2, s0
    ldr     s1, [x9, #0x18]
    ldr     s2, [x9, #0x1C]
    fmadd   s1, s1, s0, s2
    ldr     s2, [x9, #0x20]
    fmadd   s1, s1, s0, s2
    fmov    s2, #0.5
    fmadd   s1, s1, s0, s2
    fmov    s2, #1.0
    fmadd   s1, s1, s0, s2
    fmadd   s0, s1, s0, s2
    add     w10, w10, #127
    lsl     w10, w10, #23
    fmov    s2, w10
    fmul    s0, s0, s2
    ret
.Lexp_zero:
    movi    d0, #0
    ret

softmax_inplace:
    sub     sp, sp, #48
    stp     x19, x20, [sp, #0]
    stp     x21, x30, [sp, #16]
    stp     d8,  d9,  [sp, #32]
    mov     x19, x0
    mov     x20, x1
    ldr     s8, [x19]
    mov     x21, #1
.Lsm_max:
    cmp     x21, x20
    b.ge    .Lsm_exp_s
    ldr     s0, [x19, x21, lsl #2]
    fmaxnm  s8, s8, s0
    add     x21, x21, #1
    b       .Lsm_max
.Lsm_exp_s:
    movi    d9, #0
    mov     x21, #0
.Lsm_exp:
    cmp     x21, x20
    b.ge    .Lsm_nrm_s
    ldr     s0, [x19, x21, lsl #2]
    fsub    s0, s0, s8
    bl      fast_expf
    str     s0, [x19, x21, lsl #2]
    fadd    s9, s9, s0
    add     x21, x21, #1
    b       .Lsm_exp
.Lsm_nrm_s:
    fmov    s0, #1.0
    fdiv    s9, s0, s9
    mov     x21, #0
.Lsm_nrm:
    cmp     x21, x20
    b.ge    .Lsm_ret
    ldr     s0, [x19, x21, lsl #2]
    fmul    s0, s0, s9
    str     s0, [x19, x21, lsl #2]
    add     x21, x21, #1
    b       .Lsm_nrm
.Lsm_ret:
    ldp     d8,  d9,  [sp, #32]
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// Helper: Run QK-Norm + NeoX RoPE + GQA Attention for one token at `pos`:
//   attn_qk_rope_gqa_one(q_ptr: x0, k_slot: x1, xb_out: x2, layer_idx: x3, pos: x4, lw_ptr: x5)
attn_qk_rope_gqa_one:
    sub     sp, sp, #112
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    str     d8,       [sp, #80]
    str     x2,       [sp, #88]         // xb_out

    mov     x19, x0                     // q_ptr
    mov     x24, x1                     // k_slot
    mov     x21, x3                     // layer_idx
    mov     x20, x4                     // pos
    mov     x22, x5                     // lw_ptr

    // 1. Per-head Q-Norm & K-Norm
    mov     x23, #0
.La1_qn:
    ldr     x9, [x28, #MD_N_HEADS]
    cmp     x23, x9
    b.ge    .La1_qn_done
    ldr     x3, [x28, #MD_HEAD_DIM]
    mul     x10, x23, x3
    add     x0, x19, x10, lsl #2
    mov     x1, x0
    ldr     x2, [x22, #LW_Q_NORM]
    bl      rmsnorm_neon
    add     x23, x23, #1
    b       .La1_qn
.La1_qn_done:

    mov     x23, #0
.La1_kn:
    ldr     x9, [x28, #MD_N_KV_HEADS]
    cmp     x23, x9
    b.ge    .La1_kn_done
    ldr     x3, [x28, #MD_HEAD_DIM]
    mul     x10, x23, x3
    add     x0, x24, x10, lsl #2
    mov     x1, x0
    ldr     x2, [x22, #LW_K_NORM]
    bl      rmsnorm_neon
    add     x23, x23, #1
    b       .La1_kn
.La1_kn_done:

    // 2. NeoX Split-Half RoPE for `pos`
    ldr     x11, [x28, #MD_HEAD_DIM]
    lsr     x12, x11, #1                // 64
    mul     x3,  x20, x12
    lsl     x3,  x3, #2
    ldr     x26, [x28, #MD_ROPE_COS]
    add     x26, x26, x3
    ldr     x27, [x28, #MD_ROPE_SIN]
    add     x27, x27, x3
    lsl     x13, x12, #2                // 256B

    mov     x9, x19
    ldr     x10, [x28, #MD_N_HEADS]
    mov     x14, #0
.La1_rq_h:
    mov     x15, x9
    add     x16, x9, x13
    mov     x17, x26
    mov     x0,  x27
    lsr     x1,  x12, #2
.La1_rq_v:
    ldr     q0, [x15]
    ldr     q1, [x16]
    ldr     q2, [x17], #16
    ldr     q3, [x0],  #16
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x15], #16
    str     q5, [x16], #16
    subs    x1, x1, #1
    b.ne    .La1_rq_v
    add     x9, x9, x11, lsl #2
    add     x14, x14, #1
    cmp     x14, x10
    b.lt    .La1_rq_h

    mov     x9, x24
    ldr     x10, [x28, #MD_N_KV_HEADS]
    mov     x14, #0
.La1_rk_h:
    mov     x15, x9
    add     x16, x9, x13
    mov     x17, x26
    mov     x0,  x27
    lsr     x1,  x12, #2
.La1_rk_v:
    ldr     q0, [x15]
    ldr     q1, [x16]
    ldr     q2, [x17], #16
    ldr     q3, [x0],  #16
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x15], #16
    str     q5, [x16], #16
    subs    x1, x1, #1
    b.ne    .La1_rk_v
    add     x9, x9, x11, lsl #2
    add     x14, x14, #1
    cmp     x14, x10
    b.lt    .La1_rk_h

    // 3. GQA Attention over 0..pos -> xb_out
    ldr     x3, [x28, #MD_HEAD_DIM]
    ucvtf   s8, x3
    fsqrt   s8, s8
    fmov    s0, #1.0
    fdiv    s8, s0, s8

    mov     x23, #0                     // h = 0..31
.La1_gqa_h:
    ldr     x9, [x28, #MD_N_HEADS]
    cmp     x23, x9
    b.ge    .La1_done

    ldr     x10, [x28, #MD_HEAD_DIM]
    mul     x12, x23, x10
    add     x24, x19, x12, lsl #2       // q_h

    ldr     x11, [x28, #MD_MAX_SEQ_LEN]
    ldr     x12, [x28, #MD_BUF_ATT]
    mul     x13, x23, x11
    add     x25, x12, x13, lsl #2       // att_h

    ldr     x13, [x28, #MD_KV_MUL]
    udiv    x13, x23, x13
    mul     x13, x13, x10
    lsl     x13, x13, #2

    ldr     x14, [x28, #MD_KV_DIM]
    mul     x15, x21, x11
    mul     x15, x15, x14
    lsl     x15, x15, #2
    ldr     x16, [x28, #MD_BUF_KCACHE]
    add     x16, x16, x15
    add     x16, x16, x13
    lsl     x14, x14, #2

    mov     x17, #0
.La1_sc_t:
    mov     x0, x24
    mov     x1, x16
    movi    v0.4s, #0
    movi    v1.4s, #0
    lsr     x2, x10, #3
.La1_dot8:
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x1], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    subs    x2, x2, #1
    b.ne    .La1_dot8
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    fmul    s0, s0, s8
    str     s0, [x25, x17, lsl #2]
    add     x16, x16, x14
    add     x17, x17, #1
    cmp     x17, x20
    b.le    .La1_sc_t

    mov     x0, x25
    add     x1, x20, #1
    bl      softmax_inplace

    ldr     x10, [x28, #MD_HEAD_DIM]
    ldr     x11, [sp, #88]              // xb_out
    mul     x12, x23, x10
    add     x0,  x11, x12, lsl #2       // xb_h
    movi    v0.4s, #0
    mov     x1, x0
    lsr     x2, x10, #3
.La1_z:
    stp     q0, q0, [x1], #32
    subs    x2, x2, #1
    b.ne    .La1_z

    ldr     x11, [x28, #MD_MAX_SEQ_LEN]
    ldr     x13, [x28, #MD_KV_MUL]
    udiv    x13, x23, x13
    mul     x13, x13, x10
    lsl     x13, x13, #2
    ldr     x14, [x28, #MD_KV_DIM]
    mul     x15, x21, x11
    mul     x15, x15, x14
    lsl     x15, x15, #2
    ldr     x16, [x28, #MD_BUF_VCACHE]
    add     x16, x16, x15
    add     x16, x16, x13
    lsl     x14, x14, #2

    mov     x17, #0
.La1_vt:
    ldr     s0, [x25, x17, lsl #2]
    dup     v0.4s, v0.s[0]
    mov     x1, x0
    mov     x2, x16
    lsr     x3, x10, #3
.La1_axpy:
    ldp     q1, q2, [x1]
    ldp     q3, q4, [x2], #32
    fmla    v1.4s, v3.4s, v0.4s
    fmla    v2.4s, v4.4s, v0.4s
    stp     q1, q2, [x1], #32
    subs    x3, x3, #1
    b.ne    .La1_axpy
    add     x16, x16, x14
    add     x17, x17, #1
    cmp     x17, x20
    b.le    .La1_vt

    add     x23, x23, #1
    b       .La1_gqa_h

.La1_done:
    ldr     d8,       [sp, #80]
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// 5A. Single-Token Forward Pass (Decode & Prefill Remainder)
//     qwen3_forward_single(token: x0, pos: x1, compute_logits: x2)
// ============================================================================
qwen3_forward_single:
    sub     sp, sp, #96
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    str     d9,       [sp, #64]
    str     x2,       [sp, #72]

    mov     x19, x0                     // token
    mov     x20, x1                     // pos

    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_W_TOK_EMB_QS]
    ldr     x2, [x28, #MD_W_TOK_EMB_SC]
    mov     x3, x19
    ldr     x4, [x28, #MD_DIM]
    bl      dequant_q8t4_row

    mov     x21, #0
.Lfw1_layer:
    ldr     x9, [x28, #MD_N_LAYERS]
    cmp     x21, x9
    b.ge    .Lfw1_layers_done

    ldr     x22, [x28, #MD_LAYER_TBL]
    mov     x9, #LW_STRIDE
    mul     x9, x21, x9
    add     x22, x22, x9

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_BUF_X]
    ldr     x2, [x22, #LW_ATTN_NORM]
    ldr     x3, [x28, #MD_DIM]
    bl      rmsnorm_neon

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_BUF_XQ8_D]
    ldr     x2, [x28, #MD_BUF_XQ8_QS]
    ldr     x3, [x28, #MD_DIM]
    bl      quantize_f32_to_q8

    ldr     x9,  [x28, #MD_MAX_SEQ_LEN]
    ldr     x10, [x28, #MD_KV_DIM]
    mul     x9, x21, x9
    add     x9, x9, x20
    mul     x9, x9, x10
    lsl     x9, x9, #2
    ldr     x24, [x28, #MD_BUF_KCACHE]
    add     x24, x24, x9
    ldr     x25, [x28, #MD_BUF_VCACHE]
    add     x25, x25, x9

    ldr     x0, [x28, #MD_BUF_Q]
    ldr     x1, [x22, #LW_WQ_QS]
    ldr     x2, [x22, #LW_WQ_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_Q_DIM]
    bl      smp_matvec_q8t4

    mov     x0, x24
    ldr     x1, [x22, #LW_WK_QS]
    ldr     x2, [x22, #LW_WK_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_KV_DIM]
    bl      smp_matvec_q8t4

    mov     x0, x25
    ldr     x1, [x22, #LW_WV_QS]
    ldr     x2, [x22, #LW_WV_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_KV_DIM]
    bl      smp_matvec_q8t4

    ldr     x0, [x28, #MD_BUF_Q]
    mov     x1, x24
    ldr     x2, [x28, #MD_BUF_XB]
    mov     x3, x21
    mov     x4, x20
    mov     x5, x22
    bl      attn_qk_rope_gqa_one

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_BUF_XQ8_D]
    ldr     x2, [x28, #MD_BUF_XQ8_QS]
    ldr     x3, [x28, #MD_Q_DIM]
    bl      quantize_f32_to_q8

    ldr     x0, [x28, #MD_BUF_XB2]
    ldr     x1, [x22, #LW_WO_QS]
    ldr     x2, [x22, #LW_WO_SC]
    ldr     x3, [x28, #MD_Q_DIM]
    ldr     x4, [x28, #MD_DIM]
    bl      smp_matvec_q8t4

    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_BUF_XB2]
    ldr     x2, [x28, #MD_DIM]
    lsr     x2, x2, #2
.Lfw1_ra:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #1
    b.ne    .Lfw1_ra

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_BUF_X]
    ldr     x2, [x22, #LW_FFN_NORM]
    ldr     x3, [x28, #MD_DIM]
    bl      rmsnorm_neon

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_BUF_XQ8_D]
    ldr     x2, [x28, #MD_BUF_XQ8_QS]
    ldr     x3, [x28, #MD_DIM]
    bl      quantize_f32_to_q8

    ldr     x0, [x28, #MD_BUF_HB]
    ldr     x1, [x22, #LW_WGATE_QS]
    ldr     x2, [x22, #LW_WGATE_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_HIDDEN_DIM]
    bl      smp_matvec_q8t4

    ldr     x0, [x28, #MD_BUF_HB2]
    ldr     x1, [x22, #LW_WUP_QS]
    ldr     x2, [x22, #LW_WUP_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_HIDDEN_DIM]
    bl      smp_matvec_q8t4

    ldr     x24, [x28, #MD_BUF_HB]
    ldr     x25, [x28, #MD_BUF_HB2]
    ldr     x23, [x28, #MD_HIDDEN_DIM]
    mov     x17, #0
.Lfw1_sw:
    ldr     s9, [x24, x17, lsl #2]
    fneg    s0, s9
    bl      fast_expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s9, s9, s0
    ldr     s1, [x25, x17, lsl #2]
    fmul    s9, s9, s1
    str     s9, [x24, x17, lsl #2]
    add     x17, x17, #1
    cmp     x17, x23
    b.lt    .Lfw1_sw

    ldr     x0, [x28, #MD_BUF_HB]
    ldr     x1, [x28, #MD_BUF_XQ8_D]
    ldr     x2, [x28, #MD_BUF_XQ8_QS]
    ldr     x3, [x28, #MD_HIDDEN_DIM]
    bl      quantize_f32_to_q8

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x22, #LW_WDOWN_QS]
    ldr     x2, [x22, #LW_WDOWN_SC]
    ldr     x3, [x28, #MD_HIDDEN_DIM]
    ldr     x4, [x28, #MD_DIM]
    bl      smp_matvec_q8t4

    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_BUF_XB]
    ldr     x2, [x28, #MD_DIM]
    lsr     x2, x2, #2
.Lfw1_rf:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #1
    b.ne    .Lfw1_rf

    add     x21, x21, #1
    b       .Lfw1_layer

.Lfw1_layers_done:
    ldr     x9, [sp, #72]
    cbz     x9, .Lfw1_done

    ldr     x0, [x28, #MD_BUF_X]
    mov     x1, x0
    ldr     x2, [x28, #MD_W_OUT_NORM]
    ldr     x3, [x28, #MD_DIM]
    bl      rmsnorm_neon

    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_BUF_XQ8_D]
    ldr     x2, [x28, #MD_BUF_XQ8_QS]
    ldr     x3, [x28, #MD_DIM]
    bl      quantize_f32_to_q8

    ldr     x0, [x28, #MD_BUF_LOGITS]
    ldr     x1, [x28, #MD_W_CLS_QS]
    ldr     x2, [x28, #MD_W_CLS_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_VOCAB_SIZE]
    bl      smp_matvec_q8t4

.Lfw1_done:
    ldr     x0, [x28, #MD_BUF_LOGITS]
    ldr     d9,       [sp, #64]
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ============================================================================
// 5B. 8-Token Batched SMMLA Forward Pass (High-Speed Prompt Prefill!)
//     qwen3_forward_batch8(tok_ptr: x0, start_pos: x1, compute_last_logits: x2)
// ============================================================================
qwen3_forward_batch8:
    sub     sp, sp, #112
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    str     d9,       [sp, #80]
    str     x2,       [sp, #88]         // compute_last_logits

    mov     x19, x0                     // &tokens[0..7]
    mov     x20, x1                     // start_pos

    // 1. Dequantize 8 token embeddings into X[0..7, dim]
    mov     x23, #0
.Lfw8_emb:
    ldr     x4, [x28, #MD_DIM]
    ldr     x0, [x28, #MD_BUF_X]
    mul     x9, x23, x4
    add     x0, x0, x9, lsl #2
    ldr     x1, [x28, #MD_W_TOK_EMB_QS]
    ldr     x2, [x28, #MD_W_TOK_EMB_SC]
    ldr     w3, [x19, x23, lsl #2]
    bl      dequant_q8t4_row
    add     x23, x23, #1
    cmp     x23, #8
    b.lt    .Lfw8_emb

    // 2. Loop over 36 layers using 8-token SMMLA GEMMs!
    mov     x21, #0
.Lfw8_layer:
    ldr     x9, [x28, #MD_N_LAYERS]
    cmp     x21, x9
    b.ge    .Lfw8_layers_done

    ldr     x22, [x28, #MD_LAYER_TBL]
    mov     x9, #LW_STRIDE
    mul     x9, x21, x9
    add     x22, x22, x9

    // 2a. RMSNorm on all 8 tokens: XB[b, 0..dim-1] = rmsnorm(X[b], attn_norm)
    mov     x23, #0
.Lfw8_anorm:
    ldr     x3, [x28, #MD_DIM]
    mul     x9, x23, x3
    ldr     x0, [x28, #MD_BUF_XB]
    add     x0, x0, x9, lsl #2
    ldr     x1, [x28, #MD_BUF_X]
    add     x1, x1, x9, lsl #2
    ldr     x2, [x22, #LW_ATTN_NORM]
    bl      rmsnorm_neon
    add     x23, x23, #1
    cmp     x23, #8
    b.lt    .Lfw8_anorm

    // Pack all 8 normalized vectors into SMMLA 2x8 tiles ONCE for Q, K, V!
    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_DIM]
    bl      quantize_pack_batch8_smmla

    // KV cache start slots for (l, start_pos): stride between pos+b and pos+b+1 is kv_dim*4!
    ldr     x9,  [x28, #MD_MAX_SEQ_LEN]
    ldr     x10, [x28, #MD_KV_DIM]
    mul     x9, x21, x9
    add     x9, x9, x20
    mul     x9, x9, x10
    lsl     x9, x9, #2
    ldr     x24, [x28, #MD_BUF_KCACHE]
    add     x24, x24, x9                // &k_cache[l, start_pos]
    ldr     x25, [x28, #MD_BUF_VCACHE]
    add     x25, x25, x9                // &v_cache[l, start_pos]

    // 2b. Batched 8-token SMMLA GEMMs for Q, K, V!
    ldr     x0, [x28, #MD_BUF_Q]
    ldr     x1, [x22, #LW_WQ_QS]
    ldr     x2, [x22, #LW_WQ_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_Q_DIM]
    lsl     x5, x4, #2                  // q_dim * 4
    bl      smp_matmul_q8t4_batch8

    mov     x0, x24
    ldr     x1, [x22, #LW_WK_QS]
    ldr     x2, [x22, #LW_WK_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_KV_DIM]
    lsl     x5, x4, #2                  // kv_dim * 4 (writes straight into KV cache!)
    bl      smp_matmul_q8t4_batch8

    mov     x0, x25
    ldr     x1, [x22, #LW_WV_QS]
    ldr     x2, [x22, #LW_WV_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_KV_DIM]
    lsl     x5, x4, #2
    bl      smp_matmul_q8t4_batch8

    // 2c. Causal QK-Norm + RoPE + GQA sequentially for b = 0..7 so each sees prior K,V!
    mov     x23, #0
.Lfw8_attn_b:
    ldr     x9,  [x28, #MD_Q_DIM]
    ldr     x10, [x28, #MD_KV_DIM]
    ldr     x0,  [x28, #MD_BUF_Q]
    mul     x11, x23, x9
    add     x0,  x0, x11, lsl #2        // &Q[b]
    mul     x12, x23, x10
    add     x1,  x24, x12, lsl #2       // &k_cache[l, start_pos + b]
    ldr     x2,  [x28, #MD_BUF_XB]
    add     x2,  x2, x11, lsl #2        // &XB[b] (size q_dim = 4096)
    mov     x3,  x21                    // layer l
    add     x4,  x20, x23               // pos = start_pos + b
    mov     x5,  x22                    // lw_ptr
    bl      attn_qk_rope_gqa_one
    add     x23, x23, #1
    cmp     x23, #8
    b.lt    .Lfw8_attn_b

    // 2d. Batched 8-token SMMLA Output Projection: XB2[8, 2560] = Wo @ XB[8, 4096]
    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_Q_DIM]
    bl      quantize_pack_batch8_smmla

    ldr     x0, [x28, #MD_BUF_XB2]
    ldr     x1, [x22, #LW_WO_QS]
    ldr     x2, [x22, #LW_WO_SC]
    ldr     x3, [x28, #MD_Q_DIM]
    ldr     x4, [x28, #MD_DIM]
    lsl     x5, x4, #2
    bl      smp_matmul_q8t4_batch8

    // Residual X[0 .. 8*dim - 1] += XB2[0 .. 8*dim - 1]
    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_BUF_XB2]
    ldr     x2, [x28, #MD_DIM]
    lsl     x2, x2, #1                  // (8 * dim) / 4 = 2 * dim
.Lfw8_ra:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #1
    b.ne    .Lfw8_ra

    // 2e. FFN RMSNorm on all 8 tokens
    mov     x23, #0
.Lfw8_fnorm:
    ldr     x3, [x28, #MD_DIM]
    mul     x9, x23, x3
    ldr     x0, [x28, #MD_BUF_XB]
    add     x0, x0, x9, lsl #2
    ldr     x1, [x28, #MD_BUF_X]
    add     x1, x1, x9, lsl #2
    ldr     x2, [x22, #LW_FFN_NORM]
    bl      rmsnorm_neon
    add     x23, x23, #1
    cmp     x23, #8
    b.lt    .Lfw8_fnorm

    // Pack XB[8, 2560] ONCE for both W_gate and W_up!
    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x28, #MD_DIM]
    bl      quantize_pack_batch8_smmla

    ldr     x0, [x28, #MD_BUF_HB]
    ldr     x1, [x22, #LW_WGATE_QS]
    ldr     x2, [x22, #LW_WGATE_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_HIDDEN_DIM]
    lsl     x5, x4, #2
    bl      smp_matmul_q8t4_batch8

    ldr     x0, [x28, #MD_BUF_HB2]
    ldr     x1, [x22, #LW_WUP_QS]
    ldr     x2, [x22, #LW_WUP_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_HIDDEN_DIM]
    lsl     x5, x4, #2
    bl      smp_matmul_q8t4_batch8

    // SwiGLU across all 8 * hidden_dim elements
    ldr     x24, [x28, #MD_BUF_HB]
    ldr     x25, [x28, #MD_BUF_HB2]
    ldr     x23, [x28, #MD_HIDDEN_DIM]
    lsl     x23, x23, #3                // 8 * hidden_dim
    mov     x17, #0
.Lfw8_sw:
    ldr     s9, [x24, x17, lsl #2]
    fneg    s0, s9
    bl      fast_expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s9, s9, s0
    ldr     s1, [x25, x17, lsl #2]
    fmul    s9, s9, s1
    str     s9, [x24, x17, lsl #2]
    add     x17, x17, #1
    cmp     x17, x23
    b.lt    .Lfw8_sw

    // Batched 8-token SMMLA Down-Projection: XB[8, 2560] = W_down @ HB[8, 9728]
    ldr     x0, [x28, #MD_BUF_HB]
    ldr     x1, [x28, #MD_HIDDEN_DIM]
    bl      quantize_pack_batch8_smmla

    ldr     x0, [x28, #MD_BUF_XB]
    ldr     x1, [x22, #LW_WDOWN_QS]
    ldr     x2, [x22, #LW_WDOWN_SC]
    ldr     x3, [x28, #MD_HIDDEN_DIM]
    ldr     x4, [x28, #MD_DIM]
    lsl     x5, x4, #2
    bl      smp_matmul_q8t4_batch8

    // Residual X[0 .. 8*dim - 1] += XB[0 .. 8*dim - 1]
    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_BUF_XB]
    ldr     x2, [x28, #MD_DIM]
    lsl     x2, x2, #1
.Lfw8_rf:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #1
    b.ne    .Lfw8_rf

    add     x21, x21, #1
    b       .Lfw8_layer

.Lfw8_layers_done:
    ldr     x9, [sp, #88]
    cbz     x9, .Lfw8_done

    // Compute logits ONLY for token #7 (the 8th token at X + 7*dim*4)!
    ldr     x3, [x28, #MD_DIM]
    mov     x9, #7
    mul     x9, x9, x3
    ldr     x0, [x28, #MD_BUF_X]
    add     x1, x0, x9, lsl #2          // &X[7]
    ldr     x2, [x28, #MD_W_OUT_NORM]
    bl      rmsnorm_neon

    ldr     x0, [x28, #MD_BUF_X]
    ldr     x1, [x28, #MD_BUF_XQ8_D]
    ldr     x2, [x28, #MD_BUF_XQ8_QS]
    ldr     x3, [x28, #MD_DIM]
    bl      quantize_f32_to_q8

    ldr     x0, [x28, #MD_BUF_LOGITS]
    ldr     x1, [x28, #MD_W_CLS_QS]
    ldr     x2, [x28, #MD_W_CLS_SC]
    ldr     x3, [x28, #MD_DIM]
    ldr     x4, [x28, #MD_VOCAB_SIZE]
    bl      smp_matvec_q8t4

.Lfw8_done:
    ldr     x0, [x28, #MD_BUF_LOGITS]
    ldr     d9,       [sp, #80]
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// 6. Sampler, UTF-8 Token Emitter & Bare-Metal Telemetry
// ============================================================================
sample_token:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]

    ldr     x19, [x28, #MD_BUF_LOGITS]
    ldr     x20, [x28, #MD_VOCAB_SIZE]

    movz    x9, #0x4002, lsl #16
    ldr     s0, [x9, #CFG_TEMPERATURE]
    fcmp    s0, #0.0
    b.le    .Lqw_argmax

    fmov    s3, s0
    ldr     s2, [x19]
    mov     x21, #1
.Lqw_maxl:
    ldr     s1, [x19, x21, lsl #2]
    fmaxnm  s2, s2, s1
    add     x21, x21, #1
    cmp     x21, x20
    b.lt    .Lqw_maxl

    fmov    s4, #0.5
    fmaxnm  s4, s3, s4
    fmov    s5, #8.0
    fmul    s4, s4, s5
    fsub    s4, s2, s4

    fmov    s5, #1.0
    fdiv    s5, s5, s3

    sub     sp, sp, #32
    stp     s2, s4, [sp, #0]
    str     s5,     [sp, #8]
    movi    d0, #0
    str     s0,     [sp, #12]

    mov     x21, #0
.Lqw_prob_loop:
    ldr     s0, [x19, x21, lsl #2]
    ldr     s4, [sp, #4]
    fcmp    s0, s4
    b.lt    .Lqw_prob_zero

    ldr     s2, [sp, #0]
    ldr     s5, [sp, #8]
    fsub    s0, s0, s2
    fmul    s0, s0, s5
    bl      fast_expf
    str     s0, [x19, x21, lsl #2]
    ldr     s1, [sp, #12]
    fadd    s1, s1, s0
    str     s1, [sp, #12]
    b       .Lqw_prob_next

.Lqw_prob_zero:
    str     wzr, [x19, x21, lsl #2]
.Lqw_prob_next:
    add     x21, x21, #1
    cmp     x21, x20
    b.lt    .Lqw_prob_loop

    ldr     s3, [sp, #12]
    add     sp, sp, #32

    ldr     x9, [x28, #MD_RNG_STATE]
    eor     x9, x9, x9, lsr #12
    eor     x9, x9, x9, lsl #25
    eor     x9, x9, x9, lsr #27
    str     x9, [x28, #MD_RNG_STATE]
    movz    x10, #0xDD1D
    movk    x10, #0x4F6C, lsl #16
    movk    x10, #0xF491, lsl #32
    movk    x10, #0x2545, lsl #48
    mul     x9, x9, x10
    lsr     x9, x9, #40
    ucvtf   s0, x9
    adr     x10, .Lconsts
    ldr     s1, [x10, #0x28]
    fmul    s0, s0, s1
    fmul    s0, s0, s3

    movi    d1, #0
    mov     x21, #0
.Lqw_cdf:
    ldr     s2, [x19, x21, lsl #2]
    fcmp    s2, #0.0
    b.eq    .Lqw_cdf_next
    fadd    s1, s1, s2
    fcmp    s0, s1
    b.lt    .Lqw_picked
.Lqw_cdf_next:
    add     x21, x21, #1
    cmp     x21, x20
    b.lt    .Lqw_cdf
    b       .Lqw_argmax

.Lqw_picked:
    mov     w0, w21
    b       .Lqw_sret

.Lqw_argmax:
    ldr     s0, [x19]
    mov     w0, #0
    mov     x21, #1
.Lqw_amax_loop:
    ldr     s1, [x19, x21, lsl #2]
    fcmp    s1, s0
    b.le    .Lqw_amax_next
    fmov    s0, s1
    mov     w0, w21
.Lqw_amax_next:
    add     x21, x21, #1
    cmp     x21, x20
    b.lt    .Lqw_amax_loop

.Lqw_sret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

emit_token_bytes:
    ldr     x1, [x28, #MD_TOK_OFF]
    ldr     x2, [x28, #MD_TOK_LEN]
    ldr     x3, [x28, #MD_TOK_BLOB]
    ldr     w4, [x1, x0, lsl #2]
    ldrh    w5, [x2, x0, lsl #1]
    cbz     w5, .Lemit_done
    add     x0, x3, x4
    mov     x1, x5
    hvc     #1
.Lemit_done:
    ret

puts_cstr:
    mov     x1, #0
.Lpc_l:
    ldrb    w2, [x0, x1]
    cbz     w2, .Lpc_out
    add     x1, x1, #1
    b       .Lpc_l
.Lpc_out:
    cbz     x1, .Lpc_ret
    hvc     #1
.Lpc_ret:
    ret

print_u64:
    ldr     x1, [x28, #MD_NUM_BUF]
    add     x1, x1, #32
    mov     x2, x1
    mov     x3, #10
    cbnz    x0, .Lpu64_l
    mov     w4, #'0'
    strb    w4, [x1, #-1]!
    b       .Lpu64_o
.Lpu64_l:
    cbz     x0, .Lpu64_o
    udiv    x4, x0, x3
    msub    x5, x4, x3, x0
    add     w5, w5, #'0'
    strb    w5, [x1, #-1]!
    mov     x0, x4
    b       .Lpu64_l
.Lpu64_o:
    mov     x0, x1
    sub     x1, x2, x1
    hvc     #1
    ret

print_boot_banner:
    stp     x29, x30, [sp, #-16]!
    movz    x9, #0x4002, lsl #16
    ldr     w10, [x9, #CFG_USE_METAL]
    cbnz    w10, .Lban_metal

    adr     x0, .Lb1
    bl      puts_cstr
    movz    x9, #0x4002, lsl #16
    ldr     w0, [x9, #CFG_N_CPUS]
    bl      print_u64
    adr     x0, .Lb2
    bl      puts_cstr
    b       .Lban_arch

.Lban_metal:
    adr     x0, .Lb_mtl
    bl      puts_cstr

.Lban_arch:
    ldr     x0, [x28, #MD_N_LAYERS]
    bl      print_u64
    adr     x0, .Lb3
    bl      puts_cstr
    ldr     x0, [x28, #MD_DIM]
    bl      print_u64
    adr     x0, .Lb4
    bl      puts_cstr
    ldr     x0, [x28, #MD_VOCAB_SIZE]
    bl      print_u64
    adr     x0, .Lb5
    bl      puts_cstr
    ldp     x29, x30, [sp], #16
    ret

print_turn_stats:
    sub     sp, sp, #48
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mrs     x23, cntfrq_el0

    adr     x0, .Ls1
    bl      puts_cstr
    mov     x0, x22
    bl      print_u64
    adr     x0, .Ls2
    bl      puts_cstr

    cbnz    x21, .Lpt_nz
    mov     x21, #1
.Lpt_nz:
    mov     x9, #10
    mul     x0, x22, x23
    mul     x0, x0, x9
    udiv    x21, x0, x21
    udiv    x0, x21, x9
    bl      print_u64
    adr     x0, .Ldot
    bl      puts_cstr
    mov     x9, #10
    udiv    x10, x21, x9
    msub    x0, x10, x9, x21
    bl      print_u64

    adr     x0, .Ls3
    bl      puts_cstr
    mov     x0, x20
    bl      print_u64
    adr     x0, .Ls4
    bl      puts_cstr

    cbnz    x19, .Ldt_nz
    mov     x19, #1
.Ldt_nz:
    mov     x9, #10
    mul     x0, x20, x23
    mul     x0, x0, x9
    udiv    x19, x0, x19
    udiv    x0, x19, x9
    bl      print_u64
    adr     x0, .Ldot
    bl      puts_cstr
    mov     x9, #10
    udiv    x10, x19, x9
    msub    x0, x10, x9, x19
    bl      print_u64

    adr     x0, .Ls5
    bl      puts_cstr

    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

.align 3
.Lconsts:
    .long   0x358637bd                  // +0x00: 1e-6f
    .long   0xc2ae999a                  // +0x04: -87.3f
    .long   0x42b00000                  // +0x08: 88.0f
    .long   0x3fb8aa3b                  // +0x0C: 1.44269504f
    .long   0x3f317200                  // +0x10: 0.69314575f
    .long   0x35bfbe8e                  // +0x14: 1.4286068e-6f
    .long   0x3c088889                  // +0x18: 0.0083333338f
    .long   0x3d2aaaab                  // +0x1C: 0.041666668f
    .long   0x3e2aaaab                  // +0x20: 0.16666667f
    .long   0xd01502f9                  // +0x24: -1.0e10f
    .long   0x33800000                  // +0x28: 2^-24
    .long   0x42fe0000                  // +0x2C: 127.0f

.Lb1:
    .asciz  "\n[qwen3-baremetal-os] Booted EL1 SMP ("
.Lb2:
    .asciz  " M4 vCPUs) | Q8T4 Aligned SDOT + SMMLA Batch8 | 0 Linux Kernel\n[qwen3-baremetal-os] Qwen3-4B-Instruct-2507: layers="
.Lb_mtl:
    .asciz  "\n[qwen3-baremetal-os] Booted EL1 + Zero-Copy Metal GPU Doorbell (hvc #4) | 0 Linux Kernel\n[qwen3-baremetal-os] Qwen3-4B-Instruct-2507: layers="
.Lb3:
    .asciz  " dim="
.Lb4:
    .asciz  " vocab="
.Lb5:
    .asciz  " (pure AArch64 guest)\n\n"

.Ls1:
    .asciz  "\n\n[bare-metal stats: prefill "
.Ls2:
    .asciz  " tok @ "
.Ls3:
    .asciz  " tok/s | decode "
.Ls4:
    .asciz  " tok @ "
.Ls5:
    .asciz  " tok/s | 0 OS]\n"
.Ldot:
    .asciz  "."
