/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Internal definitions, decoded FLIX IR, opcode enum, stack transaction buffer,
 * and shared arithmetic helpers for the C11 BBE32EP + BBX emulator.
 */
#ifndef S32R_BBE32_PRIV_H
#define S32R_BBE32_PRIV_H

#include "bbe32.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

#define BBE32_MAX_SLOTS       5u
#define BBE32_MAX_OPS         6u
#define BBE32_BUNDLE_CACHE_SZ 4096u
#define BBE32_BUNDLE_CACHE_MASK (BBE32_BUNDLE_CACHE_SZ - 1u)
#define BBE32_PAGE_SHIFT      12u
#define BBE32_PAGE_SIZE       (1u << BBE32_PAGE_SHIFT)
#define BBE32_PAGE_MASK       (BBE32_PAGE_SIZE - 1u)
#define BBE32_PAGE_BUCKETS    1024u
#define BBE32_MAX_RAM_MAPS    16u
#define BBE32_MAX_HOOKS       128u
#define BBE32_MAX_WATCHES     32u
#define BBE32_MAX_SREGS       96u
#define BBE32_MAX_ISA_OPCODES 2048u
#define BBE32_QUEUE_CAP       64u

/* Compact register-file tag recorded per decoded operand. */
typedef enum bbe32_rf {
    BBE32_RF_IMM    = 0,
    BBE32_RF_AR     = 1,
    BBE32_RF_BR     = 2,
    BBE32_RF_VEC    = 3,
    BBE32_RF_VBOOL  = 4,
    BBE32_RF_VSA    = 5,
    BBE32_RF_VALIGN = 6,
    BBE32_RF_WVEC   = 7,
    BBE32_RF_LVEC   = 8,
    BBE32_RF_WWVEC  = 9,
    BBE32_RF_WALIGN = 10,
} bbe32_rf;

/* Predication mode for vector FP32 `_2xf32t` / `_2xf32f` and stores. */
enum {
    BBE32_PRED_NONE  = 0,
    BBE32_PRED_TRUE  = 1,
    BBE32_PRED_FALSE = 2,
};

/* System register IDs resolved once at decode-table init. */
enum {
    BBE32_SR_SAR = 0,
    BBE32_SR_LBEG,
    BBE32_SR_LEND,
    BBE32_SR_LCOUNT,
    BBE32_SR_CCOUNT,
    BBE32_SR_PS,
    BBE32_SR_BR,
    BBE32_SR_WINDOWBASE,
    BBE32_SR_WINDOWSTART,
    BBE32_SR_CBEGIN,
    BBE32_SR_CEND,
    BBE32_SR_FCR,
    BBE32_SR_FSR,
    BBE32_SR_BBX_FFT_STATES,
    BBE32_SR_BBX_OPREG,
    BBE32_SR_EPC1,
    BBE32_SR_EPC2,
    BBE32_SR_EPC3,
    BBE32_SR_EPC4,
    BBE32_SR_EPC5,
    BBE32_SR_EPS2,
    BBE32_SR_EPS3,
    BBE32_SR_EPS4,
    BBE32_SR_EPS5,
    BBE32_SR_DEPC,
    BBE32_SR_CPENABLE,
    BBE32_SR_VECBASE,
    BBE32_SR_MEMCTL,
    BBE32_SR_PREFCTL,
    BBE32_SR_INTENABLE,
    BBE32_SR_INTERRUPT,
    BBE32_SR_PRID,
    BBE32_SR_GENERIC_BASE, /* remaining ISA sysregs mapped into sregs[] */
};

/* Branch sub-opcodes */
enum {
    BR_EQZ = 0, BR_NEZ, BR_GEZ, BR_LTZ,
    BR_EQ, BR_NE, BR_GE, BR_LT, BR_GEU, BR_LTU,
    BR_EQI, BR_NEI, BR_GEI, BR_LTI, BR_GEUI, BR_LTUI,
    BR_ALL, BR_NALL, BR_ANY, BR_NONE,
    BR_BBC, BR_BBS, BR_BBCI, BR_BBSI,
    BR_BT, BR_BF,
};

/* FP compare sub-opcodes */
enum {
    FPCMP_OEQ = 0, FPCMP_OLE, FPCMP_OLT, FPCMP_UN,
    FPCMP_UEQ, FPCMP_ULE, FPCMP_ULT, FPCMP_UNEQ, FPCMP_ONEQ,
};

/* Vector load/store addressing modes (sub = (mode << 4) | size_code) */
enum {
    VADDR_I  = 0,
    VADDR_IP = 1,
    VADDR_X  = 2,
    VADDR_XP = 3,
};
enum {
    VSZ_32 = 0,
    VSZ_8  = 1,
    VSZ_4  = 2,
};

/* Unified internal opcode enum covering Core Xtensa LX + Scalar VFPU + BBE32EP + BBX. */
typedef enum bbe32_op {
    OP_UNIMPL = 0,
    OP_NOP,

    /* --- Core Xtensa LX (ops_core.c) --- */
    OP_MOV,
    OP_MOVI,
    OP_CONST16,
    OP_MOVEQZ, OP_MOVNEZ, OP_MOVLTZ, OP_MOVGEZ, OP_MOVT, OP_MOVF,
    OP_ADD, OP_ADDI, OP_SUB, OP_ADDX, OP_SUBX,
    OP_NEG, OP_ABS, OP_MIN, OP_MAX, OP_MINU, OP_MAXU,
    OP_CLAMPS, OP_SEXT, OP_SALT, OP_SALTU,
    OP_AND, OP_OR, OP_XOR, OP_EXTUI, OP_NSA, OP_NSAU,
    OP_SLLI, OP_SRLI, OP_SRAI,
    OP_SSL, OP_SSR, OP_SSAI, OP_SSA8L, OP_SSA8B,
    OP_SLL, OP_SRL, OP_SRA, OP_SRC,
    OP_MULL, OP_MULSH, OP_MULUH, OP_MUL16S, OP_MUL16U,
    OP_QUOS, OP_QUOU, OP_REMS, OP_REMU,
    OP_ANDB, OP_ANDBC, OP_ORB, OP_ORBC, OP_XORB, OP_ANY_ALL,
    OP_L8UI, OP_L16UI, OP_L16SI, OP_L32I, OP_L32EX, OP_L32R,
    OP_S8I, OP_S16I, OP_S32I, OP_GETEX,
    OP_J, OP_JX, OP_CALL, OP_CALLX, OP_ENTRY, OP_RET, OP_RETW, OP_ROTW,
    OP_BRANCH,
    OP_LOOP, OP_LOOPNEZ, OP_LOOPGTZ,
    OP_RSIL, OP_TRAP,
    OP_RFE, OP_RFI, OP_RFDO, OP_RFWO, OP_RFWU,
    OP_RSR, OP_WSR, OP_XSR,

    /* --- Scalar VFPU (ops_fp.c) --- */
    OP_FP_FIRST,
    OP_WFR = OP_FP_FIRST, OP_RFR, OP_MOV_S, OP_CONST_S,
    OP_ABS_S, OP_NEG_S, OP_ADD_S, OP_SUB_S, OP_MUL_S,
    OP_MADD_S, OP_MSUB_S, OP_ADDSUB_S,
    OP_MIN_S, OP_MAX_S, OP_MINNUM_S, OP_MAXNUM_S,
    OP_FLOAT_S, OP_UFLOAT_S, OP_TRUNC_S, OP_UTRUNC_S,
    OP_FIROUND_S, OP_FIFLOOR_S, OP_FICEIL_S,
    OP_MOVT_S, OP_MOVF_S, OP_MOVEQZ_S, OP_MOVNEZ_S, OP_MOVLTZ_S, OP_MOVGEZ_S,
    OP_CMP_S,
    OP_NEXP01_S, OP_DIV0_S, OP_SQRT0_S, OP_RECIP0_S, OP_RSQRT0_S,
    OP_MKDADJ_S, OP_MKSADJ_S, OP_ADDEXP_S, OP_ADDEXPM_S, OP_DIVN_S,
    OP_FP_LAST = OP_DIVN_S,

    /* --- ConnX BBE32EP SIMD / Accumulators / Align / VBOOL (ops_bbe.c) --- */
    OP_BBE_FIRST,
    OP_BBE_ADDMOD16U = OP_BBE_FIRST,
    OP_BBE_VLOAD, OP_BBE_LVNX16F_I, OP_BBE_VSTORE,
    OP_BBE_LALIGN_I, OP_BBE_LALIGN_IP, OP_BBE_LANX16_IP, OP_BBE_LAVNX16_XP,
    OP_BBE_SALIGN_I, OP_BBE_SAVNX16_XP,
    OP_BBE_LBN_I, OP_BBE_LBN_2_I, OP_BBE_LBN_4_I,
    OP_BBE_SBN_I, OP_BBE_SBN_IP, OP_BBE_SBN_2_I, OP_BBE_SBN_2_IP,
    OP_BBE_MOVVV, OP_BBE_MOVWW, OP_BBE_MOVVINT16, OP_BBE_MOVVINT32, OP_BBE_MOVPINT16,
    OP_BBE_MOVVA16, OP_BBE_MOVVA16C, OP_BBE_MOVWINT40, OP_BBE_MOVWA32, OP_BBE_MOVSVA64,
    OP_BBE_MOVAV16, OP_BBE_MOVAVU16, OP_BBE_MOVAV16C,
    OP_BBE_EXTRNX16, OP_BBE_EXTRANX16, OP_BBE_EXTRNX16C,
    OP_BBE_MOVVSCF, OP_BBE_MOVSCFV,
    OP_BBE_MOVAB1, OP_BBE_MOVBRBV, OP_BBE_MOVBVBR,
    OP_BBE_MB, OP_BBE_NOTB, OP_BBE_ANDB, OP_BBE_ANDBC, OP_BBE_ORB, OP_BBE_ORBC, OP_BBE_XORB,
    OP_BBE_JOINB, OP_BBE_EXT0IB, OP_BBE_EXTRACTB, OP_BBE_EXTRBN, OP_BBE_EXTRBN_2,
    OP_BBE_MOVNX16T, OP_BBE_MOVIDXNX16,
    OP_BBE_REPN_4X64, OP_BBE_REPNX16C, OP_BBE_SELSN_4X64, OP_BBE_SELSNX16, OP_BBE_SELSNX16C,
    OP_BBE_MOVVSV, OP_BBE_MOVVSA32, OP_BBE_MOVVVS,
    OP_BBE_SELNX16, OP_BBE_SELUNX16, OP_BBE_SELNX16I, OP_BBE_DSELNX16I, OP_BBE_SHFLNX16I,
    /* Vector FP32 (supports pred=NONE/TRUE/FALSE via slot->pred) */
    OP_BBE_CONSTN_2XF32, OP_BBE_ABSN_2XF32, OP_BBE_NEGN_2XF32, OP_BBE_CONJN_2XF32,
    OP_BBE_ADDN_2XF32, OP_BBE_SUBN_2XF32, OP_BBE_MULN_2XF32,
    OP_BBE_MULANN_2XF32, OP_BBE_MULSNN_2XF32, OP_BBE_MULMN_2XF32, OP_BBE_MULMASN_2XF32,
    OP_BBE_ADDSUBN_2XF32,
    OP_BBE_FLOATN_2X32, OP_BBE_UFLOATN_2X32, OP_BBE_TRUNCN_2XF32, OP_BBE_UTRUNCN_2XF32,
    OP_BBE_NEXP01N_2XF32, OP_BBE_DIV0N_2XF32, OP_BBE_SQRT0N_2XF32,
    OP_BBE_RECIP0N_2XF32, OP_BBE_RSQRT0N_2XF32,
    OP_BBE_MKDADJN_2XF32, OP_BBE_MKSADJN_2XF32,
    OP_BBE_ADDEXPN_2XF32, OP_BBE_ADDEXPMN_2XF32, OP_BBE_DIVNN_2XF32,
    OP_BBE_VFP_CMP, OP_BBE_EQNX16C, OP_BBE_FIFLOORN_2XF32,
    OP_BBE_MINN_2XF32, OP_BBE_MAXN_2XF32, OP_BBE_MINNUMN_2XF32, OP_BBE_MAXNUMN_2XF32,
    OP_BBE_RBMAXNUMN_2XF32,
    /* 16x16 integer SIMD */
    OP_BBE_ADDNX16, OP_BBE_SUBNX16, OP_BBE_ANDNX16, OP_BBE_ORNX16,
    OP_BBE_SLLINX16, OP_BBE_SRAINX16, OP_BBE_SRANX16,
    OP_BBE_ADDSNX16F, OP_BBE_SUBNX16F,
    OP_BBE_EQNX16, OP_BBE_LTNX16, OP_BBE_LTUNX16, OP_BBE_LEUNX16,
    OP_BBE_MAXNX16, OP_BBE_MINUNX16, OP_BBE_BMAXNX16, OP_BBE_BMINNX16, OP_BBE_RBMAXNX16,
    /* 16x40 wide accumulators */
    OP_BBE_ADDNX40, OP_BBE_SRAINX40,
    OP_BBE_MULNX16, OP_BBE_MULUUNX16, OP_BBE_MULANX16, OP_BBE_MULANX16T,
    OP_BBE_MULUUANX16, OP_BBE_MULUSANX16,
    OP_BBE_MULNX16C, OP_BBE_MULNX16J, OP_BBE_MULANX16J, OP_BBE_MULANX16CT,
    OP_BBE_MAGINX16C, OP_BBE_RADDNX40C, OP_BBE_PACKLNX40, OP_BBE_PACKSNX40,
    OP_BBE_MOVVW, OP_BBE_MOVW2V,
    OP_BBE_MULRNX16PR, OP_BBE_MULRNX16C, OP_BBE_MULRNX16J,
    OP_BBE_DESCRNX16, OP_BBE_DESCRNX16C,
    OP_BBE_LAST = OP_BBE_DESCRNX16C,

    /* --- NXP BBX 24-bit Radar Extensions (ops_bbx.c) --- */
    OP_BBX_FIRST,
    OP_BBX_SCRLU = OP_BBX_FIRST, OP_BBX_LCRLU, OP_BBX_LDCQ128NB, OP_BBX_SLV128_I, OP_BBX_STRQ32,
    OP_BBX_MOVLL2N, OP_BBX_MOVSL2N, OP_BBX_MOVN2L, OP_BBX_MOVL2L, OP_BBX_MOVL2LT,
    OP_BBX_MOVI2L, OP_BBX_MOVA2L, OP_BBX_MOVA2LT, OP_BBX_MOVL2A, OP_BBX_MOVA2WW, OP_BBX_MOVWW2WW,
    OP_BBX_LVNX24, OP_BBX_SVNX24, OP_BBX_SAVNX24_XP, OP_BBX_SSNX24_I, OP_BBX_SPNX24_XP,
    OP_BBX_SLLSNX24, OP_BBX_NEGNX24T, OP_BBX_LTNX24, OP_BBX_LTENX24,
    OP_BBX_MAXNX24, OP_BBX_RMAXNX24, OP_BBX_SWPNX24C, OP_BBX_SHFNX24,
    OP_BBX_REPNX24, OP_BBX_REPNX24T, OP_BBX_REPNX24C,
    OP_BBX_SELNX24, OP_BBX_SELNX24S, OP_BBX_DSELNX24S,
    OP_BBX_FFTMULNX24CPACKQ, OP_BBX_FFTADD4,
    OP_BBX_LWALIGN_I, OP_BBX_SWALIGN_I,
    OP_BBX_MOVLWW2WL, OP_BBX_MOVHWW2WL, OP_BBX_MOV2XWL2WW,
    OP_BBX_MULANX24, OP_BBX_MULNX24C, OP_BBX_PACKVNX56,
    OP_BBX_INITOPBR, OP_BBX_LOB0NX16_I, OP_BBX_LOB1NX16_I, OP_BBX_SOB0NX16_I,
    OP_BBX_LOB0NX24_IP, OP_BBX_LLU0NX24_I, OP_BBX_SLU0NX16_I, OP_BBX_SLU0NX24_I, OP_BBX_SLU0NX24_IP,
    OP_BBX_LOAD_ST_I, OP_BBX_LOAD_ST_XP, OP_BBX_MOVL2ST, OP_BBX_MOVST2L,
    OP_BBX_LDS0, OP_BBX_STS0, OP_BBX_MOVI2S0, OP_BBX_MOVI2S1,
    OP_BBX_LAST = OP_BBX_MOVI2S1,
} bbe32_op;

/* Predecoded single slot inside a FLIX bundle. */
typedef struct bbe32_slot {
    uint16_t op;
    uint16_t isa_opc; /* original xtensa_opcode for diagnostics */
    uint8_t  sub;
    uint8_t  pred;
    uint8_t  nops;
    uint8_t  rf[BBE32_MAX_OPS];
    int32_t  val[BBE32_MAX_OPS];
} bbe32_slot;

/* Predecoded instruction or FLIX bundle cached by PC. */
typedef struct bbe32_bundle {
    uint32_t   pc;
    uint32_t   gen;
    uint8_t    size;
    uint8_t    nslots;
    uint8_t    valid;
    uint8_t    pad;
    bbe32_slot slots[BBE32_MAX_SLOTS];
} bbe32_bundle;

/* Sparse RAM page node (chained hash bucket). */
typedef struct bbe32_page {
    uint32_t           page_no;
    struct bbe32_page *next;
    uint8_t            data[BBE32_PAGE_SIZE];
} bbe32_page;

typedef struct bbe32_ram_map {
    uint32_t base;
    uint32_t size;
    uint8_t *host;
} bbe32_ram_map;

typedef struct bbe32_hook_entry {
    uint32_t      pc;
    bbe32_hook_fn fn;
    void         *opaque;
} bbe32_hook_entry;

typedef struct bbe32_watch_entry {
    uint32_t       lo;
    uint32_t       hi;
    bbe32_watch_fn fn;
    void          *opaque;
} bbe32_watch_entry;

/* Sparse BBX ORAM entry (bank, col) -> up to 64 bytes */
typedef struct bbe32_oram_entry {
    int32_t bank;
    int32_t col;
    uint8_t data[64];
} bbe32_oram_entry;

/* Sparse SPT W-register entry idx -> 16 x int24 */
typedef struct bbe32_wreg_entry {
    int32_t idx;
    int32_t lanes[16];
} bbe32_wreg_entry;

/* Sparse CRLU mailbox entry */
typedef struct bbe32_crlu_entry {
    uint32_t reg_id;
    uint32_t val;
} bbe32_crlu_entry;

/* Complete BBE32EP + BBX core state. */
struct bbe32_core {
    /* Optional shared external bus */
    s32r_bus bus;
    int      has_bus;
    int      strict_mem;

    /* Program counter & counters */
    uint32_t pc;
    uint32_t trap_pc;
    bbe32_trap_kind trap_kind;
    char     trap_info[128];
    uint64_t steps;
    uint32_t ccount;

    /* Windowed integer register file */
    uint32_t ar[BBE32_NUM_PHYS_AR];
    uint32_t windowbase;
    uint32_t windowstart;
    uint32_t ps;

    /* Zero-overhead loop, shift, circular buffer, boolean regs */
    uint32_t lbeg;
    uint32_t lend;
    uint32_t lcount;
    uint32_t sar;
    uint32_t cbegin;
    uint32_t cend;
    uint16_t br;

    /* BBE32EP vector, vbool, vsa, valign, wide accumulator regfiles */
    uint8_t  v[BBE32_NUM_V][32];
    uint16_t vb[BBE32_NUM_VB];
    uint8_t  s[BBE32_NUM_S][16];
    uint8_t  u[BBE32_NUM_U][32];
    uint8_t  u_off[BBE32_NUM_U];
    int64_t  wv[BBE32_NUM_WV][16];

    /* NXP BBX 24-bit radar extension regfiles & state */
    int32_t  lvec[BBE32_NUM_LVEC][16];
    int64_t  wwv[BBE32_NUM_WWV][16];
    uint8_t  wl[BBE32_NUM_WL][64];
    uint8_t  wl_off[BBE32_NUM_WL];
    int32_t  bbx_state[4][16]; /* stateA..stateD */
    uint8_t  bbx_state0[16];
    uint8_t  bbx_selects[2];
    uint8_t  bbx_opbr0;
    uint8_t  bbx_opbr1;
    uint8_t  bbx_opbw0;
    uint32_t bbx_ur_fft_states;
    uint32_t bbx_ur_opreg;

    /* FP & scalar control/special registers */
    uint32_t fcr;
    uint32_t fsr;
    uint32_t scf;
    uint32_t sregs[BBE32_MAX_SREGS];

    /* Dynamic sparse BBX ORAM, SPT W-regs, CRLU mailbox */
    bbe32_oram_entry *oram;
    size_t            oram_len;
    size_t            oram_cap;
    bbe32_wreg_entry *wregs;
    size_t            wregs_len;
    size_t            wregs_cap;
    bbe32_crlu_entry *crlu;
    size_t            crlu_len;
    size_t            crlu_cap;

    /* SPT command & response FIFOs */
    uint8_t  spt_cmd_q[BBE32_QUEUE_CAP][16];
    uint32_t spt_cmd_head;
    uint32_t spt_cmd_count;
    uint32_t spt_resp_q[BBE32_QUEUE_CAP];
    uint32_t spt_resp_head;
    uint32_t spt_resp_count;

    /* Memory subsystem (direct RAM maps + sparse internal 4 KiB pages) */
    bbe32_ram_map ram_maps[BBE32_MAX_RAM_MAPS];
    size_t        ram_map_cnt;
    bbe32_page   *pages[BBE32_PAGE_BUCKETS];
    size_t        page_cnt;

    /* Debug hooks, write watchpoints, trace, CRLU write observer */
    bbe32_hook_entry  hooks[BBE32_MAX_HOOKS];
    size_t            hook_cnt;
    bbe32_watch_entry watches[BBE32_MAX_WATCHES];
    size_t            watch_cnt;
    bbe32_trace_fn    trace_fn;
    void             *trace_opaque;
    bbe32_crlu_cb_fn  crlu_cb;
    void             *crlu_opaque;

    /* Direct-mapped predecoded FLIX bundle cache */
    bbe32_bundle cache[BBE32_BUNDLE_CACHE_SZ];
    uint32_t     cache_gen;
    uint64_t     cache_page_bloom;
    bbe32_stats  stats;
};

/* Compact header inside bbe32_tx: ONLY this ~64-byte header is zeroed each cycle! */
typedef struct bbe32_tx_hdr {
    uint8_t  has_next_pc;
    uint8_t  has_callinc;
    uint8_t  has_br_full;
    uint8_t  callinc_val;
    int8_t   windowbase_delta;
    uint8_t  n_ar;
    uint8_t  n_ar_phys;
    uint8_t  n_v;
    uint8_t  n_v_lane0;
    uint8_t  n_vb;
    uint8_t  n_s;
    uint8_t  n_u;
    uint8_t  n_wv;
    uint8_t  n_lvec;
    uint8_t  n_wwv;
    uint8_t  n_wl;
    uint8_t  n_br_bit;
    uint8_t  n_sreg;
    uint8_t  n_crlu;
    uint8_t  n_oram;
    uint8_t  n_wreg;
    uint8_t  n_mem;
    uint8_t  n_spt_resp;
    uint8_t  spt_cmd_pops;
    uint8_t  state_mask; /* bits 0..3: stateA..D, bit 4: state0, bit 5: opbr, bit 6: sel0, bit 7: sel1 */
    uint8_t  misc_mask;  /* bit 0: lbeg, 1: lend, 2: lcount, 3: sar, 4: ps, 5: scf */
    uint8_t  trap_kind;
    uint8_t  pad;
    uint32_t next_pc;
    uint16_t br_full_val;
    uint16_t pad2;
} bbe32_tx_hdr;

/* Stack-allocated FLIX bundle transaction buffer (zero heap allocation). */
typedef struct bbe32_tx {
    bbe32_tx_hdr h;

    uint8_t  ar_idx[8];
    uint32_t ar_val[8];
    uint16_t ar_phys_idx[4];
    uint32_t ar_phys_val[4];

    uint8_t  v_idx[8];
    uint8_t  v_val[8][32];
    uint8_t  v_lane0_idx[8];
    uint32_t v_lane0_val[8];

    uint8_t  vb_idx[8];
    uint16_t vb_val[8];

    uint8_t  s_idx[4];
    uint8_t  s_val[4][16];

    uint8_t  u_idx[4];
    uint8_t  u_off[4];
    uint8_t  u_val[4][32];

    uint8_t  wv_idx[4];
    int64_t  wv_val[4][16];

    uint8_t  lvec_idx[8];
    int32_t  lvec_val[8][16];

    uint8_t  wwv_idx[4];
    int64_t  wwv_val[4][16];

    uint8_t  wl_idx[4];
    uint8_t  wl_off[4];
    uint8_t  wl_val[4][64];

    uint8_t  br_bit_idx[8];
    uint8_t  br_bit_val[8];

    uint8_t  sreg_id[4];
    uint32_t sreg_val[4];

    uint32_t crlu_id[4];
    uint32_t crlu_val[4];

    int32_t  oram_bank[4];
    int32_t  oram_col[4];
    uint8_t  oram_len[4];
    uint8_t  oram_data[4][64];

    int32_t  wreg_idx[4];
    int32_t  wreg_lanes[4][16];

    uint32_t mem_addr[4];
    uint8_t  mem_len[4];
    uint8_t  mem_data[4][64];

    uint32_t spt_resp_val[4];

    int32_t  bbx_state[4][16];
    uint8_t  bbx_state0[16];
    uint8_t  bbx_opbr0, bbx_opbr1, bbx_opbw0;
    uint8_t  bbx_sel0, bbx_sel1;
    uint32_t new_lbeg, new_lend, new_lcount, new_sar, new_ps, new_scf;
} bbe32_tx;

/* --- Inline bit / saturation / float helpers --- */
static inline int32_t bbe32_s24(int32_t x) {
    uint32_t u = (uint32_t)x & 0xFFFFFFu;
    return (u & 0x800000u) ? (int32_t)(u | 0xFF000000u) : (int32_t)u;
}

static inline int32_t bbe32_sat24(int64_t x) {
    if (x > 0x7FFFFFll)  return 0x7FFFFF;
    if (x < -0x800000ll) return -0x800000;
    return (int32_t)x;
}

static inline int16_t bbe32_sat16(int64_t x) {
    if (x > 32767ll)  return 32767;
    if (x < -32768ll) return -32768;
    return (int16_t)x;
}

static inline int64_t bbe32_s40(int64_t x) {
    uint64_t u = (uint64_t)x & 0xFFFFFFFFFFull;
    return (u & 0x8000000000ull) ? (int64_t)(u | 0xFFFFFF0000000000ull) : (int64_t)u;
}

static inline int64_t bbe32_s56(int64_t x) {
    uint64_t u = (uint64_t)x & 0xFFFFFFFFFFFFFFull;
    return (u & 0x80000000000000ull) ? (int64_t)(u | 0xFF00000000000000ull) : (int64_t)u;
}

static inline uint32_t bbe32_f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static inline float bbe32_u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t bbe32_get_a_fast(const bbe32_core *c, unsigned idx) {
    return c->ar[(c->windowbase * 4u + idx) & (BBE32_NUM_PHYS_AR - 1u)];
}

static inline uint32_t bbe32_get_f32_bits_fast(const bbe32_core *c, unsigned idx) {
    uint32_t u;
    memcpy(&u, c->v[idx & 15u], 4);
    return u;
}

static inline float bbe32_get_f32_fast(const bbe32_core *c, unsigned idx) {
    return bbe32_u32_to_f32(bbe32_get_f32_bits_fast(c, idx));
}

static inline uint16_t bbe32_rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t bbe32_rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t bbe32_rd_le64(const uint8_t *p) {
    return (uint64_t)bbe32_rd_le32(p) | ((uint64_t)bbe32_rd_le32(p + 4) << 32);
}

static inline void bbe32_wr_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static inline void bbe32_wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}

static inline void bbe32_wr_le64(uint8_t *p, uint64_t v) {
    bbe32_wr_le32(p, (uint32_t)v);
    bbe32_wr_le32(p + 4, (uint32_t)(v >> 32));
}

/* --- Inline transaction helpers --- */
static inline void tx_set_a(bbe32_tx *tx, uint8_t idx, uint32_t val) {
    uint8_t n = tx->h.n_ar++;
    tx->ar_idx[n] = idx & 15u;
    tx->ar_val[n] = val;
}

static inline void tx_set_a_phys(bbe32_tx *tx, uint32_t phys_idx, uint32_t val) {
    uint8_t n = tx->h.n_ar_phys++;
    tx->ar_phys_idx[n] = (uint16_t)(phys_idx & (BBE32_NUM_PHYS_AR - 1u));
    tx->ar_phys_val[n] = val;
}

static inline void tx_set_v(bbe32_tx *tx, uint8_t idx, const uint8_t data[32]) {
    uint8_t n = tx->h.n_v++;
    tx->v_idx[n] = idx & 15u;
    memcpy(tx->v_val[n], data, 32);
}

static inline void tx_set_v_u32(bbe32_tx *tx, uint8_t idx, const uint32_t lanes[8]) {
    uint8_t n = tx->h.n_v++;
    tx->v_idx[n] = idx & 15u;
    for (int i = 0; i < 8; i++)
        bbe32_wr_le32(tx->v_val[n] + i * 4, lanes[i]);
}

static inline void tx_set_v_f32(bbe32_tx *tx, uint8_t idx, const float lanes[8]) {
    uint8_t n = tx->h.n_v++;
    tx->v_idx[n] = idx & 15u;
    for (int i = 0; i < 8; i++)
        bbe32_wr_le32(tx->v_val[n] + i * 4, bbe32_f32_to_u32(lanes[i]));
}

static inline void tx_set_v_u16(bbe32_tx *tx, uint8_t idx, const uint16_t lanes[16]) {
    uint8_t n = tx->h.n_v++;
    tx->v_idx[n] = idx & 15u;
    for (int i = 0; i < 16; i++)
        bbe32_wr_le16(tx->v_val[n] + i * 2, lanes[i]);
}

static inline void tx_set_v_i16(bbe32_tx *tx, uint8_t idx, const int16_t lanes[16]) {
    uint8_t n = tx->h.n_v++;
    tx->v_idx[n] = idx & 15u;
    for (int i = 0; i < 16; i++)
        bbe32_wr_le16(tx->v_val[n] + i * 2, (uint16_t)lanes[i]);
}

static inline void tx_set_v_u64(bbe32_tx *tx, uint8_t idx, const uint64_t lanes[4]) {
    uint8_t n = tx->h.n_v++;
    tx->v_idx[n] = idx & 15u;
    for (int i = 0; i < 4; i++)
        bbe32_wr_le64(tx->v_val[n] + i * 8, lanes[i]);
}

static inline void tx_set_f32_bits(bbe32_tx *tx, uint8_t idx, uint32_t bits) {
    uint8_t n = tx->h.n_v_lane0++;
    tx->v_lane0_idx[n] = idx & 15u;
    tx->v_lane0_val[n] = bits;
}

static inline void tx_set_f32(bbe32_tx *tx, uint8_t idx, float val) {
    tx_set_f32_bits(tx, idx, bbe32_f32_to_u32(val));
}

static inline void tx_set_vb(bbe32_tx *tx, uint8_t idx, uint16_t val) {
    uint8_t n = tx->h.n_vb++;
    tx->vb_idx[n] = idx & 7u;
    tx->vb_val[n] = val;
}

static inline void tx_set_s(bbe32_tx *tx, uint8_t idx, const uint8_t lanes[16]) {
    uint8_t n = tx->h.n_s++;
    tx->s_idx[n] = idx & 7u;
    for (int i = 0; i < 16; i++)
        tx->s_val[n][i] = lanes[i] & 0x7Fu;
}

static inline void tx_set_u(bbe32_tx *tx, uint8_t idx, const uint8_t data[32], uint8_t off) {
    uint8_t n = tx->h.n_u++;
    tx->u_idx[n] = idx & 3u;
    tx->u_off[n] = off & 31u;
    memcpy(tx->u_val[n], data, 32);
}

static inline void tx_set_wv(bbe32_tx *tx, uint8_t idx, const int64_t lanes[16]) {
    uint8_t n = tx->h.n_wv++;
    tx->wv_idx[n] = idx & 3u;
    memcpy(tx->wv_val[n], lanes, 16 * sizeof(int64_t));
}

static inline void tx_set_lvec(bbe32_tx *tx, uint8_t idx, const int32_t lanes[16]) {
    uint8_t n = tx->h.n_lvec++;
    tx->lvec_idx[n] = idx & 15u;
    memcpy(tx->lvec_val[n], lanes, 16 * sizeof(int32_t));
}

static inline void tx_set_wwv(bbe32_tx *tx, uint8_t idx, const int64_t lanes[16]) {
    uint8_t n = tx->h.n_wwv++;
    tx->wwv_idx[n] = idx & 3u;
    memcpy(tx->wwv_val[n], lanes, 16 * sizeof(int64_t));
}

static inline void tx_set_wl(bbe32_tx *tx, uint8_t idx, const uint8_t data[64], uint8_t off) {
    uint8_t n = tx->h.n_wl++;
    tx->wl_idx[n] = idx & 3u;
    tx->wl_off[n] = off & 63u;
    memcpy(tx->wl_val[n], data, 64);
}

static inline void tx_set_br_bit(bbe32_tx *tx, uint8_t bit, uint8_t val) {
    uint8_t n = tx->h.n_br_bit++;
    tx->br_bit_idx[n] = bit & 15u;
    tx->br_bit_val[n] = val ? 1u : 0u;
}

static inline void tx_write_mem(bbe32_tx *tx, uint32_t addr, const uint8_t *data, uint8_t len) {
    uint8_t n = tx->h.n_mem++;
    tx->mem_addr[n] = addr;
    tx->mem_len[n] = len;
    memcpy(tx->mem_data[n], data, len);
}

static inline void tx_jump(bbe32_tx *tx, uint32_t target) {
    tx->h.has_next_pc = 1;
    tx->h.next_pc = target;
}

/* --- Cross-module internal functions --- */
int  bbe32_decode_init(void);
int  bbe32_decode_bundle(bbe32_core *c, uint32_t pc, bbe32_bundle *out);
const char *bbe32_isa_opcode_name_by_id(uint16_t isa_opc);
int  bbe32_sysreg_id_by_name(const char *name);

/* Shared FP32 / BBE helpers */
extern const uint32_t bbe32_fp_const_table[16];
extern const uint8_t  bbe32_selnx16i_valid[64];
extern const int8_t   bbe32_selnx16i_table[64][16];
extern const int8_t   bbe32_dselnx16i_hi[8][16];
extern const int8_t   bbe32_dselnx16i_lo[8][16];

float    bbe32_fmaf(float a, float b, float c);
float    bbe32_round_nearest_even_f32(float x);
int32_t  bbe32_trunc_to_i32(float x, int scale_pow2);
uint32_t bbe32_trunc_to_u32(float x, int scale_pow2);
uint32_t bbe32_nexp01_bits(uint32_t bits);
uint32_t bbe32_div0_bits(uint32_t bits);
uint32_t bbe32_sqrt0_bits(uint32_t bits);
uint32_t bbe32_recip0_bits(uint32_t bits);
uint32_t bbe32_rsqrt0_bits(uint32_t bits);
uint32_t bbe32_mkdadj_bits(uint32_t denom_bits, uint32_t numer_bits);
uint32_t bbe32_mksadj_bits(uint32_t src_bits);
uint32_t bbe32_addexp_bits(uint32_t fr_bits, uint32_t fs_bits);
uint32_t bbe32_addexpm_bits(uint32_t fr_bits, uint32_t fs_bits);
uint32_t bbe32_divn_bits(uint32_t fr_bits, uint32_t fs_bits, uint32_t ft_bits);

/* Slot executors (return 0 on ok, -1 on unimpl/fault with trap set on tx/core). */
int bbe32_exec_core(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx);
int bbe32_exec_fp(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx);
int bbe32_exec_bbe(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx);
int bbe32_exec_bbx(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx);

/* Internal memory read helper that handles faults cleanly. */
int bbe32_mem_read_checked(bbe32_core *c, uint32_t addr, uint8_t *dst, size_t len);
uint32_t bbe32_sysreg_read_id(const bbe32_core *c, uint8_t sr_id);
void     bbe32_sysreg_write_tx(bbe32_tx *tx, uint8_t sr_id, uint32_t val);

#endif /* S32R_BBE32_PRIV_H */
