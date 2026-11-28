/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Binary FLIX decoder, O(1) ISA-opcode -> internal-enum map, sysreg name map,
 * and in-place binary R_XTENSA_SLOT* relocation patcher using vendored
 * GNU Binutils `xtensa-isa.c` + `xtensa-modules.c`.
 */

#include "bbe32_priv.h"
#include "binutils/xtensa-isa.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint16_t op;
    uint8_t  sub;
    uint8_t  pred;
} opc_entry;

static xtensa_isa g_isa = NULL;
static int        g_max_len = 16;
static int        g_num_opcs = 0;
static opc_entry  g_opc_map[BBE32_MAX_ISA_OPCODES];

/* Sysreg name registry for dynamic `rsr.*` / `wsr.*` / `xsr.*` / `rur.*` / `wur.*`. */
static char   g_sreg_names[BBE32_MAX_SREGS][32];
static size_t g_sreg_count = 0;

static int strcasecmp_ascii(const char *a, const char *b) {
    while (*a && *b) {
        int ca = tolower((unsigned char)*a++);
        int cb = tolower((unsigned char)*b++);
        if (ca != cb)
            return ca - cb;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

static void init_sysreg_table(void) {
    if (g_sreg_count > 0)
        return;
    static const char *const fixed_names[] = {
        [BBE32_SR_SAR]            = "sar",
        [BBE32_SR_LBEG]           = "lbeg",
        [BBE32_SR_LEND]           = "lend",
        [BBE32_SR_LCOUNT]         = "lcount",
        [BBE32_SR_CCOUNT]         = "ccount",
        [BBE32_SR_PS]             = "ps",
        [BBE32_SR_BR]             = "br",
        [BBE32_SR_WINDOWBASE]     = "windowbase",
        [BBE32_SR_WINDOWSTART]    = "windowstart",
        [BBE32_SR_CBEGIN]         = "cbegin",
        [BBE32_SR_CEND]           = "cend",
        [BBE32_SR_FCR]            = "fcr",
        [BBE32_SR_FSR]            = "fsr",
        [BBE32_SR_BBX_FFT_STATES] = "bbx_ur_fft_states",
        [BBE32_SR_BBX_OPREG]      = "bbx_ur_opreg",
        [BBE32_SR_EPC1]           = "epc1",
        [BBE32_SR_EPC2]           = "epc2",
        [BBE32_SR_EPC3]           = "epc3",
        [BBE32_SR_EPC4]           = "epc4",
        [BBE32_SR_EPC5]           = "epc5",
        [BBE32_SR_EPS2]           = "eps2",
        [BBE32_SR_EPS3]           = "eps3",
        [BBE32_SR_EPS4]           = "eps4",
        [BBE32_SR_EPS5]           = "eps5",
        [BBE32_SR_DEPC]           = "depc",
        [BBE32_SR_CPENABLE]       = "cpenable",
        [BBE32_SR_VECBASE]        = "vecbase",
        [BBE32_SR_MEMCTL]         = "memctl",
        [BBE32_SR_PREFCTL]        = "prefctl",
        [BBE32_SR_INTENABLE]      = "intenable",
        [BBE32_SR_INTERRUPT]      = "interrupt",
        [BBE32_SR_PRID]           = "prid",
    };
    g_sreg_count = BBE32_SR_GENERIC_BASE;
    for (size_t i = 0; i < BBE32_SR_GENERIC_BASE; i++) {
        if (fixed_names[i]) {
            snprintf(g_sreg_names[i], sizeof(g_sreg_names[i]), "%s", fixed_names[i]);
        }
    }
}

int bbe32_sysreg_id_by_name(const char *name) {
    init_sysreg_table();
    if (!name || !*name)
        return -1;
    for (size_t i = 0; i < g_sreg_count; i++) {
        if (strcasecmp_ascii(g_sreg_names[i], name) == 0)
            return (int)i;
    }
    if (g_sreg_count >= BBE32_MAX_SREGS)
        return -1;
    size_t idx = g_sreg_count++;
    size_t j = 0;
    for (; name[j] && j + 1 < sizeof(g_sreg_names[idx]); j++)
        g_sreg_names[idx][j] = (char)tolower((unsigned char)name[j]);
    g_sreg_names[idx][j] = '\0';
    return (int)idx;
}

typedef struct {
    const char *name;
    uint16_t    op;
    uint8_t     sub;
    uint8_t     pred;
} name_map_row;

#define VSUB(mode, sz) ((uint8_t)(((mode) << 4) | (sz)))

static const name_map_row g_name_rows[] = {
    /* --- NOPs, barriers, cache hints --- */
    { "nop", OP_NOP, 0, 0 }, { "nop.n", OP_NOP, 0, 0 },
    { "isync", OP_NOP, 0, 0 }, { "dsync", OP_NOP, 0, 0 },
    { "esync", OP_NOP, 0, 0 }, { "rsync", OP_NOP, 0, 0 },
    { "extw", OP_NOP, 0, 0 }, { "memw", OP_NOP, 0, 0 },
    { "dpfr", OP_NOP, 0, 0 }, { "dpfw", OP_NOP, 0, 0 },
    { "dpfro", OP_NOP, 0, 0 }, { "dpfwo", OP_NOP, 0, 0 },
    { "dhwb", OP_NOP, 0, 0 }, { "dhwbi", OP_NOP, 0, 0 },
    { "dhi", OP_NOP, 0, 0 }, { "dii", OP_NOP, 0, 0 },
    { "diwb", OP_NOP, 0, 0 }, { "diwbi", OP_NOP, 0, 0 },
    { "dhi.b", OP_NOP, 0, 0 }, { "dhwb.b", OP_NOP, 0, 0 },
    { "dhwbi.b", OP_NOP, 0, 0 }, { "diwb.b", OP_NOP, 0, 0 },
    { "diwbi.b", OP_NOP, 0, 0 }, { "dii.b", OP_NOP, 0, 0 },
    { "ihi", OP_NOP, 0, 0 }, { "iii", OP_NOP, 0, 0 }, { "ipf", OP_NOP, 0, 0 },
    { "clrex", OP_NOP, 0, 0 }, { "waiti", OP_NOP, 0, 0 },
    { "wptlb", OP_NOP, 0, 0 }, { "pptlb", OP_NOP, 0, 0 },
    { "rptlb0", OP_NOP, 0, 0 }, { "rptlb1", OP_NOP, 0, 0 },
    { "sdcw", OP_NOP, 0, 0 }, { "ldct", OP_NOP, 0, 0 },

    /* --- Moves, constants, conditional moves --- */
    { "mov", OP_MOV, 0, 0 }, { "mov.n", OP_MOV, 0, 0 }, { "movsp", OP_MOV, 0, 0 },
    { "movi", OP_MOVI, 0, 0 }, { "movi.n", OP_MOVI, 0, 0 },
    { "const16", OP_CONST16, 0, 0 },
    { "moveqz", OP_MOVEQZ, 0, 0 }, { "movnez", OP_MOVNEZ, 0, 0 },
    { "movltz", OP_MOVLTZ, 0, 0 }, { "movgez", OP_MOVGEZ, 0, 0 },
    { "movt", OP_MOVT, 0, 0 }, { "movf", OP_MOVF, 0, 0 },

    /* --- Integer ALU --- */
    { "add", OP_ADD, 0, 0 }, { "add.n", OP_ADD, 0, 0 },
    { "addi", OP_ADDI, 0, 0 }, { "addi.n", OP_ADDI, 0, 0 }, { "addmi", OP_ADDI, 0, 0 },
    { "sub", OP_SUB, 0, 0 },
    { "addx2", OP_ADDX, 1, 0 }, { "addx4", OP_ADDX, 2, 0 }, { "addx8", OP_ADDX, 3, 0 },
    { "subx2", OP_SUBX, 1, 0 }, { "subx4", OP_SUBX, 2, 0 }, { "subx8", OP_SUBX, 3, 0 },
    { "neg", OP_NEG, 0, 0 }, { "abs", OP_ABS, 0, 0 },
    { "min", OP_MIN, 0, 0 }, { "max", OP_MAX, 0, 0 },
    { "minu", OP_MINU, 0, 0 }, { "maxu", OP_MAXU, 0, 0 },
    { "clamps", OP_CLAMPS, 0, 0 }, { "sext", OP_SEXT, 0, 0 },
    { "salt", OP_SALT, 0, 0 }, { "saltu", OP_SALTU, 0, 0 },

    /* --- Bitwise & shifts --- */
    { "and", OP_AND, 0, 0 }, { "or", OP_OR, 0, 0 }, { "xor", OP_XOR, 0, 0 },
    { "extui", OP_EXTUI, 0, 0 }, { "nsa", OP_NSA, 0, 0 }, { "nsau", OP_NSAU, 0, 0 },
    { "slli", OP_SLLI, 0, 0 }, { "srli", OP_SRLI, 0, 0 }, { "srai", OP_SRAI, 0, 0 },
    { "ssl", OP_SSL, 0, 0 }, { "ssr", OP_SSR, 0, 0 }, { "ssai", OP_SSAI, 0, 0 },
    { "ssa8l", OP_SSA8L, 0, 0 }, { "ssa8b", OP_SSA8B, 0, 0 },
    { "sll", OP_SLL, 0, 0 }, { "srl", OP_SRL, 0, 0 }, { "sra", OP_SRA, 0, 0 }, { "src", OP_SRC, 0, 0 },

    /* --- Mul & Div --- */
    { "mull", OP_MULL, 0, 0 }, { "mulsh", OP_MULSH, 0, 0 }, { "muluh", OP_MULUH, 0, 0 },
    { "mul16s", OP_MUL16S, 0, 0 }, { "mul16u", OP_MUL16U, 0, 0 },
    { "quos", OP_QUOS, 0, 0 }, { "quou", OP_QUOU, 0, 0 },
    { "rems", OP_REMS, 0, 0 }, { "remu", OP_REMU, 0, 0 },

    /* --- Scalar BR booleans --- */
    { "andb", OP_ANDB, 0, 0 }, { "andbc", OP_ANDBC, 0, 0 },
    { "orb", OP_ORB, 0, 0 }, { "orbc", OP_ORBC, 0, 0 }, { "xorb", OP_XORB, 0, 0 },
    { "any4", OP_ANY_ALL, 4, 0 }, { "all4", OP_ANY_ALL, 0x14, 0 },
    { "any8", OP_ANY_ALL, 8, 0 }, { "all8", OP_ANY_ALL, 0x18, 0 },

    /* --- Memory loads & stores --- */
    { "l8ui", OP_L8UI, 0, 0 }, { "l16ui", OP_L16UI, 0, 0 },
    { "l16si", OP_L16SI, 0, 0 }, { "bbe_l16si_s1", OP_L16SI, 0, 0 },
    { "l32i", OP_L32I, 0, 0 }, { "l32i.n", OP_L32I, 0, 0 }, { "l32ai", OP_L32I, 0, 0 },
    { "l32e", OP_L32I, 0, 0 }, { "bbe_l32i_n_s1", OP_L32I, 0, 0 },
    { "l32ex", OP_L32EX, 0, 0 }, { "l32r", OP_L32R, 0, 0 },
    { "s8i", OP_S8I, 0, 0 }, { "s16i", OP_S16I, 0, 0 },
    { "s32i", OP_S32I, 0, 0 }, { "s32i.n", OP_S32I, 0, 0 },
    { "s32ri", OP_S32I, 0, 0 }, { "s32nb", OP_S32I, 0, 0 }, { "s32e", OP_S32I, 0, 0 },
    { "getex", OP_GETEX, 0, 0 },

    /* --- Jumps, calls, windowed ABI --- */
    { "j", OP_J, 0, 0 }, { "jx", OP_JX, 0, 0 },
    { "call0", OP_CALL, 0, 0 }, { "call4", OP_CALL, 1, 0 },
    { "call8", OP_CALL, 2, 0 }, { "call12", OP_CALL, 3, 0 },
    { "callx0", OP_CALLX, 0, 0 }, { "callx4", OP_CALLX, 1, 0 },
    { "callx8", OP_CALLX, 2, 0 }, { "callx12", OP_CALLX, 3, 0 },
    { "entry", OP_ENTRY, 0, 0 },
    { "ret", OP_RET, 0, 0 }, { "ret.n", OP_RET, 0, 0 },
    { "retw", OP_RETW, 0, 0 }, { "retw.n", OP_RETW, 0, 0 },
    { "rotw", OP_ROTW, 0, 0 },

    /* --- Conditional branches --- */
    { "beqz", OP_BRANCH, BR_EQZ, 0 }, { "beqz.n", OP_BRANCH, BR_EQZ, 0 }, { "beqz.w15", OP_BRANCH, BR_EQZ, 0 },
    { "bnez", OP_BRANCH, BR_NEZ, 0 }, { "bnez.n", OP_BRANCH, BR_NEZ, 0 }, { "bnez.w15", OP_BRANCH, BR_NEZ, 0 },
    { "bgez", OP_BRANCH, BR_GEZ, 0 }, { "bgez.w15", OP_BRANCH, BR_GEZ, 0 },
    { "bltz", OP_BRANCH, BR_LTZ, 0 }, { "bltz.w15", OP_BRANCH, BR_LTZ, 0 },
    { "beq", OP_BRANCH, BR_EQ, 0 }, { "beq.w15", OP_BRANCH, BR_EQ, 0 },
    { "bne", OP_BRANCH, BR_NE, 0 }, { "bne.w15", OP_BRANCH, BR_NE, 0 },
    { "bge", OP_BRANCH, BR_GE, 0 }, { "bge.w15", OP_BRANCH, BR_GE, 0 },
    { "blt", OP_BRANCH, BR_LT, 0 }, { "blt.w15", OP_BRANCH, BR_LT, 0 },
    { "bgeu", OP_BRANCH, BR_GEU, 0 }, { "bgeu.w15", OP_BRANCH, BR_GEU, 0 },
    { "bltu", OP_BRANCH, BR_LTU, 0 }, { "bltu.w15", OP_BRANCH, BR_LTU, 0 },
    { "beqi", OP_BRANCH, BR_EQI, 0 }, { "beqi.w15", OP_BRANCH, BR_EQI, 0 },
    { "bnei", OP_BRANCH, BR_NEI, 0 }, { "bnei.w15", OP_BRANCH, BR_NEI, 0 },
    { "bgei", OP_BRANCH, BR_GEI, 0 }, { "bgei.w15", OP_BRANCH, BR_GEI, 0 },
    { "blti", OP_BRANCH, BR_LTI, 0 }, { "blti.w15", OP_BRANCH, BR_LTI, 0 },
    { "bgeui", OP_BRANCH, BR_GEUI, 0 }, { "bgeui.w15", OP_BRANCH, BR_GEUI, 0 },
    { "bltui", OP_BRANCH, BR_LTUI, 0 }, { "bltui.w15", OP_BRANCH, BR_LTUI, 0 },
    { "ball", OP_BRANCH, BR_ALL, 0 }, { "ball.w15", OP_BRANCH, BR_ALL, 0 },
    { "bnall", OP_BRANCH, BR_NALL, 0 }, { "bnall.w15", OP_BRANCH, BR_NALL, 0 },
    { "bany", OP_BRANCH, BR_ANY, 0 }, { "bany.w15", OP_BRANCH, BR_ANY, 0 },
    { "bnone", OP_BRANCH, BR_NONE, 0 }, { "bnone.w15", OP_BRANCH, BR_NONE, 0 },
    { "bbc", OP_BRANCH, BR_BBC, 0 }, { "bbc.w15", OP_BRANCH, BR_BBC, 0 },
    { "bbs", OP_BRANCH, BR_BBS, 0 }, { "bbs.w15", OP_BRANCH, BR_BBS, 0 },
    { "bbci", OP_BRANCH, BR_BBCI, 0 }, { "bbci.w15", OP_BRANCH, BR_BBCI, 0 },
    { "bbsi", OP_BRANCH, BR_BBSI, 0 }, { "bbsi.w15", OP_BRANCH, BR_BBSI, 0 },
    { "bt", OP_BRANCH, BR_BT, 0 }, { "bf", OP_BRANCH, BR_BF, 0 },

    /* --- Hardware loops, traps, returns --- */
    { "loop", OP_LOOP, 0, 0 }, { "loopnez", OP_LOOPNEZ, 0, 0 }, { "loopgtz", OP_LOOPGTZ, 0, 0 },
    { "rsil", OP_RSIL, 0, 0 },
    { "break", OP_TRAP, BBE32_TRAP_BREAK, 0 }, { "break.n", OP_TRAP, BBE32_TRAP_BREAK, 0 },
    { "ill", OP_TRAP, BBE32_TRAP_ILL, 0 }, { "ill.n", OP_TRAP, BBE32_TRAP_ILL, 0 },
    { "simcall", OP_TRAP, BBE32_TRAP_SIMCALL, 0 },
    { "rfe", OP_RFE, 0, 0 }, { "rfi", OP_RFI, 0, 0 },
    { "rfdo", OP_RFDO, 0, 0 }, { "rfwo", OP_RFWO, 0, 0 }, { "rfwu", OP_RFWU, 0, 0 },

    /* --- Scalar VFPU --- */
    { "wfr", OP_WFR, 0, 0 }, { "rfr", OP_RFR, 0, 0 },
    { "mov.s", OP_MOV_S, 0, 0 }, { "const.s", OP_CONST_S, 0, 0 },
    { "abs.s", OP_ABS_S, 0, 0 }, { "neg.s", OP_NEG_S, 0, 0 },
    { "add.s", OP_ADD_S, 0, 0 }, { "sub.s", OP_SUB_S, 0, 0 }, { "mul.s", OP_MUL_S, 0, 0 },
    { "madd.s", OP_MADD_S, 0, 0 }, { "maddn.s", OP_MADD_S, 0, 0 },
    { "msub.s", OP_MSUB_S, 0, 0 }, { "msubn.s", OP_MSUB_S, 0, 0 },
    { "addsub.s", OP_ADDSUB_S, 0, 0 },
    { "min.s", OP_MIN_S, 0, 0 }, { "max.s", OP_MAX_S, 0, 0 },
    { "minnum.s", OP_MINNUM_S, 0, 0 }, { "maxnum.s", OP_MAXNUM_S, 0, 0 },
    { "float.s", OP_FLOAT_S, 0, 0 }, { "ufloat.s", OP_UFLOAT_S, 0, 0 },
    { "trunc.s", OP_TRUNC_S, 0, 0 }, { "utrunc.s", OP_UTRUNC_S, 0, 0 },
    { "firound.s", OP_FIROUND_S, 0, 0 }, { "fifloor.s", OP_FIFLOOR_S, 0, 0 }, { "ficeil.s", OP_FICEIL_S, 0, 0 },
    { "movt.s", OP_MOVT_S, 0, 0 }, { "movf.s", OP_MOVF_S, 0, 0 },
    { "moveqz.s", OP_MOVEQZ_S, 0, 0 }, { "movnez.s", OP_MOVNEZ_S, 0, 0 },
    { "movltz.s", OP_MOVLTZ_S, 0, 0 }, { "movgez.s", OP_MOVGEZ_S, 0, 0 },
    { "oeq.s", OP_CMP_S, FPCMP_OEQ, 0 }, { "ole.s", OP_CMP_S, FPCMP_OLE, 0 },
    { "olt.s", OP_CMP_S, FPCMP_OLT, 0 }, { "un.s", OP_CMP_S, FPCMP_UN, 0 },
    { "ueq.s", OP_CMP_S, FPCMP_UEQ, 0 }, { "ule.s", OP_CMP_S, FPCMP_ULE, 0 }, { "uleq.s", OP_CMP_S, FPCMP_ULE, 0 },
    { "ult.s", OP_CMP_S, FPCMP_ULT, 0 }, { "ultq.s", OP_CMP_S, FPCMP_ULT, 0 },
    { "uneq.s", OP_CMP_S, FPCMP_UNEQ, 0 }, { "oneq.s", OP_CMP_S, FPCMP_ONEQ, 0 },
    { "nexp01.s", OP_NEXP01_S, 0, 0 }, { "div0.s", OP_DIV0_S, 0, 0 },
    { "sqrt0.s", OP_SQRT0_S, 0, 0 }, { "recip0.s", OP_RECIP0_S, 0, 0 }, { "rsqrt0.s", OP_RSQRT0_S, 0, 0 },
    { "mkdadj.s", OP_MKDADJ_S, 0, 0 }, { "mksadj.s", OP_MKSADJ_S, 0, 0 },
    { "addexp.s", OP_ADDEXP_S, 0, 0 }, { "addexpm.s", OP_ADDEXPM_S, 0, 0 }, { "divn.s", OP_DIVN_S, 0, 0 },

    /* --- ConnX BBE32EP SIMD / Align / VBOOL / Accumulators --- */
    { "bbe_addmod16u", OP_BBE_ADDMOD16U, 0, 0 },
    { "bbe_lvnx16_i", OP_BBE_VLOAD, VSUB(VADDR_I, VSZ_32), 0 },
    { "bbe_lvnx16_i_n", OP_BBE_VLOAD, VSUB(VADDR_I, VSZ_32), 0 },
    { "bbe_lvnx16_ip", OP_BBE_VLOAD, VSUB(VADDR_IP, VSZ_32), 0 },
    { "bbe_lvnx16_x", OP_BBE_VLOAD, VSUB(VADDR_X, VSZ_32), 0 },
    { "bbe_lvnx16_xp", OP_BBE_VLOAD, VSUB(VADDR_XP, VSZ_32), 0 },
    { "bbe_lvnx16f_i", OP_BBE_LVNX16F_I, 0, 0 },
    { "bbe_svnx16_i", OP_BBE_VSTORE, VSUB(VADDR_I, VSZ_32), BBE32_PRED_NONE },
    { "bbe_svnx16_i_n", OP_BBE_VSTORE, VSUB(VADDR_I, VSZ_32), BBE32_PRED_NONE },
    { "bbe_svnx16_ip", OP_BBE_VSTORE, VSUB(VADDR_IP, VSZ_32), BBE32_PRED_NONE },
    { "bbe_svnx16_x", OP_BBE_VSTORE, VSUB(VADDR_X, VSZ_32), BBE32_PRED_NONE },
    { "bbe_svnx16_xp", OP_BBE_VSTORE, VSUB(VADDR_XP, VSZ_32), BBE32_PRED_NONE },
    { "bbe_svnx16t_i", OP_BBE_VSTORE, VSUB(VADDR_I, VSZ_32), BBE32_PRED_TRUE },
    { "bbe_svnx16f_i", OP_BBE_VSTORE, VSUB(VADDR_I, VSZ_32), BBE32_PRED_FALSE },
    { "bbe_svnx16t_x", OP_BBE_VSTORE, VSUB(VADDR_X, VSZ_32), BBE32_PRED_TRUE },
    { "bbe_svnx16f_x", OP_BBE_VSTORE, VSUB(VADDR_X, VSZ_32), BBE32_PRED_FALSE },
    { "bbe_lsn_4x64_i", OP_BBE_VLOAD, VSUB(VADDR_I, VSZ_8), 0 },
    { "bbe_lsn_4x64_ip", OP_BBE_VLOAD, VSUB(VADDR_IP, VSZ_8), 0 },
    { "bbe_ssn_4x64_i", OP_BBE_VSTORE, VSUB(VADDR_I, VSZ_8), BBE32_PRED_NONE },
    { "bbe_ssn_4x64_ip", OP_BBE_VSTORE, VSUB(VADDR_IP, VSZ_8), BBE32_PRED_NONE },
    { "bbe_lpnx16_i", OP_BBE_VLOAD, VSUB(VADDR_I, VSZ_4), 0 },
    { "bbe_lpnx16_ip", OP_BBE_VLOAD, VSUB(VADDR_IP, VSZ_4), 0 },
    { "bbe_lpnx16_x", OP_BBE_VLOAD, VSUB(VADDR_X, VSZ_4), 0 },
    { "bbe_lpnx16_xp", OP_BBE_VLOAD, VSUB(VADDR_XP, VSZ_4), 0 },
    { "bbe_spnx16_i", OP_BBE_VSTORE, VSUB(VADDR_I, VSZ_4), BBE32_PRED_NONE },
    { "bbe_spnx16_ip", OP_BBE_VSTORE, VSUB(VADDR_IP, VSZ_4), BBE32_PRED_NONE },
    { "bbe_spnx16_x", OP_BBE_VSTORE, VSUB(VADDR_X, VSZ_4), BBE32_PRED_NONE },
    { "bbe_spnx16_xp", OP_BBE_VSTORE, VSUB(VADDR_XP, VSZ_4), BBE32_PRED_NONE },
    { "bbe_lalign_i", OP_BBE_LALIGN_I, 0, 0 }, { "bbe_lalign_ip", OP_BBE_LALIGN_IP, 0, 0 },
    { "bbe_lanx16_ip", OP_BBE_LANX16_IP, 0, 0 }, { "bbe_lavnx16_xp", OP_BBE_LAVNX16_XP, 0, 0 },
    { "bbe_salign_i", OP_BBE_SALIGN_I, 0, 0 }, { "bbe_savnx16_xp", OP_BBE_SAVNX16_XP, 0, 0 },
    { "bbe_lbn_i", OP_BBE_LBN_I, 0, 0 }, { "bbe_lbn_2_i", OP_BBE_LBN_2_I, 0, 0 }, { "bbe_lbn_4_i", OP_BBE_LBN_4_I, 0, 0 },
    { "bbe_sbn_i", OP_BBE_SBN_I, 0, 0 }, { "bbe_sbn_ip", OP_BBE_SBN_IP, 0, 0 },
    { "bbe_sbn_2_i", OP_BBE_SBN_2_I, 0, 0 }, { "bbe_sbn_2_ip", OP_BBE_SBN_2_IP, 0, 0 },

    { "bbe_movvv", OP_BBE_MOVVV, 0, 0 }, { "bbe_movww", OP_BBE_MOVWW, 0, 0 },
    { "bbe_movvint16", OP_BBE_MOVVINT16, 0, 0 }, { "bbe_movvint32", OP_BBE_MOVVINT32, 0, 0 },
    { "bbe_movpint16", OP_BBE_MOVPINT16, 0, 0 },
    { "bbe_movva16", OP_BBE_MOVVA16, 0, 0 }, { "bbe_movva16c", OP_BBE_MOVVA16C, 0, 0 },
    { "bbe_movwint40", OP_BBE_MOVWINT40, 0, 0 }, { "bbe_movwa32", OP_BBE_MOVWA32, 0, 0 },
    { "bbe_movsva64", OP_BBE_MOVSVA64, 0, 0 },
    { "bbe_movav16", OP_BBE_MOVAV16, 0, 0 }, { "bbe_movav16_s2", OP_BBE_MOVAV16, 0, 0 },
    { "bbe_movavu16_s2", OP_BBE_MOVAVU16, 0, 0 },
    { "bbe_movav16c", OP_BBE_MOVAV16C, 0, 0 }, { "bbe_movav16c_s2", OP_BBE_MOVAV16C, 0, 0 },
    { "bbe_extrnx16", OP_BBE_EXTRNX16, 0, 0 }, { "bbe_extranx16", OP_BBE_EXTRANX16, 0, 0 },
    { "bbe_extrnx16c", OP_BBE_EXTRNX16C, 0, 0 },
    { "bbe_movvscf", OP_BBE_MOVVSCF, 0, 0 }, { "bbe_movscfv", OP_BBE_MOVSCFV, 0, 0 },
    { "bbe_movab1", OP_BBE_MOVAB1, 0, 0 }, { "bbe_movbrbv", OP_BBE_MOVBRBV, 0, 0 },
    { "bbe_movbvbr", OP_BBE_MOVBVBR, 0, 0 },
    { "bbe_mb", OP_BBE_MB, 0, 0 }, { "bbe_notb", OP_BBE_NOTB, 0, 0 },
    { "bbe_andb", OP_BBE_ANDB, 0, 0 }, { "bbe_andbc", OP_BBE_ANDBC, 0, 0 },
    { "bbe_orb", OP_BBE_ORB, 0, 0 }, { "bbe_orbc", OP_BBE_ORBC, 0, 0 }, { "bbe_xorb", OP_BBE_XORB, 0, 0 },
    { "bbe_joinb", OP_BBE_JOINB, 0, 0 }, { "bbe_ext0ib", OP_BBE_EXT0IB, 0, 0 },
    { "bbe_extractb", OP_BBE_EXTRACTB, 0, 0 },
    { "bbe_extrbn", OP_BBE_EXTRBN, 0, 0 }, { "bbe_extrbn_2", OP_BBE_EXTRBN_2, 0, 0 },
    { "bbe_movnx16t", OP_BBE_MOVNX16T, 0, 0 },
    { "bbe_movidxnx16t", OP_BBE_MOVIDXNX16, 1, 0 }, { "bbe_movidxnx16f", OP_BBE_MOVIDXNX16, 0, 0 },
    { "bbe_repn_4x64", OP_BBE_REPN_4X64, 0, 0 }, { "bbe_repn_4x64_s0", OP_BBE_REPN_4X64, 0, 0 },
    { "bbe_repnx16c", OP_BBE_REPNX16C, 0, 0 }, { "bbe_repnx16c_s0", OP_BBE_REPNX16C, 0, 0 },
    { "bbe_selsn_4x64", OP_BBE_SELSN_4X64, 0, 0 },
    { "bbe_selsnx16", OP_BBE_SELSNX16, 0, 0 }, { "bbe_selsnx16c", OP_BBE_SELSNX16C, 0, 0 },
    { "bbe_movvsv", OP_BBE_MOVVSV, 0, 0 }, { "bbe_movvsa32", OP_BBE_MOVVSA32, 0, 0 },
    { "bbe_movvvs", OP_BBE_MOVVVS, 0, 0 },
    { "bbe_selnx16", OP_BBE_SELNX16, 0, 0 }, { "bbe_selunx16", OP_BBE_SELUNX16, 0, 0 },
    { "bbe_selnx16i", OP_BBE_SELNX16I, 0, 0 }, { "bbe_dselnx16i", OP_BBE_DSELNX16I, 0, 0 },
    { "bbe_shflnx16i", OP_BBE_SHFLNX16I, 0, 0 },

    /* Vector FP32 (base + t/f handled dynamically in resolve_opcode!) */
    { "bbe_constn_2xf32", OP_BBE_CONSTN_2XF32, 0, 0 },
    { "bbe_absn_2xf32", OP_BBE_ABSN_2XF32, 0, 0 },
    { "bbe_negn_2xf32", OP_BBE_NEGN_2XF32, 0, 0 },
    { "bbe_conjn_2xf32", OP_BBE_CONJN_2XF32, 0, 0 },
    { "bbe_addn_2xf32", OP_BBE_ADDN_2XF32, 0, 0 },
    { "bbe_subn_2xf32", OP_BBE_SUBN_2XF32, 0, 0 },
    { "bbe_muln_2xf32", OP_BBE_MULN_2XF32, 0, 0 },
    { "bbe_mulann_2xf32", OP_BBE_MULANN_2XF32, 0, 0 },
    { "bbe_mulan_2xf32", OP_BBE_MULANN_2XF32, 0, 0 },
    { "bbe_mulsnn_2xf32", OP_BBE_MULSNN_2XF32, 0, 0 },
    { "bbe_mulsn_2xf32", OP_BBE_MULSNN_2XF32, 0, 0 },
    { "bbe_mulmn_2xf32", OP_BBE_MULMN_2XF32, 0, 0 },
    { "bbe_mulmasn_2xf32", OP_BBE_MULMASN_2XF32, 0, 0 },
    { "bbe_addsubn_2xf32", OP_BBE_ADDSUBN_2XF32, 0, 0 },
    { "bbe_floatn_2x32", OP_BBE_FLOATN_2X32, 0, 0 },
    { "bbe_ufloatn_2x32", OP_BBE_UFLOATN_2X32, 0, 0 },
    { "bbe_truncn_2xf32", OP_BBE_TRUNCN_2XF32, 0, 0 },
    { "bbe_utruncn_2xf32", OP_BBE_UTRUNCN_2XF32, 0, 0 },
    { "bbe_nexp01n_2xf32", OP_BBE_NEXP01N_2XF32, 0, 0 },
    { "bbe_div0n_2xf32", OP_BBE_DIV0N_2XF32, 0, 0 },
    { "bbe_sqrt0n_2xf32", OP_BBE_SQRT0N_2XF32, 0, 0 },
    { "bbe_recip0n_2xf32", OP_BBE_RECIP0N_2XF32, 0, 0 },
    { "bbe_rsqrt0n_2xf32", OP_BBE_RSQRT0N_2XF32, 0, 0 },
    { "bbe_mkdadjn_2xf32", OP_BBE_MKDADJN_2XF32, 0, 0 },
    { "bbe_mksadjn_2xf32", OP_BBE_MKSADJN_2XF32, 0, 0 },
    { "bbe_addexpn_2xf32", OP_BBE_ADDEXPN_2XF32, 0, 0 },
    { "bbe_addexpmn_2xf32", OP_BBE_ADDEXPMN_2XF32, 0, 0 },
    { "bbe_divnn_2xf32", OP_BBE_DIVNN_2XF32, 0, 0 },
    { "bbe_olen_2xf32", OP_BBE_VFP_CMP, FPCMP_OLE, 0 },
    { "bbe_oltn_2xf32", OP_BBE_VFP_CMP, FPCMP_OLT, 0 },
    { "bbe_oeqn_2xf32", OP_BBE_VFP_CMP, FPCMP_OEQ, 0 },
    { "bbe_oneqn_2xf32", OP_BBE_VFP_CMP, FPCMP_ONEQ, 0 },
    { "bbe_ultn_2xf32", OP_BBE_VFP_CMP, FPCMP_ULT, 0 },
    { "bbe_ulen_2xf32", OP_BBE_VFP_CMP, FPCMP_ULE, 0 },
    { "bbe_ueqn_2xf32", OP_BBE_VFP_CMP, FPCMP_UEQ, 0 },
    { "bbe_uneqn_2xf32", OP_BBE_VFP_CMP, FPCMP_UNEQ, 0 },
    { "bbe_unn_2xf32", OP_BBE_VFP_CMP, FPCMP_UN, 0 },
    { "bbe_eqnx16c", OP_BBE_EQNX16C, 0, 0 },
    { "bbe_fifloorn_2xf32", OP_BBE_FIFLOORN_2XF32, 0, 0 },
    { "bbe_minn_2xf32", OP_BBE_MINN_2XF32, 0, 0 },
    { "bbe_maxn_2xf32", OP_BBE_MAXN_2XF32, 0, 0 },
    { "bbe_minnumn_2xf32", OP_BBE_MINNUMN_2XF32, 0, 0 },
    { "bbe_maxnumn_2xf32", OP_BBE_MAXNUMN_2XF32, 0, 0 },
    { "bbe_rbmaxnumn_2xf32", OP_BBE_RBMAXNUMN_2XF32, 0, 0 },

    /* 16x16 integer SIMD */
    { "bbe_addnx16", OP_BBE_ADDNX16, 0, 0 }, { "bbe_subnx16", OP_BBE_SUBNX16, 0, 0 },
    { "bbe_andnx16", OP_BBE_ANDNX16, 0, 0 }, { "bbe_ornx16", OP_BBE_ORNX16, 0, 0 },
    { "bbe_sllinx16", OP_BBE_SLLINX16, 0, 0 }, { "bbe_srainx16", OP_BBE_SRAINX16, 0, 0 },
    { "bbe_sranx16", OP_BBE_SRANX16, 0, 0 },
    { "bbe_addsnx16f", OP_BBE_ADDSNX16F, 0, 0 }, { "bbe_subnx16f", OP_BBE_SUBNX16F, 0, 0 },
    { "bbe_eqnx16", OP_BBE_EQNX16, 0, 0 }, { "bbe_ltnx16", OP_BBE_LTNX16, 0, 0 },
    { "bbe_ltunx16", OP_BBE_LTUNX16, 0, 0 }, { "bbe_leunx16", OP_BBE_LEUNX16, 0, 0 },
    { "bbe_maxnx16", OP_BBE_MAXNX16, 0, 0 }, { "bbe_minunx16", OP_BBE_MINUNX16, 0, 0 },
    { "bbe_bmaxnx16", OP_BBE_BMAXNX16, 0, 0 }, { "bbe_bminnx16", OP_BBE_BMINNX16, 0, 0 },
    { "bbe_rbmaxnx16", OP_BBE_RBMAXNX16, 0, 0 },

    /* 16x40 accumulators */
    { "bbe_addnx40", OP_BBE_ADDNX40, 0, 0 }, { "bbe_srainx40", OP_BBE_SRAINX40, 0, 0 },
    { "bbe_mulnx16", OP_BBE_MULNX16, 0, 0 }, { "bbe_muluunx16", OP_BBE_MULUUNX16, 0, 0 },
    { "bbe_mulanx16", OP_BBE_MULANX16, 0, 0 }, { "bbe_mulanx16t", OP_BBE_MULANX16T, 0, 0 },
    { "bbe_muluuanx16", OP_BBE_MULUUANX16, 0, 0 }, { "bbe_mulusanx16", OP_BBE_MULUSANX16, 0, 0 },
    { "bbe_mulnx16c", OP_BBE_MULNX16C, 0, 0 }, { "bbe_mulnx16j", OP_BBE_MULNX16J, 0, 0 },
    { "bbe_mulanx16j", OP_BBE_MULANX16J, 0, 0 }, { "bbe_mulanx16ct", OP_BBE_MULANX16CT, 0, 0 },
    { "bbe_maginx16c", OP_BBE_MAGINX16C, 0, 0 }, { "bbe_raddnx40c", OP_BBE_RADDNX40C, 0, 0 },
    { "bbe_packlnx40", OP_BBE_PACKLNX40, 0, 0 }, { "bbe_packsnx40", OP_BBE_PACKSNX40, 0, 0 },
    { "bbe_movvwll", OP_BBE_MOVVW, 0, 0 }, { "bbe_movvwlh", OP_BBE_MOVVW, 1, 0 },
    { "bbe_movvwhl", OP_BBE_MOVVW, 2, 0 }, { "bbe_movvwhh", OP_BBE_MOVVW, 3, 0 },
    { "bbe_movw2vl", OP_BBE_MOVW2V, 0, 0 }, { "bbe_movw2vh", OP_BBE_MOVW2V, 1, 0 },
    { "bbe_mulrnx16pr", OP_BBE_MULRNX16PR, 0, 0 },
    { "bbe_mulrnx16c", OP_BBE_MULRNX16C, 0, 0 }, { "bbe_mulrnx16j", OP_BBE_MULRNX16J, 0, 0 },
    { "bbe_descrnx16", OP_BBE_DESCRNX16, 0, 0 },
    { "bbe_descrnx16c", OP_BBE_DESCRNX16C, 0, 0 }, { "bbe_descrnx8c", OP_BBE_DESCRNX16C, 0, 0 },

    /* --- NXP BBX 24-bit Radar Extensions --- */
    { "bbx_scrlu", OP_BBX_SCRLU, 0, 0 }, { "bbx_lcrlu", OP_BBX_LCRLU, 0, 0 },
    { "bbx_ldcq128nb", OP_BBX_LDCQ128NB, 0, 0 }, { "bbx_slv128_i", OP_BBX_SLV128_I, 0, 0 },
    { "bbx_strq32", OP_BBX_STRQ32, 0, 0 },
    { "bbx_movll2n", OP_BBX_MOVLL2N, 0, 0 }, { "bbx_movsl2n", OP_BBX_MOVSL2N, 0, 0 },
    { "bbx_movn2l", OP_BBX_MOVN2L, 0, 0 }, { "bbx_movl2l", OP_BBX_MOVL2L, 0, 0 },
    { "bbx_movl2lt", OP_BBX_MOVL2LT, 0, 0 }, { "bbx_movi2l", OP_BBX_MOVI2L, 0, 0 },
    { "bbx_mova2l", OP_BBX_MOVA2L, 0, 0 }, { "bbx_mova2lt", OP_BBX_MOVA2LT, 0, 0 },
    { "bbx_movl2a", OP_BBX_MOVL2A, 0, 0 }, { "bbx_mova2ww", OP_BBX_MOVA2WW, 0, 0 },
    { "bbx_movww2ww", OP_BBX_MOVWW2WW, 0, 0 },
    { "bbx_lvnx24_i", OP_BBX_LVNX24, VADDR_I, 0 }, { "bbx_lvnx24_ip", OP_BBX_LVNX24, VADDR_IP, 0 },
    { "bbx_lvnx24_x", OP_BBX_LVNX24, VADDR_X, 0 }, { "bbx_lvnx24_xp", OP_BBX_LVNX24, VADDR_XP, 0 },
    { "bbx_svnx24_i", OP_BBX_SVNX24, VADDR_I, 0 }, { "bbx_svnx24_ip", OP_BBX_SVNX24, VADDR_IP, 0 },
    { "bbx_svnx24_x", OP_BBX_SVNX24, VADDR_X, 0 },
    { "bbx_savnx24_xp", OP_BBX_SAVNX24_XP, 0, 0 },
    { "bbx_ssnx24_i", OP_BBX_SSNX24_I, 0, 0 }, { "bbx_spnx24_xp", OP_BBX_SPNX24_XP, 0, 0 },
    { "bbx_sllsnx24", OP_BBX_SLLSNX24, 0, 0 }, { "bbx_negnx24t", OP_BBX_NEGNX24T, 0, 0 },
    { "bbx_ltnx24", OP_BBX_LTNX24, 0, 0 }, { "bbx_ltenx24", OP_BBX_LTENX24, 0, 0 },
    { "bbx_maxnx24", OP_BBX_MAXNX24, 0, 0 }, { "bbx_rmaxnx24", OP_BBX_RMAXNX24, 0, 0 },
    { "bbx_swpnx24c", OP_BBX_SWPNX24C, 0, 0 }, { "bbx_shfnx24", OP_BBX_SHFNX24, 0, 0 },
    { "bbx_repnx24", OP_BBX_REPNX24, 0, 0 }, { "bbx_repnx24t", OP_BBX_REPNX24T, 0, 0 },
    { "bbx_repnx24c", OP_BBX_REPNX24C, 0, 0 },
    { "bbx_selnx24", OP_BBX_SELNX24, 0, 0 },
    { "bbx_selnx24s0", OP_BBX_SELNX24S, 0, 0 }, { "bbx_selnx24s1", OP_BBX_SELNX24S, 1, 0 },
    { "bbx_dselnx24s0", OP_BBX_DSELNX24S, 0, 0 }, { "bbx_dselnx24s1", OP_BBX_DSELNX24S, 1, 0 },
    { "bbx_fftmulnx24cpackq", OP_BBX_FFTMULNX24CPACKQ, 0, 0 },
    { "bbx_fftadd4sabnx24", OP_BBX_FFTADD4, 0, 0 }, { "bbx_fftadd4scdnx24", OP_BBX_FFTADD4, 1, 0 },
    { "bbx_lwalign_i", OP_BBX_LWALIGN_I, 0, 0 }, { "bbx_swalign_i", OP_BBX_SWALIGN_I, 0, 0 },
    { "bbx_movlww2wl", OP_BBX_MOVLWW2WL, 0, 0 }, { "bbx_movhww2wl", OP_BBX_MOVHWW2WL, 0, 0 },
    { "bbx_mov2xwl2ww", OP_BBX_MOV2XWL2WW, 0, 0 },
    { "bbx_mulanx24", OP_BBX_MULANX24, 0, 0 }, { "bbx_mulnx24c", OP_BBX_MULNX24C, 0, 0 },
    { "bbx_packvnx56", OP_BBX_PACKVNX56, 0, 0 },
    { "bbx_initopbr", OP_BBX_INITOPBR, 0, 0 },
    { "bbx_lob0nx16_i", OP_BBX_LOB0NX16_I, 0, 0 }, { "bbx_lob1nx16_i", OP_BBX_LOB1NX16_I, 0, 0 },
    { "bbx_sob0nx16_i", OP_BBX_SOB0NX16_I, 0, 0 }, { "bbx_lob0nx24_ip", OP_BBX_LOB0NX24_IP, 0, 0 },
    { "bbx_llu0nx24_i", OP_BBX_LLU0NX24_I, 0, 0 }, { "bbx_slu0nx16_i", OP_BBX_SLU0NX16_I, 0, 0 },
    { "bbx_slu0nx24_i", OP_BBX_SLU0NX24_I, 0, 0 }, { "bbx_slu0nx24_ip", OP_BBX_SLU0NX24_IP, 0, 0 },
    { "bbx_loada_i", OP_BBX_LOAD_ST_I, 0, 0 }, { "bbx_loadb_i", OP_BBX_LOAD_ST_I, 1, 0 },
    { "bbx_loadc_i", OP_BBX_LOAD_ST_I, 2, 0 }, { "bbx_loadd_i", OP_BBX_LOAD_ST_I, 3, 0 },
    { "bbx_loada_xp", OP_BBX_LOAD_ST_XP, 0, 0 }, { "bbx_loadb_xp", OP_BBX_LOAD_ST_XP, 1, 0 },
    { "bbx_loadc_xp", OP_BBX_LOAD_ST_XP, 2, 0 }, { "bbx_loadd_xp", OP_BBX_LOAD_ST_XP, 3, 0 },
    { "bbx_movl2sa", OP_BBX_MOVL2ST, 0, 0 }, { "bbx_movl2sb", OP_BBX_MOVL2ST, 1, 0 },
    { "bbx_movl2sc", OP_BBX_MOVL2ST, 2, 0 }, { "bbx_movl2sd", OP_BBX_MOVL2ST, 3, 0 },
    { "bbx_movsa2l", OP_BBX_MOVST2L, 0, 0 }, { "bbx_movsb2l", OP_BBX_MOVST2L, 1, 0 },
    { "bbx_movsc2l", OP_BBX_MOVST2L, 2, 0 }, { "bbx_movsd2l", OP_BBX_MOVST2L, 3, 0 },
    { "bbx_lds0", OP_BBX_LDS0, 0, 0 }, { "bbx_sts0", OP_BBX_STS0, 0, 0 },
    { "bbx_movi2s0", OP_BBX_MOVI2S0, 0, 0 }, { "bbx_movi2s1", OP_BBX_MOVI2S1, 0, 0 },
};

static opc_entry resolve_opcode_name(const char *name) {
    opc_entry e = { OP_UNIMPL, 0, 0 };
    if (!name)
        return e;

    /* 1. Exact table match */
    size_t nrows = sizeof(g_name_rows) / sizeof(g_name_rows[0]);
    for (size_t i = 0; i < nrows; i++) {
        if (strcmp(g_name_rows[i].name, name) == 0) {
            e.op   = g_name_rows[i].op;
            e.sub  = g_name_rows[i].sub;
            e.pred = g_name_rows[i].pred;
            return e;
        }
    }

    /* 2. Predicated vector FP32 (`*_2xf32t` / `*_2xf32f`) */
    size_t len = strlen(name);
    if (len > 8 && (name[len - 1] == 't' || name[len - 1] == 'f') &&
        strncmp(name + len - 7, "_2xf32", 6) == 0) {
        char base[64];
        if (len < sizeof(base)) {
            memcpy(base, name, len - 1);
            base[len - 1] = '\0';
            for (size_t i = 0; i < nrows; i++) {
                if (strcmp(g_name_rows[i].name, base) == 0) {
                    e.op   = g_name_rows[i].op;
                    e.sub  = g_name_rows[i].sub;
                    e.pred = (name[len - 1] == 't') ? BBE32_PRED_TRUE : BBE32_PRED_FALSE;
                    return e;
                }
            }
        }
    }

    /* 3. Dynamic special / user registers (`rsr.*`, `wsr.*`, `xsr.*`, `rur.*`, `wur.*`) */
    const char *dot = strchr(name, '.');
    if (dot) {
        size_t plen = (size_t)(dot - name);
        uint16_t sop = OP_UNIMPL;
        if (plen == 3 && (memcmp(name, "rsr", 3) == 0 || memcmp(name, "rur", 3) == 0))
            sop = OP_RSR;
        else if (plen == 3 && (memcmp(name, "wsr", 3) == 0 || memcmp(name, "wur", 3) == 0))
            sop = OP_WSR;
        else if (plen == 3 && memcmp(name, "xsr", 3) == 0)
            sop = OP_XSR;

        if (sop != OP_UNIMPL) {
            int sid = bbe32_sysreg_id_by_name(dot + 1);
            if (sid >= 0) {
                e.op  = sop;
                e.sub = (uint8_t)sid;
                return e;
            }
        }
    }

    return e;
}

static uint8_t classify_regfile(xtensa_isa isa, xtensa_regfile rf) {
    const char *sn = xtensa_regfile_shortname(isa, rf);
    if (!sn)
        return BBE32_RF_IMM;
    if (strcmp(sn, "a") == 0)    return BBE32_RF_AR;
    if (strcmp(sn, "b") == 0)    return BBE32_RF_BR;
    if (strcmp(sn, "v") == 0)    return BBE32_RF_VEC;
    if (strcmp(sn, "vb") == 0)   return BBE32_RF_VBOOL;
    if (strcmp(sn, "s") == 0)    return BBE32_RF_VSA;
    if (strcmp(sn, "u") == 0)    return BBE32_RF_VALIGN;
    if (strcmp(sn, "wv") == 0)   return BBE32_RF_WVEC;
    if (strcmp(sn, "lvec") == 0) return BBE32_RF_LVEC;
    if (strcmp(sn, "wwv") == 0)  return BBE32_RF_WWVEC;
    if (strcmp(sn, "wl") == 0)   return BBE32_RF_WALIGN;
    return BBE32_RF_IMM;
}

int bbe32_decode_init(void) {
    if (g_isa)
        return 0;
    init_sysreg_table();
    g_isa = xtensa_isa_init(0, 0);
    if (!g_isa)
        return -1;
    g_max_len = xtensa_isa_maxlength(g_isa);
    if (g_max_len < 4)
        g_max_len = 4;
    g_num_opcs = xtensa_isa_num_opcodes(g_isa);
    if (g_num_opcs > (int)BBE32_MAX_ISA_OPCODES)
        return -1;
    for (int i = 0; i < g_num_opcs; i++) {
        g_opc_map[i] = resolve_opcode_name(xtensa_opcode_name(g_isa, i));
    }
    return 0;
}

const char *bbe32_isa_opcode_name_by_id(uint16_t isa_opc) {
    if (!g_isa && bbe32_decode_init() != 0)
        return NULL;
    if ((int)isa_opc >= g_num_opcs)
        return NULL;
    return xtensa_opcode_name(g_isa, (xtensa_opcode)isa_opc);
}

int bbe32_decode_bundle(bbe32_core *c, uint32_t pc, bbe32_bundle *out) {
    if (!g_isa && bbe32_decode_init() != 0)
        return -1;

    uint8_t raw[16];
    memset(raw, 0, sizeof(raw));
    int copy_len = g_max_len <= 16 ? g_max_len : 16;
    if (bbe32_mem_read_checked(c, pc, raw, (size_t)copy_len) != 0)
        return -1;

    xtensa_insnbuf_word ibuf[16];
    xtensa_insnbuf_word sbuf[16];
    int ibuf_words = xtensa_insnbuf_size(g_isa);
    if (ibuf_words > 16)
        return -1;
    memset(ibuf, 0, (size_t)ibuf_words * sizeof(xtensa_insnbuf_word));
    memset(sbuf, 0, (size_t)ibuf_words * sizeof(xtensa_insnbuf_word));

    xtensa_insnbuf_from_chars(g_isa, ibuf, raw, copy_len);
    xtensa_format fmt = xtensa_format_decode(g_isa, ibuf);
    if (fmt == XTENSA_UNDEFINED)
        return -1;

    int size = xtensa_format_length(g_isa, fmt);
    int nslots = xtensa_format_num_slots(g_isa, fmt);
    if (size <= 0 || size > copy_len || nslots <= 0 || nslots > (int)BBE32_MAX_SLOTS)
        return -1;

    out->pc = pc;
    out->size = (uint8_t)size;
    out->nslots = (uint8_t)nslots;
    out->valid = 1;

    for (int n = 0; n < nslots; n++) {
        xtensa_format_get_slot(g_isa, fmt, n, ibuf, sbuf);
        xtensa_opcode opc = xtensa_opcode_decode(g_isa, fmt, n, sbuf);
        if (opc == XTENSA_UNDEFINED || opc < 0 || opc >= g_num_opcs)
            return -1;

        bbe32_slot *sl = &out->slots[n];
        opc_entry oe = g_opc_map[opc];
        sl->op      = oe.op;
        sl->isa_opc = (uint16_t)opc;
        sl->sub     = oe.sub;
        sl->pred    = oe.pred;
        sl->nops    = 0;

        int noperands = xtensa_opcode_num_operands(g_isa, opc);
        for (int i = 0; i < noperands; i++) {
            if (xtensa_operand_is_visible(g_isa, opc, i) == 0)
                continue;
            if (sl->nops >= BBE32_MAX_OPS)
                break;
            uint32_t oval = 0;
            (void)xtensa_operand_get_field(g_isa, opc, i, fmt, n, sbuf, &oval);
            (void)xtensa_operand_decode(g_isa, opc, i, &oval);
            uint8_t k = sl->nops++;
            if (xtensa_operand_is_register(g_isa, opc, i) == 1) {
                xtensa_regfile rf = xtensa_operand_regfile(g_isa, opc, i);
                sl->rf[k] = classify_regfile(g_isa, rf);
            } else {
                sl->rf[k] = BBE32_RF_IMM;
                if (xtensa_operand_is_PCrelative(g_isa, opc, i) == 1) {
                    (void)xtensa_operand_undo_reloc(g_isa, opc, i, &oval, pc);
                }
            }
            sl->val[k] = (int32_t)oval;
        }
    }
    return 0;
}

int bbe32_apply_slot_reloc(uint8_t *buf, size_t len, uint32_t pc,
                           int slot_num, int is_alt, uint32_t target) {
    if (!buf || len == 0 || slot_num < 0)
        return -1;
    if (!g_isa && bbe32_decode_init() != 0)
        return -1;

    uint8_t raw[16];
    memset(raw, 0, sizeof(raw));
    size_t copy_len = len < 16 ? len : 16;
    memcpy(raw, buf, copy_len);

    xtensa_insnbuf_word ibuf[16];
    xtensa_insnbuf_word sbuf[16];
    int ibuf_words = xtensa_insnbuf_size(g_isa);
    if (ibuf_words > 16)
        return -1;
    memset(ibuf, 0, (size_t)ibuf_words * sizeof(xtensa_insnbuf_word));
    memset(sbuf, 0, (size_t)ibuf_words * sizeof(xtensa_insnbuf_word));

    xtensa_insnbuf_from_chars(g_isa, ibuf, raw, (int)copy_len);
    xtensa_format fmt = xtensa_format_decode(g_isa, ibuf);
    if (fmt == XTENSA_UNDEFINED)
        return -1;
    int size = xtensa_format_length(g_isa, fmt);
    if (size <= 0 || (size_t)size > len)
        return -1;
    int nslots = xtensa_format_num_slots(g_isa, fmt);
    if (slot_num >= nslots)
        return -1;

    xtensa_format_get_slot(g_isa, fmt, slot_num, ibuf, sbuf);
    xtensa_opcode opc = xtensa_opcode_decode(g_isa, fmt, slot_num, sbuf);
    if (opc == XTENSA_UNDEFINED)
        return -1;

    const char *opname = xtensa_opcode_name(g_isa, opc);
    int noperands = xtensa_opcode_num_operands(g_isa, opc);
    int patched = 0;

    if (opname && strcmp(opname, "const16") == 0) {
        for (int i = 0; i < noperands; i++) {
            if (xtensa_operand_is_visible(g_isa, opc, i) == 1 &&
                xtensa_operand_is_register(g_isa, opc, i) == 0) {
                uint32_t val = is_alt ? ((target >> 16) & 0xFFFFu) : (target & 0xFFFFu);
                if (xtensa_operand_encode(g_isa, opc, i, &val) != 0)
                    return -1;
                if (xtensa_operand_set_field(g_isa, opc, i, fmt, slot_num, sbuf, val) != 0)
                    return -1;
                patched = 1;
                break;
            }
        }
    } else {
        for (int i = 0; i < noperands; i++) {
            if (xtensa_operand_is_visible(g_isa, opc, i) == 1 &&
                xtensa_operand_is_PCrelative(g_isa, opc, i) == 1) {
                uint32_t val = target;
                if (xtensa_operand_do_reloc(g_isa, opc, i, &val, pc) != 0)
                    return -1;
                if (xtensa_operand_encode(g_isa, opc, i, &val) != 0)
                    return -1;
                if (xtensa_operand_set_field(g_isa, opc, i, fmt, slot_num, sbuf, val) != 0)
                    return -1;
                patched = 1;
                break;
            }
        }
    }

    if (!patched)
        return -1;
    if (xtensa_format_set_slot(g_isa, fmt, slot_num, ibuf, sbuf) != 0)
        return -1;
    if (xtensa_insnbuf_to_chars(g_isa, ibuf, buf, size) != size)
        return -1;
    return 0;
}
