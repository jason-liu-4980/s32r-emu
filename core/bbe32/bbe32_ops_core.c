/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Core Xtensa LX integer ALU, shifts/SAR, mul/div, BR booleans, loads/stores,
 * windowed ABI calls/returns, conditional branches, zero-overhead loops,
 * traps, and special/user register execution.
 */

#include "bbe32_priv.h"

#include <limits.h>

static int32_t trunc_div_s32(int32_t a, int32_t b) {
    if (b == 0)
        return 0;
    if (a == INT32_MIN && b == -1)
        return INT32_MIN;
    return a / b;
}

static int32_t trunc_rem_s32(int32_t a, int32_t b) {
    if (b == 0)
        return 0;
    if (a == INT32_MIN && b == -1)
        return 0;
    return a % b;
}

int bbe32_exec_core(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx) {
    const int32_t *v = s->val;
    uint32_t fallthrough = b->pc + b->size;

    switch (s->op) {
    case OP_NOP:
        return 0;

    /* --- Moves & constants --- */
    case OP_MOV:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVI:
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)v[1]);
        return 0;
    case OP_CONST16: {
        uint8_t rd = (uint8_t)v[0];
        uint32_t prev = bbe32_get_a_fast(c, rd);
        tx_set_a(tx, rd, (prev << 16) | ((uint32_t)v[1] & 0xFFFFu));
        return 0;
    }

    /* --- Conditional moves --- */
    case OP_MOVEQZ:
        if (bbe32_get_a_fast(c, (unsigned)v[2]) == 0u)
            tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVNEZ:
        if (bbe32_get_a_fast(c, (unsigned)v[2]) != 0u)
            tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVLTZ:
        if ((int32_t)bbe32_get_a_fast(c, (unsigned)v[2]) < 0)
            tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVGEZ:
        if ((int32_t)bbe32_get_a_fast(c, (unsigned)v[2]) >= 0)
            tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVT:
        if ((c->br >> (v[2] & 15)) & 1u)
            tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVF:
        if (((c->br >> (v[2] & 15)) & 1u) == 0u)
            tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;

    /* --- Integer ALU --- */
    case OP_ADD:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) + bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_ADDI:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2]);
        return 0;
    case OP_SUB:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) - bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_ADDX:
        tx_set_a(tx, (uint8_t)v[0], (bbe32_get_a_fast(c, (unsigned)v[1]) << s->sub) + bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_SUBX:
        tx_set_a(tx, (uint8_t)v[0], (bbe32_get_a_fast(c, (unsigned)v[1]) << s->sub) - bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_NEG:
        tx_set_a(tx, (uint8_t)v[0], 0u - bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_ABS: {
        int32_t x = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        uint32_t res = (x == INT32_MIN) ? 0x80000000u : (uint32_t)(x < 0 ? -x : x);
        tx_set_a(tx, (uint8_t)v[0], res);
        return 0;
    }
    case OP_MIN: {
        int32_t a = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int32_t d = (int32_t)bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(a < d ? a : d));
        return 0;
    }
    case OP_MAX: {
        int32_t a = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int32_t d = (int32_t)bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(a > d ? a : d));
        return 0;
    }
    case OP_MINU: {
        uint32_t a = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint32_t d = bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], a < d ? a : d);
        return 0;
    }
    case OP_MAXU: {
        uint32_t a = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint32_t d = bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], a > d ? a : d);
        return 0;
    }
    case OP_CLAMPS: {
        int32_t x = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int bits = v[2];
        int32_t hi = (1 << (bits - 1)) - 1;
        int32_t lo = -(1 << (bits - 1));
        if (x > hi) x = hi;
        if (x < lo) x = lo;
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)x);
        return 0;
    }
    case OP_SEXT: {
        uint32_t x = bbe32_get_a_fast(c, (unsigned)v[1]);
        int bit = v[2];
        uint32_t mask = (1u << (bit + 1)) - 1u;
        uint32_t val = x & mask;
        if (val & (1u << bit))
            val |= ~mask;
        tx_set_a(tx, (uint8_t)v[0], val);
        return 0;
    }
    case OP_SALT: {
        int32_t a = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int32_t d = (int32_t)bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], a < d ? 1u : 0u);
        return 0;
    }
    case OP_SALTU: {
        uint32_t a = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint32_t d = bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], a < d ? 1u : 0u);
        return 0;
    }

    /* --- Logical & bit ops --- */
    case OP_AND:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) & bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_OR:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) | bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_XOR:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) ^ bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    case OP_EXTUI: {
        uint32_t x = bbe32_get_a_fast(c, (unsigned)v[1]);
        int sh = v[2] & 31;
        int w  = v[3];
        uint32_t mask = (w >= 32) ? 0xFFFFFFFFu : ((1u << w) - 1u);
        tx_set_a(tx, (uint8_t)v[0], (x >> sh) & mask);
        return 0;
    }
    case OP_NSA: {
        uint32_t x = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint32_t cnt = 31u;
        if (x != 0u && x != 0xFFFFFFFFu) {
            uint32_t sign = x >> 31;
            cnt = 0;
            for (int bit = 30; bit >= 0; bit--) {
                if (((x >> bit) & 1u) == sign)
                    cnt++;
                else
                    break;
            }
        }
        tx_set_a(tx, (uint8_t)v[0], cnt);
        return 0;
    }
    case OP_NSAU: {
        uint32_t x = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint32_t cnt = (x == 0u) ? 32u : (uint32_t)__builtin_clz(x);
        tx_set_a(tx, (uint8_t)v[0], cnt);
        return 0;
    }

    /* --- Shifts & SAR --- */
    case OP_SLLI:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) << (v[2] & 31));
        return 0;
    case OP_SRLI:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]) >> (v[2] & 31));
        return 0;
    case OP_SRAI:
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)((int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) >> (v[2] & 31)));
        return 0;
    case OP_SSL:
        tx->h.misc_mask |= 0x08u;
        tx->new_sar = (32u - (bbe32_get_a_fast(c, (unsigned)v[0]) & 31u)) & 0x3Fu;
        return 0;
    case OP_SSR:
        tx->h.misc_mask |= 0x08u;
        tx->new_sar = bbe32_get_a_fast(c, (unsigned)v[0]) & 31u;
        return 0;
    case OP_SSAI:
        tx->h.misc_mask |= 0x08u;
        tx->new_sar = (uint32_t)v[0] & 31u;
        return 0;
    case OP_SSA8L:
        tx->h.misc_mask |= 0x08u;
        tx->new_sar = (bbe32_get_a_fast(c, (unsigned)v[0]) & 3u) * 8u;
        return 0;
    case OP_SSA8B:
        tx->h.misc_mask |= 0x08u;
        tx->new_sar = 32u - (bbe32_get_a_fast(c, (unsigned)v[0]) & 3u) * 8u;
        return 0;
    case OP_SLL: {
        int sh = 32 - (int)c->sar;
        uint32_t res = (sh < 0 || sh >= 32) ? 0u : (bbe32_get_a_fast(c, (unsigned)v[1]) << sh);
        tx_set_a(tx, (uint8_t)v[0], res);
        return 0;
    }
    case OP_SRL: {
        uint32_t sh = c->sar;
        uint32_t res = (sh >= 32u) ? 0u : (bbe32_get_a_fast(c, (unsigned)v[1]) >> sh);
        tx_set_a(tx, (uint8_t)v[0], res);
        return 0;
    }
    case OP_SRA: {
        uint32_t sh = c->sar < 31u ? c->sar : 31u;
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)((int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) >> sh));
        return 0;
    }
    case OP_SRC: {
        uint64_t hi = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint64_t lo = bbe32_get_a_fast(c, (unsigned)v[2]);
        uint64_t comb = (hi << 32) | lo;
        uint32_t sh = c->sar & 0x3Fu;
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(comb >> sh));
        return 0;
    }

    /* --- Integer Mul & Div --- */
    case OP_MULL: {
        int32_t a = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int32_t d = (int32_t)bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)((int64_t)a * (int64_t)d));
        return 0;
    }
    case OP_MULSH: {
        int64_t a = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int64_t d = (int32_t)bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)((uint64_t)(a * d) >> 32));
        return 0;
    }
    case OP_MULUH: {
        uint64_t a = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint64_t d = bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)((a * d) >> 32));
        return 0;
    }
    case OP_MUL16S: {
        int32_t a = (int16_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        int32_t d = (int16_t)bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(a * d));
        return 0;
    }
    case OP_MUL16U: {
        uint32_t a = bbe32_get_a_fast(c, (unsigned)v[1]) & 0xFFFFu;
        uint32_t d = bbe32_get_a_fast(c, (unsigned)v[2]) & 0xFFFFu;
        tx_set_a(tx, (uint8_t)v[0], a * d);
        return 0;
    }
    case OP_QUOS:
        tx_set_a(tx, (uint8_t)v[0],
                 (uint32_t)trunc_div_s32((int32_t)bbe32_get_a_fast(c, (unsigned)v[1]),
                                         (int32_t)bbe32_get_a_fast(c, (unsigned)v[2])));
        return 0;
    case OP_QUOU: {
        uint32_t d = bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], d ? (bbe32_get_a_fast(c, (unsigned)v[1]) / d) : 0u);
        return 0;
    }
    case OP_REMS:
        tx_set_a(tx, (uint8_t)v[0],
                 (uint32_t)trunc_rem_s32((int32_t)bbe32_get_a_fast(c, (unsigned)v[1]),
                                         (int32_t)bbe32_get_a_fast(c, (unsigned)v[2])));
        return 0;
    case OP_REMU: {
        uint32_t d = bbe32_get_a_fast(c, (unsigned)v[2]);
        tx_set_a(tx, (uint8_t)v[0], d ? (bbe32_get_a_fast(c, (unsigned)v[1]) % d) : 0u);
        return 0;
    }

    /* --- Scalar Boolean (BR) --- */
    case OP_ANDB:
        tx_set_br_bit(tx, (uint8_t)v[0], ((c->br >> (v[1] & 15)) & 1u) & ((c->br >> (v[2] & 15)) & 1u));
        return 0;
    case OP_ANDBC:
        tx_set_br_bit(tx, (uint8_t)v[0], ((c->br >> (v[1] & 15)) & 1u) & (1u - ((c->br >> (v[2] & 15)) & 1u)));
        return 0;
    case OP_ORB:
        tx_set_br_bit(tx, (uint8_t)v[0], ((c->br >> (v[1] & 15)) & 1u) | ((c->br >> (v[2] & 15)) & 1u));
        return 0;
    case OP_ORBC:
        tx_set_br_bit(tx, (uint8_t)v[0], ((c->br >> (v[1] & 15)) & 1u) | (1u - ((c->br >> (v[2] & 15)) & 1u)));
        return 0;
    case OP_XORB:
        tx_set_br_bit(tx, (uint8_t)v[0], ((c->br >> (v[1] & 15)) & 1u) ^ ((c->br >> (v[2] & 15)) & 1u));
        return 0;
    case OP_ANY_ALL: {
        uint32_t w = s->sub & 0xFu;
        int is_all = (s->sub >> 4) & 1;
        uint32_t mask = (1u << w) - 1u;
        uint32_t bits = (c->br >> (v[1] & 15)) & mask;
        tx_set_br_bit(tx, (uint8_t)v[0], is_all ? (bits == mask) : (bits != 0u));
        return 0;
    }

    /* --- Memory Loads & Stores --- */
    case OP_L8UI: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp;
        if (bbe32_mem_read_checked(c, addr, &tmp, 1) != 0) return -1;
        tx_set_a(tx, (uint8_t)v[0], tmp);
        return 0;
    }
    case OP_L16UI: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[2];
        if (bbe32_mem_read_checked(c, addr, tmp, 2) != 0) return -1;
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le16(tmp));
        return 0;
    }
    case OP_L16SI: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[2];
        if (bbe32_mem_read_checked(c, addr, tmp, 2) != 0) return -1;
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(int32_t)(int16_t)bbe32_rd_le16(tmp));
        return 0;
    }
    case OP_L32I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[4];
        if (bbe32_mem_read_checked(c, addr, tmp, 4) != 0) return -1;
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le32(tmp));
        return 0;
    }
    case OP_L32EX: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint8_t tmp[4];
        if (bbe32_mem_read_checked(c, addr, tmp, 4) != 0) return -1;
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le32(tmp));
        return 0;
    }
    case OP_L32R: {
        uint32_t addr = (uint32_t)v[1];
        uint8_t tmp[4];
        if (bbe32_mem_read_checked(c, addr, tmp, 4) != 0) return -1;
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le32(tmp));
        return 0;
    }
    case OP_S8I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp = (uint8_t)(bbe32_get_a_fast(c, (unsigned)v[0]) & 0xFFu);
        tx_write_mem(tx, addr, &tmp, 1);
        return 0;
    }
    case OP_S16I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[2];
        bbe32_wr_le16(tmp, (uint16_t)(bbe32_get_a_fast(c, (unsigned)v[0]) & 0xFFFFu));
        tx_write_mem(tx, addr, tmp, 2);
        return 0;
    }
    case OP_S32I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[4];
        bbe32_wr_le32(tmp, bbe32_get_a_fast(c, (unsigned)v[0]));
        tx_write_mem(tx, addr, tmp, 4);
        return 0;
    }
    case OP_GETEX:
        tx_set_a(tx, (uint8_t)v[0], 1u);
        return 0;

    /* --- Jumps, Calls & Windowed ABI --- */
    case OP_J:
        tx_jump(tx, (uint32_t)v[0]);
        return 0;
    case OP_JX:
        tx_jump(tx, bbe32_get_a_fast(c, (unsigned)v[0]));
        return 0;
    case OP_CALL:
    case OP_CALLX: {
        uint8_t inc = s->sub;
        uint32_t target = (s->op == OP_CALLX) ? bbe32_get_a_fast(c, (unsigned)v[0]) : (uint32_t)v[0];
        uint32_t ret_addr = (fallthrough & 0x3FFFFFFFu) | ((uint32_t)inc << 30);
        tx_set_a(tx, (uint8_t)(inc * 4u), ret_addr);
        if (inc > 0) {
            tx->h.has_callinc = 1;
            tx->h.callinc_val = inc;
        }
        tx_jump(tx, target);
        return 0;
    }
    case OP_ENTRY: {
        uint8_t sp_reg = (uint8_t)v[0];
        uint32_t framesize = (uint32_t)v[1];
        uint32_t inc = (c->ps >> 16) & 0x3u;
        uint32_t new_sp = bbe32_get_a_fast(c, sp_reg) - framesize;
        tx_set_a_phys(tx, (c->windowbase + inc) * 4u + sp_reg, new_sp);
        tx->h.windowbase_delta = (int8_t)inc;
        return 0;
    }
    case OP_RET:
        tx_jump(tx, bbe32_get_a_fast(c, 0));
        return 0;
    case OP_RETW: {
        uint32_t a0 = bbe32_get_a_fast(c, 0);
        uint32_t inc = (a0 >> 30) & 0x3u;
        uint32_t target = (b->pc & 0xC0000000u) | (a0 & 0x3FFFFFFFu);
        tx->h.windowbase_delta = -(int8_t)inc;
        tx_jump(tx, target);
        return 0;
    }
    case OP_ROTW:
        tx->h.windowbase_delta = (int8_t)v[0];
        return 0;

    /* --- Conditional Branches --- */
    case OP_BRANCH: {
        int taken = 0;
        uint32_t target = (uint32_t)v[s->nops - 1];
        switch (s->sub) {
        case BR_EQZ:  taken = bbe32_get_a_fast(c, (unsigned)v[0]) == 0u; break;
        case BR_NEZ:  taken = bbe32_get_a_fast(c, (unsigned)v[0]) != 0u; break;
        case BR_GEZ:  taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) >= 0; break;
        case BR_LTZ:  taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) < 0; break;
        case BR_EQ:   taken = bbe32_get_a_fast(c, (unsigned)v[0]) == bbe32_get_a_fast(c, (unsigned)v[1]); break;
        case BR_NE:   taken = bbe32_get_a_fast(c, (unsigned)v[0]) != bbe32_get_a_fast(c, (unsigned)v[1]); break;
        case BR_GE:   taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) >= (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]); break;
        case BR_LT:   taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) <  (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]); break;
        case BR_GEU:  taken = bbe32_get_a_fast(c, (unsigned)v[0]) >= bbe32_get_a_fast(c, (unsigned)v[1]); break;
        case BR_LTU:  taken = bbe32_get_a_fast(c, (unsigned)v[0]) <  bbe32_get_a_fast(c, (unsigned)v[1]); break;
        case BR_EQI:  taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) == v[1]; break;
        case BR_NEI:  taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) != v[1]; break;
        case BR_GEI:  taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) >= v[1]; break;
        case BR_LTI:  taken = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]) <  v[1]; break;
        case BR_GEUI: taken = bbe32_get_a_fast(c, (unsigned)v[0]) >= (uint32_t)v[1]; break;
        case BR_LTUI: taken = bbe32_get_a_fast(c, (unsigned)v[0]) <  (uint32_t)v[1]; break;
        case BR_ALL:  taken = (~bbe32_get_a_fast(c, (unsigned)v[0]) & bbe32_get_a_fast(c, (unsigned)v[1])) == 0u; break;
        case BR_NALL: taken = (~bbe32_get_a_fast(c, (unsigned)v[0]) & bbe32_get_a_fast(c, (unsigned)v[1])) != 0u; break;
        case BR_ANY:  taken = (bbe32_get_a_fast(c, (unsigned)v[0]) & bbe32_get_a_fast(c, (unsigned)v[1])) != 0u; break;
        case BR_NONE: taken = (bbe32_get_a_fast(c, (unsigned)v[0]) & bbe32_get_a_fast(c, (unsigned)v[1])) == 0u; break;
        case BR_BBC:  taken = ((bbe32_get_a_fast(c, (unsigned)v[0]) >> (bbe32_get_a_fast(c, (unsigned)v[1]) & 31u)) & 1u) == 0u; break;
        case BR_BBS:  taken = ((bbe32_get_a_fast(c, (unsigned)v[0]) >> (bbe32_get_a_fast(c, (unsigned)v[1]) & 31u)) & 1u) == 1u; break;
        case BR_BBCI: taken = ((bbe32_get_a_fast(c, (unsigned)v[0]) >> (v[1] & 31)) & 1u) == 0u; break;
        case BR_BBSI: taken = ((bbe32_get_a_fast(c, (unsigned)v[0]) >> (v[1] & 31)) & 1u) == 1u; break;
        case BR_BT:   taken = ((c->br >> (v[0] & 15)) & 1u) == 1u; break;
        case BR_BF:   taken = ((c->br >> (v[0] & 15)) & 1u) == 0u; break;
        default: return -1;
        }
        if (taken)
            tx_jump(tx, target);
        return 0;
    }

    /* --- Zero-Overhead Hardware Loops --- */
    case OP_LOOP: {
        uint32_t cnt = bbe32_get_a_fast(c, (unsigned)v[0]);
        tx->h.misc_mask |= 0x07u;
        tx->new_lbeg   = fallthrough;
        tx->new_lend   = (uint32_t)v[1];
        tx->new_lcount = cnt - 1u;
        return 0;
    }
    case OP_LOOPNEZ: {
        uint32_t cnt = bbe32_get_a_fast(c, (unsigned)v[0]);
        uint32_t target = (uint32_t)v[1];
        if (cnt == 0u) {
            tx_jump(tx, target);
        } else {
            tx->h.misc_mask |= 0x07u;
            tx->new_lbeg   = fallthrough;
            tx->new_lend   = target;
            tx->new_lcount = cnt - 1u;
        }
        return 0;
    }
    case OP_LOOPGTZ: {
        int32_t cnt = (int32_t)bbe32_get_a_fast(c, (unsigned)v[0]);
        uint32_t target = (uint32_t)v[1];
        if (cnt <= 0) {
            tx_jump(tx, target);
        } else {
            tx->h.misc_mask |= 0x07u;
            tx->new_lbeg   = fallthrough;
            tx->new_lend   = target;
            tx->new_lcount = (uint32_t)cnt - 1u;
        }
        return 0;
    }

    /* --- Interrupts, Traps, Exception Returns --- */
    case OP_RSIL:
        tx_set_a(tx, (uint8_t)v[0], c->ps);
        tx->h.misc_mask |= 0x10u;
        tx->new_ps = (c->ps & ~0xFu) | ((uint32_t)v[1] & 0xFu);
        return 0;
    case OP_TRAP:
        tx->h.trap_kind = s->sub;
        return 0;
    case OP_RFE:
        tx->h.misc_mask |= 0x10u;
        tx->new_ps = c->ps & ~0x10u;
        tx_jump(tx, c->sregs[BBE32_SR_EPC1]);
        return 0;
    case OP_RFI: {
        int lvl = v[0];
        uint32_t eps = c->ps;
        uint32_t epc = 0;
        if (lvl == 2)      { eps = c->sregs[BBE32_SR_EPS2]; epc = c->sregs[BBE32_SR_EPC2]; }
        else if (lvl == 3) { eps = c->sregs[BBE32_SR_EPS3]; epc = c->sregs[BBE32_SR_EPC3]; }
        else if (lvl == 4) { eps = c->sregs[BBE32_SR_EPS4]; epc = c->sregs[BBE32_SR_EPC4]; }
        else if (lvl == 5) { eps = c->sregs[BBE32_SR_EPS5]; epc = c->sregs[BBE32_SR_EPC5]; }
        else if (lvl == 1) { epc = c->sregs[BBE32_SR_EPC1]; }
        tx->h.misc_mask |= 0x10u;
        tx->new_ps = eps;
        tx_jump(tx, epc);
        return 0;
    }
    case OP_RFDO:
        tx_jump(tx, c->sregs[BBE32_SR_DEPC]);
        return 0;
    case OP_RFWO:
    case OP_RFWU:
        tx_jump(tx, c->sregs[BBE32_SR_EPC1]);
        return 0;

    /* --- Special & User Registers (`rsr.*`/`wsr.*`/`xsr.*`/`rur.*`/`wur.*`) --- */
    case OP_RSR:
        tx_set_a(tx, (uint8_t)v[0], bbe32_sysreg_read_id(c, s->sub));
        return 0;
    case OP_WSR:
        bbe32_sysreg_write_tx(tx, s->sub, bbe32_get_a_fast(c, (unsigned)v[0]));
        return 0;
    case OP_XSR: {
        uint8_t at = (uint8_t)v[0];
        uint32_t old = bbe32_sysreg_read_id(c, s->sub);
        bbe32_sysreg_write_tx(tx, s->sub, bbe32_get_a_fast(c, at));
        tx_set_a(tx, at, old);
        return 0;
    }

    default:
        return -1;
    }
}
