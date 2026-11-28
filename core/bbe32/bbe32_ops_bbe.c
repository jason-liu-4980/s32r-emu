/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * ConnX BBE32EP 256-bit SIMD (16x16b, 8xf32 / 4xcf32, 4x64b), 16x40b wide
 * accumulators (wv0..wv3), alignment streams (u0..u3), VSA (s0..s7), and
 * vector boolean (vb0..vb7) execution.
 */

#include "bbe32_priv.h"

#include <math.h>
#include <stdio.h>

/* ------------------------------------------------------------------------- */
/* Constant selection tables for bbe_selnx16i / bbe_dselnx16i / bbx_*s0/s1   */
/* ------------------------------------------------------------------------- */

const uint8_t bbe32_selnx16i_valid[64] = {
    [0] = 1, [1] = 1, [2] = 1, [3] = 1, [4] = 1, [5] = 1, [8] = 1,
    [11] = 1, [12] = 1, [17] = 1,
    [22] = 1, [23] = 1, [24] = 1, [25] = 1, [26] = 1,
    [29] = 1, [30] = 1,
    [32] = 1, [33] = 1, [36] = 1, [37] = 1, [38] = 1,
    [43] = 1, [44] = 1, [45] = 1, [49] = 1, [50] = 1,
};

const int8_t bbe32_selnx16i_table[64][16] = {
    [0]  = {  1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16 },
    [1]  = {  0, 2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30 },
    [2]  = {  1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31 },
    [3]  = {  0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23 },
    [4]  = {  8,24, 9,25,10,26,11,27,12,28,13,29,14,30,15,31 },
    [5]  = {  1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16 },
    [8]  = {  2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17 },
    [11] = {  0, 2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30 },
    [12] = {  1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31 },
    [17] = {  8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 },
    [22] = {  0, 1, 2, 3,16,17,18,19, 4, 5, 6, 7,20,21,22,23 },
    [23] = {  0, 1, 4, 5, 8, 9,12,13,16,17,20,21,24,25,28,29 },
    [24] = {  2, 3, 6, 7,10,11,14,15,18,19,22,23,26,27,30,31 },
    [25] = {  0, 1, 2, 3, 8, 9,10,11,16,17,18,19,24,25,26,27 },
    [26] = {  4, 5, 6, 7,12,13,14,15,20,21,22,23,28,29,30,31 },
    [29] = {  0, 0, 2, 2, 4, 4, 6, 6, 8, 8,10,10,12,12,14,14 },
    [30] = {  1, 1, 3, 3, 5, 5, 7, 7, 9, 9,11,11,13,13,15,15 },
    [32] = {  0, 1,16,17, 2, 3,18,19, 4, 5,20,21, 6, 7,22,23 },
    [33] = {  8, 9,24,25,10,11,26,27,12,13,28,29,14,15,30,31 },
    [36] = {  0, 1, 2, 3, 4, 5, 6, 7,16,17,18,19,20,21,22,23 },
    [37] = {  8, 9,10,11,12,13,14,15,24,25,26,27,28,29,30,31 },
    [38] = {  4, 5, 6, 7,12,13,14,15,20,21,22,23,28,29,30,31 },
    [43] = { 14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29 },
    [44] = {  8, 9, 8, 9,10,11,10,11,12,13,12,13,14,15,14,15 },
    [45] = {  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
    [49] = {  0, 1, 2, 3, 4, 5, 6, 7,16,17,18,19,20,21,22,23 },
    [50] = {  8, 9,10,11,12,13,14,15,24,25,26,27,28,29,30,31 },
};

const int8_t bbe32_dselnx16i_hi[8][16] = {
    {  1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31 }, /* 0: DEINTERLEAVE_1 */
    {  4, 5, 6, 7,12,13,14,15,20,21,22,23,28,29,30,31 }, /* 1: DEINTERLEAVE_4 */
    {  8, 9,10,11,12,13,14,15,24,25,26,27,28,29,30,31 }, /* 2: DEINTERLEAVE_8 */
    {  2, 3, 6, 7,10,11,14,15,18,19,22,23,26,27,30,31 }, /* 3: DEINTERLEAVE_2 */
    {  8,24, 9,25,10,26,11,27,12,28,13,29,14,30,15,31 }, /* 4: INTERLEAVE_1 */
    {  8, 9,24,25,10,11,26,27,12,13,28,29,14,15,30,31 }, /* 5: INTERLEAVE_2 */
    {  8, 9,10,11,24,25,26,27,12,13,14,15,28,29,30,31 }, /* 6: INTERLEAVE_4 */
    {  8, 9,10,11,12,13,14,15,24,25,26,27,28,29,30,31 }, /* 7: INTERLEAVE_8 */
};

const int8_t bbe32_dselnx16i_lo[8][16] = {
    {  0, 2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30 }, /* 0: DEINTERLEAVE_1 */
    {  0, 1, 2, 3, 8, 9,10,11,16,17,18,19,24,25,26,27 }, /* 1: DEINTERLEAVE_4 */
    {  0, 1, 2, 3, 4, 5, 6, 7,16,17,18,19,20,21,22,23 }, /* 2: DEINTERLEAVE_8 */
    {  0, 1, 4, 5, 8, 9,12,13,16,17,20,21,24,25,28,29 }, /* 3: DEINTERLEAVE_2 */
    {  0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23 }, /* 4: INTERLEAVE_1 */
    {  0, 1,16,17, 2, 3,18,19, 4, 5,20,21, 6, 7,22,23 }, /* 5: INTERLEAVE_2 */
    {  0, 1, 2, 3,16,17,18,19, 4, 5, 6, 7,20,21,22,23 }, /* 6: INTERLEAVE_4 */
    {  0, 1, 2, 3, 4, 5, 6, 7,16,17,18,19,20,21,22,23 }, /* 7: INTERLEAVE_8 */
};

/* ------------------------------------------------------------------------- */
/* Vector view unpack helpers                                                */
/* ------------------------------------------------------------------------- */

static inline void get_v_u16(const bbe32_core *c, unsigned idx, uint16_t out[16]) {
    const uint8_t *p = c->v[idx & 15u];
    for (int i = 0; i < 16; i++)
        out[i] = bbe32_rd_le16(p + i * 2);
}

static inline void get_v_i16(const bbe32_core *c, unsigned idx, int16_t out[16]) {
    const uint8_t *p = c->v[idx & 15u];
    for (int i = 0; i < 16; i++)
        out[i] = (int16_t)bbe32_rd_le16(p + i * 2);
}

static inline void get_v_u32(const bbe32_core *c, unsigned idx, uint32_t out[8]) {
    const uint8_t *p = c->v[idx & 15u];
    for (int i = 0; i < 8; i++)
        out[i] = bbe32_rd_le32(p + i * 4);
}

static inline void get_v_f32(const bbe32_core *c, unsigned idx, float out[8]) {
    const uint8_t *p = c->v[idx & 15u];
    for (int i = 0; i < 8; i++)
        out[i] = bbe32_u32_to_f32(bbe32_rd_le32(p + i * 4));
}

static inline void get_v_u64(const bbe32_core *c, unsigned idx, uint64_t out[4]) {
    const uint8_t *p = c->v[idx & 15u];
    for (int i = 0; i < 4; i++)
        out[i] = bbe32_rd_le64(p + i * 8);
}

/* Write 8 x u32 lanes with optional `_2xf32t` / `_2xf32f` predication via vb_idx. */
static inline void tx_set_v_u32_pred(const bbe32_core *c, bbe32_tx *tx,
                                     uint8_t vd, const uint32_t vals[8],
                                     uint8_t pred, uint8_t vb_idx) {
    if (pred == BBE32_PRED_NONE) {
        tx_set_v_u32(tx, vd, vals);
        return;
    }
    uint32_t old[8], merged[8];
    get_v_u32(c, vd, old);
    uint16_t vb = c->vb[vb_idx & 7u];
    uint16_t want = (pred == BBE32_PRED_TRUE) ? 1u : 0u;
    for (int i = 0; i < 8; i++) {
        merged[i] = (((vb >> (2 * i)) & 1u) == want) ? vals[i] : old[i];
    }
    tx_set_v_u32(tx, vd, merged);
}

static inline void tx_set_v_f32_pred(const bbe32_core *c, bbe32_tx *tx,
                                     uint8_t vd, const float vals[8],
                                     uint8_t pred, uint8_t vb_idx) {
    uint32_t bits[8];
    for (int i = 0; i < 8; i++)
        bits[i] = bbe32_f32_to_u32(vals[i]);
    tx_set_v_u32_pred(c, tx, vd, bits, pred, vb_idx);
}

static inline uint8_t pack_vbool_n2(uint16_t vb) {
    uint8_t out = 0;
    for (int i = 0; i < 8; i++) {
        if ((vb >> (2 * i)) & 1u)
            out |= (uint8_t)(1u << i);
    }
    return out;
}

static void cplx16_mul_lanes(const int16_t a[16], const int16_t b[16], int conj, int64_t out[16]) {
    for (int k = 0; k < 8; k++) {
        int64_t ar = a[2 * k], ai = a[2 * k + 1];
        int64_t br = b[2 * k], bi = b[2 * k + 1];
        if (conj) {
            out[2 * k]     = bbe32_s40(ar * br + ai * bi);
            out[2 * k + 1] = bbe32_s40(ai * br - ar * bi);
        } else {
            out[2 * k]     = bbe32_s40(ar * br - ai * bi);
            out[2 * k + 1] = bbe32_s40(ar * bi + ai * br);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* BBE32EP slot executor                                                     */
/* ------------------------------------------------------------------------- */

int bbe32_exec_bbe(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx) {
    (void)b;
    const int32_t *v = s->val;

    switch (s->op) {
    case OP_BBE_ADDMOD16U: {
        uint32_t res = (bbe32_get_a_fast(c, (unsigned)v[1]) + bbe32_get_a_fast(c, (unsigned)v[2])) & 0xFFFFu;
        tx_set_a(tx, (uint8_t)v[0], res);
        return 0;
    }

    /* --- Vector Loads & Stores --- */
    case OP_BBE_VLOAD: {
        uint8_t mode = s->sub >> 4;
        uint8_t szc  = s->sub & 0xFu;
        size_t nbytes = (szc == VSZ_32) ? 32u : (szc == VSZ_8 ? 8u : 4u);
        uint8_t vd = (uint8_t)v[0];
        uint8_t ra = (uint8_t)v[1];
        uint32_t base = bbe32_get_a_fast(c, ra);
        uint32_t addr = base;
        if (mode == VADDR_I) {
            addr = base + (uint32_t)v[2];
        } else if (mode == VADDR_IP) {
            tx_set_a(tx, ra, base + (uint32_t)v[2]);
        } else if (mode == VADDR_X) {
            addr = base + bbe32_get_a_fast(c, (unsigned)v[2]);
        } else { /* VADDR_XP */
            tx_set_a(tx, ra, base + bbe32_get_a_fast(c, (unsigned)v[2]));
        }
        uint8_t raw[32];
        memset(raw, 0, sizeof(raw));
        if (bbe32_mem_read_checked(c, addr, raw, nbytes) != 0) return -1;
        if (nbytes == 32u || nbytes == 8u) {
            tx_set_v(tx, vd, raw);
        } else {
            tx_set_f32_bits(tx, vd, bbe32_rd_le32(raw));
        }
        return 0;
    }
    case OP_BBE_LVNX16F_I: {
        uint8_t vd = (uint8_t)v[0];
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint16_t vb = c->vb[v[3] & 7];
        uint8_t loaded[32], cur[32];
        if (bbe32_mem_read_checked(c, addr, loaded, 32) != 0) return -1;
        memcpy(cur, c->v[vd & 15u], 32);
        for (int lane = 0; lane < 16; lane++) {
            if (((vb >> lane) & 1u) == 0u) {
                cur[2 * lane]     = loaded[2 * lane];
                cur[2 * lane + 1] = loaded[2 * lane + 1];
            }
        }
        tx_set_v(tx, vd, cur);
        return 0;
    }
    case OP_BBE_VSTORE: {
        uint8_t mode = s->sub >> 4;
        uint8_t szc  = s->sub & 0xFu;
        uint8_t nbytes = (szc == VSZ_32) ? 32u : (szc == VSZ_8 ? 8u : 4u);
        uint8_t vs = (uint8_t)v[0];
        uint8_t ra = (uint8_t)v[1];
        uint32_t base = bbe32_get_a_fast(c, ra);
        uint32_t addr = base;
        if (mode == VADDR_I) {
            addr = base + (uint32_t)v[2];
        } else if (mode == VADDR_IP) {
            tx_set_a(tx, ra, base + (uint32_t)v[2]);
        } else if (mode == VADDR_X) {
            addr = base + bbe32_get_a_fast(c, (unsigned)v[2]);
        } else { /* VADDR_XP */
            tx_set_a(tx, ra, base + bbe32_get_a_fast(c, (unsigned)v[2]));
        }
        if (s->pred == BBE32_PRED_NONE) {
            tx_write_mem(tx, addr, c->v[vs & 15u], nbytes);
        } else {
            uint16_t vb = c->vb[v[3] & 7];
            uint16_t want = (s->pred == BBE32_PRED_TRUE) ? 1u : 0u;
            uint8_t cur[32];
            if (bbe32_mem_read_checked(c, addr, cur, 32) != 0) return -1;
            const uint8_t *src = c->v[vs & 15u];
            for (int lane = 0; lane < 16; lane++) {
                if (((vb >> lane) & 1u) == want) {
                    cur[2 * lane]     = src[2 * lane];
                    cur[2 * lane + 1] = src[2 * lane + 1];
                }
            }
            tx_write_mem(tx, addr, cur, 32);
        }
        return 0;
    }

    /* --- Alignment streams (u0..u3) --- */
    case OP_BBE_LALIGN_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t raw[32];
        if (bbe32_mem_read_checked(c, addr & ~31u, raw, 32) != 0) return -1;
        tx_set_u(tx, (uint8_t)v[0], raw, (uint8_t)(addr & 31u));
        return 0;
    }
    case OP_BBE_LALIGN_IP: {
        uint8_t ra = (uint8_t)v[1];
        uint32_t base = bbe32_get_a_fast(c, ra);
        uint8_t raw[32];
        if (bbe32_mem_read_checked(c, base & ~31u, raw, 32) != 0) return -1;
        tx_set_u(tx, (uint8_t)v[0], raw, (uint8_t)(base & 31u));
        tx_set_a(tx, ra, base + (uint32_t)v[2]);
        return 0;
    }
    case OP_BBE_LANX16_IP: {
        uint8_t vd = (uint8_t)v[0], ru = (uint8_t)v[1], ra = (uint8_t)v[2];
        uint32_t ptr = bbe32_get_a_fast(c, ra);
        uint32_t off = ptr & 31u;
        uint8_t hi[32], out[32];
        if (bbe32_mem_read_checked(c, (ptr & ~31u) + 32u, hi, 32) != 0) return -1;
        if (off == 0u) {
            memcpy(out, c->u[ru & 3u], 32);
        } else {
            memcpy(out, c->u[ru & 3u] + off, 32u - off);
            memcpy(out + (32u - off), hi, off);
        }
        tx_set_v(tx, vd, out);
        tx_set_u(tx, ru, hi, (uint8_t)off);
        tx_set_a(tx, ra, ptr + 32u);
        return 0;
    }
    case OP_BBE_LAVNX16_XP: {
        uint8_t vd = (uint8_t)v[0], ru = (uint8_t)v[1], ra = (uint8_t)v[2];
        uint32_t ptr = bbe32_get_a_fast(c, ra);
        uint32_t nbytes = bbe32_get_a_fast(c, (unsigned)v[3]);
        uint8_t raw[32], nextu[32];
        if (bbe32_mem_read_checked(c, ptr, raw, 32) != 0) return -1;
        if (bbe32_mem_read_checked(c, (ptr + nbytes) & ~31u, nextu, 32) != 0) return -1;
        tx_set_v(tx, vd, raw);
        tx_set_u(tx, ru, nextu, (uint8_t)((ptr + nbytes) & 31u));
        tx_set_a(tx, ra, ptr + nbytes);
        return 0;
    }
    case OP_BBE_SALIGN_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t zeros[32] = {0};
        tx_set_u(tx, (uint8_t)v[0], zeros, (uint8_t)(addr & 31u));
        return 0;
    }
    case OP_BBE_SAVNX16_XP: {
        uint8_t vs = (uint8_t)v[0], ra = (uint8_t)v[2];
        uint32_t ptr = bbe32_get_a_fast(c, ra);
        int32_t nb = (int32_t)bbe32_get_a_fast(c, (unsigned)v[3]);
        if (nb < 0) nb = 0;
        if (nb > 32) nb = 32;
        if (nb > 0)
            tx_write_mem(tx, ptr, c->v[vs & 15u], (uint8_t)nb);
        tx_set_a(tx, ra, ptr + (uint32_t)nb);
        return 0;
    }

    /* --- VBOOL loads & stores --- */
    case OP_BBE_LBN_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[2];
        if (bbe32_mem_read_checked(c, addr, tmp, 2) != 0) return -1;
        tx_set_vb(tx, (uint8_t)v[0], bbe32_rd_le16(tmp));
        return 0;
    }
    case OP_BBE_LBN_2_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t raw;
        if (bbe32_mem_read_checked(c, addr, &raw, 1) != 0) return -1;
        uint16_t mask = 0;
        for (int i = 0; i < 8; i++)
            if ((raw >> i) & 1u)
                mask |= (uint16_t)(0x3u << (2 * i));
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_LBN_4_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t raw;
        if (bbe32_mem_read_checked(c, addr, &raw, 1) != 0) return -1;
        tx_set_vb(tx, (uint8_t)v[0], raw);
        return 0;
    }
    case OP_BBE_SBN_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp[2];
        bbe32_wr_le16(tmp, c->vb[v[0] & 7]);
        tx_write_mem(tx, addr, tmp, 2);
        return 0;
    }
    case OP_BBE_SBN_IP: {
        uint8_t ra = (uint8_t)v[1];
        uint32_t addr = bbe32_get_a_fast(c, ra);
        uint8_t tmp[2];
        bbe32_wr_le16(tmp, c->vb[v[0] & 7]);
        tx_write_mem(tx, addr, tmp, 2);
        tx_set_a(tx, ra, addr + (uint32_t)v[2]);
        return 0;
    }
    case OP_BBE_SBN_2_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t tmp = pack_vbool_n2(c->vb[v[0] & 7]);
        tx_write_mem(tx, addr, &tmp, 1);
        return 0;
    }
    case OP_BBE_SBN_2_IP: {
        uint8_t ra = (uint8_t)v[1];
        uint32_t addr = bbe32_get_a_fast(c, ra);
        uint8_t tmp = pack_vbool_n2(c->vb[v[0] & 7]);
        tx_write_mem(tx, addr, &tmp, 1);
        tx_set_a(tx, ra, addr + (uint32_t)v[2]);
        return 0;
    }

    /* --- Vector Moves, Broadcasts, Extracts --- */
    case OP_BBE_MOVVV:
        tx_set_v(tx, (uint8_t)v[0], c->v[v[1] & 15]);
        return 0;
    case OP_BBE_MOVWW:
        tx_set_wv(tx, (uint8_t)v[0], c->wv[v[1] & 3]);
        return 0;
    case OP_BBE_MOVVINT16: {
        int16_t lanes[16], imm = (int16_t)v[1];
        for (int i = 0; i < 16; i++) lanes[i] = imm;
        tx_set_v_i16(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVVINT32: {
        uint32_t lanes[8], imm = (uint32_t)v[1];
        for (int i = 0; i < 8; i++) lanes[i] = imm;
        tx_set_v_u32(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVPINT16:
        tx_set_f32_bits(tx, (uint8_t)v[0], (uint32_t)v[1] & 0xFFFFu);
        return 0;
    case OP_BBE_MOVVA16: {
        uint16_t lanes[16], val = (uint16_t)(bbe32_get_a_fast(c, (unsigned)v[1]) & 0xFFFFu);
        for (int i = 0; i < 16; i++) lanes[i] = val;
        tx_set_v_u16(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVVA16C: {
        uint32_t lanes[8], val = bbe32_get_a_fast(c, (unsigned)v[1]);
        for (int i = 0; i < 8; i++) lanes[i] = val;
        tx_set_v_u32(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVWINT40: {
        int64_t lanes[16], imm = bbe32_s40((int64_t)v[1]);
        for (int i = 0; i < 16; i++) lanes[i] = imm;
        tx_set_wv(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVWA32: {
        int64_t lanes[16], val = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        for (int i = 0; i < 16; i++) lanes[i] = val;
        tx_set_wv(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVSVA64: {
        uint64_t lo = bbe32_get_a_fast(c, (unsigned)v[1]);
        uint64_t hi = bbe32_get_a_fast(c, (unsigned)v[2]);
        uint64_t q = lo | (hi << 32);
        uint64_t lanes[4] = { q, q, q, q };
        tx_set_v_u64(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBE_MOVAV16:
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(int32_t)(int16_t)bbe32_rd_le16(c->v[v[1] & 15]));
        return 0;
    case OP_BBE_MOVAVU16:
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le16(c->v[v[1] & 15]));
        return 0;
    case OP_BBE_MOVAV16C:
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le32(c->v[v[1] & 15]));
        return 0;
    case OP_BBE_EXTRNX16: {
        int lane = v[2] & 15;
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(int32_t)(int16_t)bbe32_rd_le16(c->v[v[1] & 15] + lane * 2));
        return 0;
    }
    case OP_BBE_EXTRANX16: {
        int lane = (int)(bbe32_get_a_fast(c, (unsigned)v[2]) & 15u);
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)(int32_t)(int16_t)bbe32_rd_le16(c->v[v[1] & 15] + lane * 2));
        return 0;
    }
    case OP_BBE_EXTRNX16C: {
        int lane = v[2] & 7;
        tx_set_a(tx, (uint8_t)v[0], bbe32_rd_le32(c->v[v[1] & 15] + lane * 4));
        return 0;
    }
    case OP_BBE_MOVVSCF:
        tx_set_f32_bits(tx, (uint8_t)v[0], c->scf);
        return 0;
    case OP_BBE_MOVSCFV:
        tx->h.misc_mask |= 0x20u;
        tx->new_scf = bbe32_get_f32_bits_fast(c, (unsigned)v[0]);
        return 0;

    /* --- VBOOL / BR ops --- */
    case OP_BBE_MOVAB1:
        tx_set_a(tx, (uint8_t)v[0], c->vb[v[1] & 7] & 1u);
        return 0;
    case OP_BBE_MOVBRBV:
        tx_set_br_bit(tx, (uint8_t)v[0], (uint8_t)(c->vb[v[1] & 7] & 1u));
        return 0;
    case OP_BBE_MOVBVBR:
        tx_set_vb(tx, (uint8_t)v[0], (uint16_t)((c->br >> (v[1] & 15)) & 1u));
        return 0;
    case OP_BBE_MB:
        tx_set_vb(tx, (uint8_t)v[0], c->vb[v[1] & 7]);
        return 0;
    case OP_BBE_NOTB:
        tx_set_vb(tx, (uint8_t)v[0], (uint16_t)(~c->vb[v[1] & 7]));
        return 0;
    case OP_BBE_ANDB:
        tx_set_vb(tx, (uint8_t)v[0], c->vb[v[1] & 7] & c->vb[v[2] & 7]);
        return 0;
    case OP_BBE_ANDBC:
        tx_set_vb(tx, (uint8_t)v[0], c->vb[v[1] & 7] & (uint16_t)(~c->vb[v[2] & 7]));
        return 0;
    case OP_BBE_ORB:
        tx_set_vb(tx, (uint8_t)v[0], c->vb[v[1] & 7] | c->vb[v[2] & 7]);
        return 0;
    case OP_BBE_ORBC:
        tx_set_vb(tx, (uint8_t)v[0], c->vb[v[1] & 7] | (uint16_t)(~c->vb[v[2] & 7]));
        return 0;
    case OP_BBE_XORB:
        tx_set_vb(tx, (uint8_t)v[0], c->vb[v[1] & 7] ^ c->vb[v[2] & 7]);
        return 0;
    case OP_BBE_JOINB: {
        uint16_t hi = c->vb[v[1] & 7], lo = c->vb[v[2] & 7], out = 0;
        for (int i = 0; i < 8; i++) {
            if ((lo >> (2 * i)) & 1u) out |= (uint16_t)(1u << i);
            if ((hi >> (2 * i)) & 1u) out |= (uint16_t)(1u << (8 + i));
        }
        tx_set_vb(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_EXT0IB:
        tx_set_vb(tx, (uint8_t)v[0], (uint16_t)((c->vb[v[1] & 7] >> (v[2] & 15)) & 1u));
        return 0;
    case OP_BBE_EXTRACTB: {
        uint16_t src = c->vb[v[2] & 7], hi_out = 0, lo_out = 0;
        for (int i = 0; i < 8; i++) {
            if ((src >> i) & 1u)       lo_out |= (uint16_t)(0x3u << (2 * i));
            if ((src >> (8 + i)) & 1u) hi_out |= (uint16_t)(0x3u << (2 * i));
        }
        tx_set_vb(tx, (uint8_t)v[0], hi_out);
        tx_set_vb(tx, (uint8_t)v[1], lo_out);
        return 0;
    }
    case OP_BBE_EXTRBN: {
        uint16_t h[16]; get_v_u16(c, (unsigned)v[1], h);
        int bit = v[2] & 15;
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++)
            if ((h[i] >> bit) & 1u) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_EXTRBN_2: {
        uint32_t w[8]; get_v_u32(c, (unsigned)v[1], w);
        int bit = v[2] & 31;
        uint16_t mask = 0;
        for (int i = 0; i < 8; i++)
            if ((w[i] >> bit) & 1u) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }

    /* --- Conditional select, replicate, VSA, shuffle --- */
    case OP_BBE_MOVNX16T: {
        uint16_t vt[16], vf[16], out[16];
        get_v_u16(c, (unsigned)v[1], vt);
        get_v_u16(c, (unsigned)v[2], vf);
        uint16_t vb = c->vb[v[3] & 7];
        for (int i = 0; i < 16; i++)
            out[i] = ((vb >> i) & 1u) ? vt[i] : vf[i];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MOVIDXNX16: {
        uint16_t old[16], out[16];
        get_v_u16(c, (unsigned)v[1], old);
        uint32_t base = bbe32_get_a_fast(c, (unsigned)v[2]);
        uint16_t vb = c->vb[v[3] & 7];
        uint16_t want = s->sub;
        for (int i = 0; i < 16; i++)
            out[i] = (((vb >> i) & 1u) == want) ? (uint16_t)(base + (uint32_t)i) : old[i];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_REPN_4X64: {
        uint64_t q[4]; get_v_u64(c, (unsigned)v[1], q);
        uint64_t x = q[v[2] & 3];
        uint64_t out[4] = { x, x, x, x };
        tx_set_v_u64(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_REPNX16C:
    case OP_BBE_SELSNX16C: {
        uint32_t w[8], out[8]; get_v_u32(c, (unsigned)v[1], w);
        uint32_t x = w[v[2] & 7];
        for (int i = 0; i < 8; i++) out[i] = x;
        tx_set_v_u32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SELSN_4X64: {
        uint64_t q[4]; get_v_u64(c, (unsigned)v[1], q);
        uint8_t buf[32] = {0};
        bbe32_wr_le64(buf, q[v[2] & 3]);
        tx_set_v(tx, (uint8_t)v[0], buf);
        return 0;
    }
    case OP_BBE_SELSNX16: {
        uint16_t h[16], out[16]; get_v_u16(c, (unsigned)v[1], h);
        uint16_t x = h[v[2] & 15];
        for (int i = 0; i < 16; i++) out[i] = x;
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MOVVSV: {
        uint16_t h[16]; get_v_u16(c, (unsigned)v[1], h);
        uint8_t sl[16];
        for (int i = 0; i < 16; i++) sl[i] = (uint8_t)(h[i] & 0x7Fu);
        tx_set_s(tx, (uint8_t)v[0], sl);
        return 0;
    }
    case OP_BBE_MOVVSA32: {
        uint8_t val = (uint8_t)(bbe32_get_a_fast(c, (unsigned)v[1]) & 0x7Fu);
        uint8_t sl[16];
        for (int i = 0; i < 16; i++) sl[i] = val;
        tx_set_s(tx, (uint8_t)v[0], sl);
        return 0;
    }
    case OP_BBE_MOVVVS: {
        const uint8_t *sl = c->s[v[1] & 7];
        uint16_t out[16];
        for (int i = 0; i < 16; i++) out[i] = sl[i] & 0x7Fu;
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SELNX16:
    case OP_BBE_SELUNX16: {
        uint16_t comb[32], out[16];
        get_v_u16(c, (unsigned)v[2], comb);      /* lo = 0..15 */
        get_v_u16(c, (unsigned)v[1], comb + 16); /* hi = 16..31 */
        const uint8_t *sel = c->s[v[3] & 7];
        for (int i = 0; i < 16; i++) out[i] = comb[sel[i] & 31u];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        if (s->op == OP_BBE_SELUNX16) {
            uint32_t step = bbe32_get_a_fast(c, (unsigned)v[4]);
            uint8_t nsel[16];
            for (int i = 0; i < 16; i++) nsel[i] = (uint8_t)((sel[i] + step) & 0x7Fu);
            tx_set_s(tx, (uint8_t)v[3], nsel);
        }
        return 0;
    }
    case OP_BBE_SELNX16I: {
        int imm = v[3];
        if (imm < 0 || imm >= 64 || !bbe32_selnx16i_valid[imm]) {
            c->trap_pc = c->pc;
            c->trap_kind = BBE32_TRAP_UNIMPL;
            snprintf(c->trap_info, sizeof(c->trap_info), "bbe_selnx16i unmapped imm=%d", imm);
            return -1;
        }
        uint16_t comb[32], out[16];
        get_v_u16(c, (unsigned)v[2], comb);
        get_v_u16(c, (unsigned)v[1], comb + 16);
        for (int i = 0; i < 16; i++) out[i] = comb[bbe32_selnx16i_table[imm][i]];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_DSELNX16I: {
        int imm = v[4];
        if (imm < 0 || imm >= 8) {
            c->trap_pc = c->pc;
            c->trap_kind = BBE32_TRAP_UNIMPL;
            snprintf(c->trap_info, sizeof(c->trap_info), "bbe_dselnx16i unmapped imm=%d", imm);
            return -1;
        }
        uint16_t comb[32], hi_out[16], lo_out[16];
        get_v_u16(c, (unsigned)v[3], comb);
        get_v_u16(c, (unsigned)v[2], comb + 16);
        for (int i = 0; i < 16; i++) {
            hi_out[i] = comb[bbe32_dselnx16i_hi[imm][i]];
            lo_out[i] = comb[bbe32_dselnx16i_lo[imm][i]];
        }
        tx_set_v_u16(tx, (uint8_t)v[0], hi_out);
        tx_set_v_u16(tx, (uint8_t)v[1], lo_out);
        return 0;
    }
    case OP_BBE_SHFLNX16I: {
        uint16_t h[16], out[16];
        get_v_u16(c, (unsigned)v[1], h);
        int mode = v[2];
        switch (mode) {
        case 0:
            for (int i = 0; i < 8; i++) { out[i] = h[2 * i]; out[8 + i] = h[2 * i + 1]; }
            break;
        case 1:
            for (int i = 0; i < 12; i++) out[i] = h[i + 4];
            for (int i = 0; i < 4; i++)  out[12 + i] = h[i];
            break;
        case 2:
            for (int i = 0; i < 4; i++) {
                out[2 * i] = h[4 * i]; out[2 * i + 1] = h[4 * i + 1];
                out[8 + 2 * i] = h[4 * i + 2]; out[8 + 2 * i + 1] = h[4 * i + 3];
            }
            break;
        case 3:
            for (int i = 0; i < 4; i++) {
                out[i] = h[i]; out[4 + i] = h[8 + i];
                out[8 + i] = h[4 + i]; out[12 + i] = h[12 + i];
            }
            break;
        case 4: for (int i = 0; i < 16; i++) out[i] = h[i ^ 1]; break;
        case 5: for (int i = 0; i < 16; i++) out[i] = h[i ^ 2]; break;
        case 6: for (int i = 0; i < 16; i++) out[i] = h[i ^ 4]; break;
        case 7: for (int i = 0; i < 16; i++) out[i] = h[i ^ 8]; break;
        case 20: for (int i = 0; i < 16; i++) out[i] = h[15 - i]; break;
        default:
            c->trap_pc = c->pc;
            c->trap_kind = BBE32_TRAP_UNIMPL;
            snprintf(c->trap_info, sizeof(c->trap_info), "bbe_shflnx16i unsupported mode=%d", mode);
            return -1;
        }
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }

    /* --- 256-bit Vector FP32 (8xf32 / 4xcf32, with unified predication) --- */
    case OP_BBE_CONSTN_2XF32: {
        uint32_t val = bbe32_fp_const_table[v[1] & 15], out[8];
        for (int i = 0; i < 8; i++) out[i] = val;
        tx_set_v_u32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_ABSN_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = a[i] & 0x7FFFFFFFu;
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_NEGN_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = a[i] ^ 0x80000000u;
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_CONJN_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = a[i] ^ ((i & 1) ? 0x80000000u : 0u);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_ADDN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = a[i] + d[i];
        tx_set_v_f32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_SUBN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = a[i] - d[i];
        tx_set_v_f32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MULN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = a[i] * d[i];
        tx_set_v_f32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MULANN_2XF32: {
        uint8_t rd = (uint8_t)v[0];
        float acc[8], a[8], d[8], out[8];
        get_v_f32(c, rd, acc); get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = bbe32_fmaf(a[i], d[i], acc[i]);
        tx_set_v_f32_pred(c, tx, rd, out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MULSNN_2XF32: {
        uint8_t rd = (uint8_t)v[0];
        float acc[8], a[8], d[8], out[8];
        get_v_f32(c, rd, acc); get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = bbe32_fmaf(-a[i], d[i], acc[i]);
        tx_set_v_f32_pred(c, tx, rd, out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MULMN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        int s2 = v[3], m4 = v[4];
        int sa0 = (m4 >> 1) & 1, sb0 = m4 & 1;
        int sa1 = (m4 >> 3) & 1, sb1 = (m4 >> 2) & 1;
        int neg0 = s2 & 1, neg1 = s2 & 2;
        for (int k = 0; k < 4; k++) {
            int base = 2 * k;
            float p0 = a[base + sa0] * d[base + sb0];
            float p1 = a[base + sa1] * d[base + sb1];
            out[base]     = neg0 ? -p0 : p0;
            out[base + 1] = neg1 ? -p1 : p1;
        }
        tx_set_v_f32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MULMASN_2XF32: {
        uint8_t rd = (uint8_t)v[0];
        float acc[8], a[8], d[8], out[8];
        get_v_f32(c, rd, acc); get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        int s2 = v[3], m4 = v[4];
        int sa0 = (m4 >> 1) & 1, sb0 = m4 & 1;
        int sa1 = (m4 >> 3) & 1, sb1 = (m4 >> 2) & 1;
        int neg0 = s2 & 1, neg1 = s2 & 2;
        for (int k = 0; k < 4; k++) {
            int base = 2 * k;
            float x0 = a[base + sa0], y0 = d[base + sb0];
            float x1 = a[base + sa1], y1 = d[base + sb1];
            out[base]     = bbe32_fmaf(neg0 ? -x0 : x0, y0, acc[base]);
            out[base + 1] = bbe32_fmaf(neg1 ? -x1 : x1, y1, acc[base + 1]);
        }
        tx_set_v_f32(tx, rd, out);
        return 0;
    }
    case OP_BBE_ADDSUBN_2XF32: {
        float a[8], d[8], sum[8], diff[8];
        get_v_f32(c, (unsigned)v[2], a); get_v_f32(c, (unsigned)v[3], d);
        for (int i = 0; i < 8; i++) { sum[i] = a[i] + d[i]; diff[i] = a[i] - d[i]; }
        tx_set_v_f32(tx, (uint8_t)v[0], sum);
        tx_set_v_f32(tx, (uint8_t)v[1], diff);
        return 0;
    }
    case OP_BBE_FLOATN_2X32: {
        uint32_t w[8]; float out[8]; get_v_u32(c, (unsigned)v[1], w);
        int sh = -v[2];
        for (int i = 0; i < 8; i++) out[i] = (float)ldexp((double)(int32_t)w[i], sh);
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_UFLOATN_2X32: {
        uint32_t w[8]; float out[8]; get_v_u32(c, (unsigned)v[1], w);
        int sh = -v[2];
        for (int i = 0; i < 8; i++) out[i] = (float)ldexp((double)w[i], sh);
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_TRUNCN_2XF32: {
        float a[8]; uint32_t out[8]; get_v_f32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = (uint32_t)bbe32_trunc_to_i32(a[i], v[2]);
        tx_set_v_u32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_UTRUNCN_2XF32: {
        float a[8]; uint32_t out[8]; get_v_f32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_trunc_to_u32(a[i], v[2]);
        tx_set_v_u32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_NEXP01N_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_nexp01_bits(a[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_DIV0N_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_div0_bits(a[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_SQRT0N_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_sqrt0_bits(a[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_RECIP0N_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_recip0_bits(a[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_RSQRT0N_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_rsqrt0_bits(a[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MKDADJN_2XF32: {
        uint32_t a[8], d[8], out[8];
        get_v_u32(c, (unsigned)v[0], a); get_v_u32(c, (unsigned)v[1], d);
        for (int i = 0; i < 8; i++) out[i] = bbe32_mkdadj_bits(a[i], d[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_MKSADJN_2XF32: {
        uint32_t a[8], out[8]; get_v_u32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = bbe32_mksadj_bits(a[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_ADDEXPN_2XF32: {
        uint32_t a[8], d[8], out[8];
        get_v_u32(c, (unsigned)v[0], a); get_v_u32(c, (unsigned)v[1], d);
        for (int i = 0; i < 8; i++) out[i] = bbe32_addexp_bits(a[i], d[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_ADDEXPMN_2XF32: {
        uint32_t a[8], d[8], out[8];
        get_v_u32(c, (unsigned)v[0], a); get_v_u32(c, (unsigned)v[1], d);
        for (int i = 0; i < 8; i++) out[i] = bbe32_addexpm_bits(a[i], d[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_DIVNN_2XF32: {
        uint32_t a[8], d[8], e[8], out[8];
        get_v_u32(c, (unsigned)v[0], a); get_v_u32(c, (unsigned)v[1], d); get_v_u32(c, (unsigned)v[2], e);
        for (int i = 0; i < 8; i++) out[i] = bbe32_divn_bits(a[i], d[i], e[i]);
        tx_set_v_u32_pred(c, tx, (uint8_t)v[0], out, s->pred, (uint8_t)v[s->nops - 1]);
        return 0;
    }
    case OP_BBE_VFP_CMP: {
        float a[8], d[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        uint16_t mask = 0;
        for (int i = 0; i < 8; i++) {
            int un = isnan(a[i]) || isnan(d[i]);
            int ok = 0;
            switch (s->sub) {
            case FPCMP_OEQ:  ok = !un && (a[i] == d[i]); break;
            case FPCMP_OLE:  ok = !un && (a[i] <= d[i]); break;
            case FPCMP_OLT:  ok = !un && (a[i] <  d[i]); break;
            case FPCMP_ONEQ: ok = !un && (a[i] != d[i]); break;
            case FPCMP_UN:   ok = un; break;
            case FPCMP_UEQ:  ok = un || (a[i] == d[i]); break;
            case FPCMP_ULE:  ok = un || (a[i] <= d[i]); break;
            case FPCMP_ULT:  ok = un || (a[i] <  d[i]); break;
            case FPCMP_UNEQ: ok = un || (a[i] != d[i]); break;
            default: return -1;
            }
            if (ok) mask |= (uint16_t)(0x3u << (2 * i));
        }
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_EQNX16C: {
        uint32_t a[8], d[8];
        get_v_u32(c, (unsigned)v[1], a); get_v_u32(c, (unsigned)v[2], d);
        uint16_t mask = 0;
        for (int i = 0; i < 8; i++)
            if (a[i] == d[i]) mask |= (uint16_t)(0x3u << (2 * i));
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_FIFLOORN_2XF32: {
        float a[8], out[8]; get_v_f32(c, (unsigned)v[1], a);
        for (int i = 0; i < 8; i++) out[i] = (isnan(a[i]) || isinf(a[i])) ? a[i] : floorf(a[i]);
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MINN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = (a[i] < d[i]) ? a[i] : d[i];
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MAXN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) out[i] = (a[i] > d[i]) ? a[i] : d[i];
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MINNUMN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) {
            if (isnan(a[i]))      out[i] = d[i];
            else if (isnan(d[i])) out[i] = a[i];
            else                  out[i] = (a[i] < d[i]) ? a[i] : d[i];
        }
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MAXNUMN_2XF32: {
        float a[8], d[8], out[8];
        get_v_f32(c, (unsigned)v[1], a); get_v_f32(c, (unsigned)v[2], d);
        for (int i = 0; i < 8; i++) {
            if (isnan(a[i]))      out[i] = d[i];
            else if (isnan(d[i])) out[i] = a[i];
            else                  out[i] = (a[i] > d[i]) ? a[i] : d[i];
        }
        tx_set_v_f32(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_RBMAXNUMN_2XF32: {
        float vals[8], out[8];
        get_v_f32(c, (unsigned)v[2], vals);
        int have = 0;
        float best = bbe32_u32_to_f32(0x7FC00000u);
        for (int i = 0; i < 8; i++) {
            if (!isnan(vals[i]) && (!have || vals[i] > best)) {
                best = vals[i];
                have = 1;
            }
        }
        uint16_t mask = 0;
        for (int i = 0; i < 8; i++) {
            if (have && vals[i] == best)
                mask |= (uint16_t)(0x3u << (2 * i));
            out[i] = best;
        }
        tx_set_vb(tx, (uint8_t)v[0], mask);
        tx_set_v_f32(tx, (uint8_t)v[1], out);
        return 0;
    }

    /* --- 16 x 16-bit Integer Vector ALU, Compare, Min/Max, Shifts --- */
    case OP_BBE_ADDNX16: {
        int16_t a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        for (int i = 0; i < 16; i++) out[i] = (int16_t)(a[i] + d[i]);
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SUBNX16: {
        int16_t a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        for (int i = 0; i < 16; i++) out[i] = (int16_t)(a[i] - d[i]);
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_ANDNX16: {
        uint16_t a[16], d[16], out[16];
        get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        for (int i = 0; i < 16; i++) out[i] = a[i] & d[i];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_ORNX16: {
        uint16_t a[16], d[16], out[16];
        get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        for (int i = 0; i < 16; i++) out[i] = a[i] | d[i];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SLLINX16: {
        uint16_t a[16], out[16]; get_v_u16(c, (unsigned)v[1], a);
        int sh = v[2];
        for (int i = 0; i < 16; i++) out[i] = (sh >= 16) ? 0u : (uint16_t)(a[i] << sh);
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SRAINX16: {
        int16_t a[16], out[16]; get_v_i16(c, (unsigned)v[1], a);
        int sh = v[2] > 15 ? 15 : v[2];
        for (int i = 0; i < 16; i++) out[i] = (int16_t)(a[i] >> sh);
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SRANX16: {
        int16_t a[16], out[16]; get_v_i16(c, (unsigned)v[1], a);
        const uint8_t *shs = c->s[v[2] & 7];
        for (int i = 0; i < 16; i++) {
            int sh = shs[i] & 31;
            if (sh > 15) sh = 15;
            out[i] = (int16_t)(a[i] >> sh);
        }
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_ADDSNX16F: {
        int16_t old[16], a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[0], old); get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        uint16_t vb = c->vb[v[3] & 7];
        for (int i = 0; i < 16; i++)
            out[i] = (((vb >> i) & 1u) == 0u) ? bbe32_sat16((int64_t)a[i] + (int64_t)d[i]) : old[i];
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SUBNX16F: {
        int16_t old[16], a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[0], old); get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        uint16_t vb = c->vb[v[3] & 7];
        for (int i = 0; i < 16; i++)
            out[i] = (((vb >> i) & 1u) == 0u) ? (int16_t)(a[i] - d[i]) : old[i];
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_EQNX16: {
        uint16_t a[16], d[16]; get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) if (a[i] == d[i]) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_LTNX16: {
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) if (a[i] < d[i]) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_LTUNX16: {
        uint16_t a[16], d[16]; get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) if (a[i] < d[i]) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_LEUNX16: {
        uint16_t a[16], d[16]; get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) if (a[i] <= d[i]) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBE_MAXNX16: {
        int16_t a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        for (int i = 0; i < 16; i++) out[i] = a[i] >= d[i] ? a[i] : d[i];
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MINUNX16: {
        uint16_t a[16], d[16], out[16];
        get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        for (int i = 0; i < 16; i++) out[i] = a[i] <= d[i] ? a[i] : d[i];
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_BMAXNX16: {
        int16_t a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[2], a); get_v_i16(c, (unsigned)v[3], d);
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) {
            if (d[i] > a[i]) { out[i] = d[i]; mask |= (uint16_t)(1u << i); }
            else             { out[i] = a[i]; }
        }
        tx_set_vb(tx, (uint8_t)v[0], mask);
        tx_set_v_i16(tx, (uint8_t)v[1], out);
        return 0;
    }
    case OP_BBE_BMINNX16: {
        int16_t a[16], d[16], out[16];
        get_v_i16(c, (unsigned)v[2], a); get_v_i16(c, (unsigned)v[3], d);
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) {
            if (d[i] < a[i]) { out[i] = d[i]; mask |= (uint16_t)(1u << i); }
            else             { out[i] = a[i]; }
        }
        tx_set_vb(tx, (uint8_t)v[0], mask);
        tx_set_v_i16(tx, (uint8_t)v[1], out);
        return 0;
    }
    case OP_BBE_RBMAXNX16: {
        int16_t vals[16], out[16]; get_v_i16(c, (unsigned)v[2], vals);
        int16_t best = vals[0];
        for (int i = 1; i < 16; i++) if (vals[i] > best) best = vals[i];
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) {
            if (vals[i] == best) mask |= (uint16_t)(1u << i);
            out[i] = best;
        }
        tx_set_vb(tx, (uint8_t)v[0], mask);
        tx_set_v_i16(tx, (uint8_t)v[1], out);
        return 0;
    }

    /* --- 16 x 40-bit Wide Accumulators (wv0..wv3) --- */
    case OP_BBE_ADDNX40: {
        const int64_t *a = c->wv[v[1] & 3], *d = c->wv[v[2] & 3];
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40(a[i] + d[i]);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_SRAINX40: {
        const int64_t *a = c->wv[v[1] & 3];
        int sh = v[2] & 63;
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40(a[i] >> sh);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MULNX16: {
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40((int64_t)a[i] * (int64_t)d[i]);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MULUUNX16: {
        uint16_t a[16], d[16]; get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40((int64_t)a[i] * (int64_t)d[i]);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MULANX16: {
        uint8_t rw = (uint8_t)v[0];
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40(c->wv[rw & 3u][i] + (int64_t)a[i] * (int64_t)d[i]);
        tx_set_wv(tx, rw, out);
        return 0;
    }
    case OP_BBE_MULANX16T: {
        uint8_t rw = (uint8_t)v[0];
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        uint16_t vb = c->vb[v[3] & 7];
        int64_t out[16];
        for (int i = 0; i < 16; i++)
            out[i] = ((vb >> i) & 1u) ? bbe32_s40(c->wv[rw & 3u][i] + (int64_t)a[i] * (int64_t)d[i]) : c->wv[rw & 3u][i];
        tx_set_wv(tx, rw, out);
        return 0;
    }
    case OP_BBE_MULUUANX16: {
        uint8_t rw = (uint8_t)v[0];
        uint16_t a[16], d[16]; get_v_u16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40(c->wv[rw & 3u][i] + (int64_t)a[i] * (int64_t)d[i]);
        tx_set_wv(tx, rw, out);
        return 0;
    }
    case OP_BBE_MULUSANX16: {
        uint8_t rw = (uint8_t)v[0];
        uint16_t a[16]; int16_t d[16];
        get_v_u16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40(c->wv[rw & 3u][i] + (int64_t)a[i] * (int64_t)d[i]);
        tx_set_wv(tx, rw, out);
        return 0;
    }
    case OP_BBE_MULNX16C: {
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        int64_t out[16]; cplx16_mul_lanes(a, d, 0, out);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MULNX16J: {
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        int64_t out[16]; cplx16_mul_lanes(a, d, 1, out);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MULANX16J: {
        uint8_t rw = (uint8_t)v[0];
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        int64_t prod[16], out[16]; cplx16_mul_lanes(a, d, 1, prod);
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40(c->wv[rw & 3u][i] + prod[i]);
        tx_set_wv(tx, rw, out);
        return 0;
    }
    case OP_BBE_MULANX16CT: {
        uint8_t rw = (uint8_t)v[0];
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        uint16_t vb = c->vb[v[3] & 7];
        int64_t prod[16], out[16]; cplx16_mul_lanes(a, d, 0, prod);
        memcpy(out, c->wv[rw & 3u], sizeof(out));
        for (int k = 0; k < 8; k++) {
            if ((vb >> k) & 1u) {
                out[2 * k]     = bbe32_s40(out[2 * k] + prod[2 * k]);
                out[2 * k + 1] = bbe32_s40(out[2 * k + 1] + prod[2 * k + 1]);
            }
        }
        tx_set_wv(tx, rw, out);
        return 0;
    }
    case OP_BBE_MAGINX16C: {
        int16_t hi[16], lo[16]; get_v_i16(c, (unsigned)v[1], hi); get_v_i16(c, (unsigned)v[2], lo);
        int64_t out[16];
        for (int k = 0; k < 8; k++) {
            out[2 * k]     = bbe32_s40((int64_t)lo[2 * k] * lo[2 * k] + (int64_t)lo[2 * k + 1] * lo[2 * k + 1]);
            out[2 * k + 1] = bbe32_s40((int64_t)hi[2 * k] * hi[2 * k] + (int64_t)hi[2 * k + 1] * hi[2 * k + 1]);
        }
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_RADDNX40C: {
        const int64_t *src = c->wv[v[1] & 3];
        int64_t s_re = 0, s_im = 0;
        for (int k = 0; k < 8; k++) { s_re += src[2 * k]; s_im += src[2 * k + 1]; }
        int64_t out[16] = {0};
        out[0] = bbe32_s40(s_re);
        out[1] = bbe32_s40(s_im);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_PACKLNX40: {
        const int64_t *src = c->wv[v[1] & 3];
        uint16_t out[16];
        for (int i = 0; i < 16; i++) out[i] = (uint16_t)(src[i] & 0xFFFFll);
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_PACKSNX40: {
        const int64_t *src = c->wv[v[1] & 3];
        int16_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_sat16(src[i]);
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MOVVW: {
        const int64_t *w = c->wv[v[1] & 3];
        int base = (int)s->sub * 4;
        uint64_t out[4];
        for (int i = 0; i < 4; i++) out[i] = (uint64_t)w[base + i];
        tx_set_v_u64(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MOVW2V: {
        uint8_t rw = (uint8_t)v[0];
        int64_t cur[16]; memcpy(cur, c->wv[rw & 3u], sizeof(cur));
        uint64_t vhi[4], vlo[4];
        get_v_u64(c, (unsigned)v[1], vhi); get_v_u64(c, (unsigned)v[2], vlo);
        int base = (s->sub == 0) ? 0 : 8;
        for (int i = 0; i < 4; i++) {
            cur[base + i]     = bbe32_s40((int64_t)vlo[i]);
            cur[base + 4 + i] = bbe32_s40((int64_t)vhi[i]);
        }
        tx_set_wv(tx, rw, cur);
        return 0;
    }
    case OP_BBE_MULRNX16PR: {
        int16_t a[16], d[16]; get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        const uint8_t *sel = c->s[v[4] & 7];
        int64_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_s40((int64_t)a[i] * (int64_t)d[sel[i] & 15u]);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_MULRNX16C:
    case OP_BBE_MULRNX16J: {
        int16_t a[16], d[16], dsel[16];
        get_v_i16(c, (unsigned)v[1], a); get_v_i16(c, (unsigned)v[2], d);
        const uint8_t *sel = c->s[v[3] & 7];
        for (int i = 0; i < 16; i++) dsel[i] = d[sel[i] & 15u];
        int64_t out[16];
        cplx16_mul_lanes(a, dsel, s->op == OP_BBE_MULRNX16J, out);
        tx_set_wv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_DESCRNX16: {
        int16_t a[16], out[16]; uint16_t d[16];
        get_v_i16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        int bit = v[3] & 15;
        for (int i = 0; i < 16; i++) out[i] = ((d[i] >> bit) & 1u) ? (int16_t)(-a[i]) : a[i];
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBE_DESCRNX16C: {
        int16_t a[16], out[16]; uint16_t d[16];
        get_v_i16(c, (unsigned)v[1], a); get_v_u16(c, (unsigned)v[2], d);
        int sh = v[3] & 15;
        for (int k = 0; k < 8; k++) {
            uint16_t code = (d[2 * k] >> sh) & 3u;
            int16_t re = a[2 * k], im = a[2 * k + 1];
            if (code == 0)      { out[2 * k] = re; out[2 * k + 1] = im; }
            else if (code == 1) { out[2 * k] = (int16_t)(-im); out[2 * k + 1] = re; }
            else if (code == 2) { out[2 * k] = (int16_t)(-re); out[2 * k + 1] = (int16_t)(-im); }
            else                { out[2 * k] = im; out[2 * k + 1] = (int16_t)(-re); }
        }
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }

    default:
        return -1;
    }
}
