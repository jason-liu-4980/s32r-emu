/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 BBX radar-extension instructions:
 *   - lvec0..15 (16 x signed 24-bit lanes)
 *   - wwv0..3   (16 x signed 56-bit wide accumulators)
 *   - wl0..3    (512-bit alignment registers)
 *   - 24-bit Radix-4 FFT butterfly & Q0.23 twiddle multiply
 *   - ORAM banks (RLU0/RLU1/WLU0), SPT W-registers, CRLU mailbox,
 *     SPT command/response queues, stateA..D, state0, selects0/1.
 *
 * PRECISION & SILICON-VERIFICATION NOTE:
 *   `rshift_round_sat24()` used by `bbx_fftmulnx24cpackq`, `bbx_fftadd4sabnx24`,
 *   and `bbx_fftadd4scdnx24` currently applies standard DSP round-half-up
 *   `((val + (1LL << (sh - 1))) >> sh)` followed by signed 24-bit saturation.
 *   Exact silicon tie-breaking (half-up vs convergent half-to-even vs symmetric
 *   half-away-from-zero) has NOT yet been verified against an S32R41 silicon or
 *   Xtensa-ISS dump (~1 LSB boundary on exact midpoint ties).
 */

#include "bbe32_priv.h"

#include <stdio.h>

static int read_lvec_mem(bbe32_core *c, uint32_t addr, int32_t lanes[16]) {
    uint8_t raw[64];
    if (bbe32_mem_read_checked(c, addr, raw, 64) != 0)
        return -1;
    for (int i = 0; i < 16; i++)
        lanes[i] = bbe32_s24((int32_t)bbe32_rd_le32(raw + i * 4));
    return 0;
}

static void write_lvec_mem(bbe32_tx *tx, uint32_t addr, const int32_t lanes[16]) {
    uint8_t raw[64];
    for (int i = 0; i < 16; i++)
        bbe32_wr_le32(raw + i * 4, (uint32_t)bbe32_s24(lanes[i]));
    tx_write_mem(tx, addr, raw, 64);
}

/* Round-half-up + signed 24-bit saturation (see file header precision note). */
static inline int32_t rshift_round_sat24(int64_t val, int sh) {
    if (sh <= 0)
        return bbe32_sat24(val);
    int64_t rounded = (val + (1ll << (sh - 1))) >> sh;
    return bbe32_sat24(rounded);
}

int bbe32_exec_bbx(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx) {
    (void)b;
    const int32_t *v = s->val;

    switch (s->op) {
    /* --- 1. CRLU & SPT Command / Response Queues --- */
    case OP_BBX_SCRLU: {
        uint8_t n = tx->h.n_crlu++;
        tx->crlu_val[n] = bbe32_get_a_fast(c, (unsigned)v[0]);
        tx->crlu_id[n]  = bbe32_get_a_fast(c, (unsigned)v[1]);
        return 0;
    }
    case OP_BBX_LCRLU: {
        uint32_t reg_id = bbe32_get_a_fast(c, (unsigned)v[1]);
        tx_set_a(tx, (uint8_t)v[0], bbe32_crlu_read(c, reg_id));
        return 0;
    }
    case OP_BBX_LDCQ128NB: {
        uint8_t ra = (uint8_t)v[0], rl = (uint8_t)v[1];
        if (c->spt_cmd_count > 0) {
            const uint8_t *raw = c->spt_cmd_q[c->spt_cmd_head];
            int32_t lanes[16] = {0};
            /* Preserve full 32-bit command words in lanes[0..3] for bbx_slv128_i */
            for (int i = 0; i < 4; i++)
                lanes[i] = (int32_t)bbe32_rd_le32(raw + i * 4);
            tx_set_lvec(tx, rl, lanes);
            tx_set_a(tx, ra, 1u);
            tx->h.spt_cmd_pops++;
        } else {
            tx_set_a(tx, ra, 0u);
        }
        return 0;
    }
    case OP_BBX_SLV128_I: {
        const int32_t *lanes = c->lvec[v[0] & 15];
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t raw[16];
        for (int i = 0; i < 4; i++)
            bbe32_wr_le32(raw + i * 4, (uint32_t)lanes[i]);
        tx_write_mem(tx, addr, raw, 16);
        return 0;
    }
    case OP_BBX_STRQ32: {
        uint8_t n = tx->h.n_spt_resp++;
        tx->spt_resp_val[n] = bbe32_get_a_fast(c, (unsigned)v[0]);
        return 0;
    }

    /* --- 2. lvec <-> vec / AR / imm / wwv conversions & moves --- */
    case OP_BBX_MOVLL2N: {
        const int32_t *lanes = c->lvec[v[1] & 15];
        uint16_t out[16];
        for (int i = 0; i < 16; i++) out[i] = (uint16_t)(lanes[i] & 0xFFFF);
        tx_set_v_u16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MOVSL2N: {
        const int32_t *lanes = c->lvec[v[1] & 15];
        int16_t out[16];
        for (int i = 0; i < 16; i++) out[i] = bbe32_sat16(lanes[i]);
        tx_set_v_i16(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MOVN2L: {
        const uint8_t *p = c->v[v[1] & 15];
        int32_t out[16];
        for (int i = 0; i < 16; i++)
            out[i] = bbe32_s24((int32_t)(int16_t)bbe32_rd_le16(p + i * 2));
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MOVL2L:
        tx_set_lvec(tx, (uint8_t)v[0], c->lvec[v[1] & 15]);
        return 0;
    case OP_BBX_MOVL2LT: {
        uint8_t rd = (uint8_t)v[0];
        const int32_t *old = c->lvec[rd & 15u], *src = c->lvec[v[1] & 15];
        uint16_t vb = c->vb[v[2] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++) out[i] = ((vb >> i) & 1u) ? src[i] : old[i];
        tx_set_lvec(tx, rd, out);
        return 0;
    }
    case OP_BBX_MOVI2L: {
        int32_t val = bbe32_s24(v[1]), out[16];
        for (int i = 0; i < 16; i++) out[i] = val;
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MOVA2L: {
        int32_t val = bbe32_s24((int32_t)bbe32_get_a_fast(c, (unsigned)v[1])), out[16];
        for (int i = 0; i < 16; i++) out[i] = val;
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MOVA2LT: {
        uint8_t rd = (uint8_t)v[0];
        const int32_t *old = c->lvec[rd & 15u];
        int32_t val = bbe32_s24((int32_t)bbe32_get_a_fast(c, (unsigned)v[1]));
        uint16_t vb = c->vb[v[2] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++) out[i] = ((vb >> i) & 1u) ? val : old[i];
        tx_set_lvec(tx, rd, out);
        return 0;
    }
    case OP_BBX_MOVL2A:
        tx_set_a(tx, (uint8_t)v[0], (uint32_t)c->lvec[v[1] & 15][0]);
        return 0;
    case OP_BBX_MOVA2WW: {
        int64_t val = bbe32_s56((int64_t)(int32_t)bbe32_get_a_fast(c, (unsigned)v[1])), out[16];
        for (int i = 0; i < 16; i++) out[i] = val;
        tx_set_wwv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MOVWW2WW:
        tx_set_wwv(tx, (uint8_t)v[0], c->wwv[v[1] & 3]);
        return 0;

    /* --- 3. lvec 64-byte Loads & Stores --- */
    case OP_BBX_LVNX24: {
        uint8_t ra = (uint8_t)v[1];
        uint32_t base = bbe32_get_a_fast(c, ra);
        uint32_t addr = base;
        if (s->sub == VADDR_I)       addr = base + (uint32_t)v[2];
        else if (s->sub == VADDR_IP) tx_set_a(tx, ra, base + (uint32_t)v[2]);
        else if (s->sub == VADDR_X)  addr = base + bbe32_get_a_fast(c, (unsigned)v[2]);
        else                         tx_set_a(tx, ra, base + bbe32_get_a_fast(c, (unsigned)v[2]));
        int32_t lanes[16];
        if (read_lvec_mem(c, addr, lanes) != 0) return -1;
        tx_set_lvec(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBX_SVNX24: {
        uint8_t ra = (uint8_t)v[1];
        uint32_t base = bbe32_get_a_fast(c, ra);
        uint32_t addr = base;
        if (s->sub == VADDR_I)       addr = base + (uint32_t)v[2];
        else if (s->sub == VADDR_IP) tx_set_a(tx, ra, base + (uint32_t)v[2]);
        else                         addr = base + bbe32_get_a_fast(c, (unsigned)v[2]);
        write_lvec_mem(tx, addr, c->lvec[v[0] & 15]);
        return 0;
    }
    case OP_BBX_SAVNX24_XP: {
        const int32_t *lanes = c->lvec[v[0] & 15];
        uint8_t ra = (uint8_t)v[2];
        uint32_t ptr = bbe32_get_a_fast(c, ra);
        int32_t nb = (int32_t)bbe32_get_a_fast(c, (unsigned)v[3]);
        if (nb < 0) nb = 0;
        if (nb > 64) nb = 64;
        if (nb > 0) {
            uint8_t raw[64];
            for (int i = 0; i < 16; i++)
                bbe32_wr_le32(raw + i * 4, (uint32_t)bbe32_s24(lanes[i]));
            tx_write_mem(tx, ptr, raw, (uint8_t)nb);
        }
        tx_set_a(tx, ra, ptr + (uint32_t)nb);
        return 0;
    }
    case OP_BBX_SSNX24_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t raw[4];
        bbe32_wr_le32(raw, (uint32_t)bbe32_s24(c->lvec[v[0] & 15][0]));
        tx_write_mem(tx, addr, raw, 4);
        return 0;
    }
    case OP_BBX_SPNX24_XP: {
        uint8_t ra = (uint8_t)v[1];
        uint32_t addr = bbe32_get_a_fast(c, ra);
        const int32_t *lanes = c->lvec[v[0] & 15];
        uint8_t raw[8];
        bbe32_wr_le32(raw,     (uint32_t)bbe32_s24(lanes[0]));
        bbe32_wr_le32(raw + 4, (uint32_t)bbe32_s24(lanes[1]));
        tx_write_mem(tx, addr, raw, 8);
        tx_set_a(tx, ra, addr + bbe32_get_a_fast(c, (unsigned)v[2]));
        return 0;
    }

    /* --- 4. BBX 24-bit ALU, Shift, Compare, Max, Shuffle, Select --- */
    case OP_BBX_SLLSNX24: {
        const int32_t *src = c->lvec[v[1] & 15];
        const uint8_t *shs = c->s[v[2] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++) {
            int sh = shs[i] & 31;
            int64_t shifted = ((int64_t)src[i]) << sh;
            out[i] = bbe32_sat24(shifted);
        }
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_NEGNX24T: {
        const int32_t *src = c->lvec[v[1] & 15];
        uint16_t vb = c->vb[v[2] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++)
            out[i] = ((vb >> i) & 1u) ? bbe32_sat24(-(int64_t)src[i]) : src[i];
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_LTNX24: {
        const int32_t *a = c->lvec[v[1] & 15], *d = c->lvec[v[2] & 15];
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) if (a[i] < d[i]) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBX_LTENX24: {
        const int32_t *a = c->lvec[v[1] & 15], *d = c->lvec[v[2] & 15];
        uint16_t mask = 0;
        for (int i = 0; i < 16; i++) if (a[i] <= d[i]) mask |= (uint16_t)(1u << i);
        tx_set_vb(tx, (uint8_t)v[0], mask);
        return 0;
    }
    case OP_BBX_MAXNX24: {
        const int32_t *a = c->lvec[v[1] & 15], *d = c->lvec[v[2] & 15];
        int32_t out[16];
        for (int i = 0; i < 16; i++) out[i] = a[i] >= d[i] ? a[i] : d[i];
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_RMAXNX24: {
        const int32_t *src = c->lvec[v[1] & 15];
        int32_t best = src[0], out[16];
        for (int i = 1; i < 16; i++) if (src[i] > best) best = src[i];
        for (int i = 0; i < 16; i++) out[i] = best;
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_SWPNX24C: {
        const int32_t *src = c->lvec[v[1] & 15];
        int32_t out[16];
        for (int k = 0; k < 8; k++) {
            out[2 * k]     = src[2 * k + 1];
            out[2 * k + 1] = src[2 * k];
        }
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_SHFNX24: {
        const int32_t *src = c->lvec[v[1] & 15];
        const uint8_t *sel = c->s[v[2] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++) out[i] = src[sel[i] & 15u];
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_REPNX24:
    case OP_BBX_SELNX24: {
        int32_t val = c->lvec[v[1] & 15][v[2] & 15], out[16];
        for (int i = 0; i < 16; i++) out[i] = val;
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_REPNX24T: {
        uint8_t rd = (uint8_t)v[0];
        const int32_t *old = c->lvec[rd & 15u];
        int32_t val = c->lvec[v[1] & 15][v[2] & 15];
        uint16_t vb = c->vb[v[3] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++) out[i] = ((vb >> i) & 1u) ? val : old[i];
        tx_set_lvec(tx, rd, out);
        return 0;
    }
    case OP_BBX_REPNX24C: {
        const int32_t *src = c->lvec[v[1] & 15];
        int k = v[2] & 7;
        int32_t re = src[2 * k], im = src[2 * k + 1], out[16];
        for (int i = 0; i < 8; i++) { out[2 * i] = re; out[2 * i + 1] = im; }
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_SELNX24S: {
        int imm = c->bbx_selects[s->sub & 1u];
        if (imm >= 64 || !bbe32_selnx16i_valid[imm]) {
            c->trap_pc = c->pc;
            c->trap_kind = BBE32_TRAP_UNIMPL;
            snprintf(c->trap_info, sizeof(c->trap_info), "bbx_selnx24s%u unmapped sel=%d", (unsigned)s->sub, imm);
            return -1;
        }
        int32_t comb[32], out[16];
        memcpy(comb,      c->lvec[v[2] & 15], 16 * sizeof(int32_t));
        memcpy(comb + 16, c->lvec[v[1] & 15], 16 * sizeof(int32_t));
        for (int i = 0; i < 16; i++) out[i] = comb[bbe32_selnx16i_table[imm][i]];
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_DSELNX24S: {
        int imm = c->bbx_selects[s->sub & 1u];
        if (imm >= 8) {
            c->trap_pc = c->pc;
            c->trap_kind = BBE32_TRAP_UNIMPL;
            snprintf(c->trap_info, sizeof(c->trap_info), "bbx_dselnx24s%u unmapped sel=%d", (unsigned)s->sub, imm);
            return -1;
        }
        int32_t comb[32], hi_out[16], lo_out[16];
        memcpy(comb,      c->lvec[v[3] & 15], 16 * sizeof(int32_t));
        memcpy(comb + 16, c->lvec[v[2] & 15], 16 * sizeof(int32_t));
        for (int i = 0; i < 16; i++) {
            hi_out[i] = comb[bbe32_dselnx16i_hi[imm][i]];
            lo_out[i] = comb[bbe32_dselnx16i_lo[imm][i]];
        }
        tx_set_lvec(tx, (uint8_t)v[0], hi_out);
        tx_set_lvec(tx, (uint8_t)v[1], lo_out);
        return 0;
    }

    /* --- 5. BBX 24-bit Radix-4 FFT Butterfly & Q0.23 Twiddle Multiply --- */
    case OP_BBX_FFTMULNX24CPACKQ: {
        const int32_t *a = c->lvec[v[1] & 15], *w = c->lvec[v[2] & 15];
        int32_t out[16];
        for (int k = 0; k < 8; k++) {
            int64_t ar = a[2 * k], ai = a[2 * k + 1];
            int64_t wr = w[2 * k], wi = w[2 * k + 1];
            out[2 * k]     = rshift_round_sat24(ar * wr - ai * wi, 23);
            out[2 * k + 1] = rshift_round_sat24(ar * wi + ai * wr, 23);
        }
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_FFTADD4: {
        const int32_t *x0 = c->lvec[v[1] & 15];
        const int32_t *x1 = c->lvec[v[2] & 15];
        const int32_t *x2 = (s->sub == 0) ? c->bbx_state[0] : c->bbx_state[2];
        const int32_t *x3 = (s->sub == 0) ? c->bbx_state[1] : c->bbx_state[3];
        int sh_bitpos = (s->sub == 0) ? 8 : 10;
        int mode = v[3] & 3;
        int sh = (int)((c->bbx_ur_fft_states >> sh_bitpos) & 3u) + (v[4] & 31);
        int32_t out[16];
        for (int k = 0; k < 8; k++) {
            int64_t r0 = x0[2 * k], i0 = x0[2 * k + 1];
            int64_t r1 = x1[2 * k], i1 = x1[2 * k + 1];
            int64_t r2 = x2[2 * k], i2 = x2[2 * k + 1];
            int64_t r3 = x3[2 * k], i3 = x3[2 * k + 1];
            int64_t re, im;
            if (mode == 0)      { re = r0 + r1 + r2 + r3; im = i0 + i1 + i2 + i3; }
            else if (mode == 1) { re = r0 - i1 - r2 + i3; im = i0 + r1 - i2 - r3; }
            else if (mode == 2) { re = r0 - r1 + r2 - r3; im = i0 - i1 + i2 - i3; }
            else                { re = r0 + i1 - r2 - i3; im = i0 - r1 - i2 + r3; }
            out[2 * k]     = rshift_round_sat24(re, sh);
            out[2 * k + 1] = rshift_round_sat24(im, sh);
        }
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }

    /* --- 6. BBX walign (wl0..3) & wwv (16 x 56-bit) --- */
    case OP_BBX_LWALIGN_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        uint8_t raw[64];
        if (bbe32_mem_read_checked(c, addr & ~63u, raw, 64) != 0) return -1;
        tx_set_wl(tx, (uint8_t)v[0], raw, (uint8_t)(addr & 63u));
        return 0;
    }
    case OP_BBX_SWALIGN_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[1]) + (uint32_t)v[2];
        tx_write_mem(tx, addr & ~63u, c->wl[v[0] & 3], 64);
        return 0;
    }
    case OP_BBX_MOVLWW2WL: {
        const int64_t *lanes = c->wwv[v[1] & 3];
        uint8_t raw[64];
        for (int i = 0; i < 8; i++) bbe32_wr_le64(raw + i * 8, (uint64_t)lanes[i]);
        tx_set_wl(tx, (uint8_t)v[0], raw, 0);
        return 0;
    }
    case OP_BBX_MOVHWW2WL: {
        const int64_t *lanes = c->wwv[v[1] & 3] + 8;
        uint8_t raw[64];
        for (int i = 0; i < 8; i++) bbe32_wr_le64(raw + i * 8, (uint64_t)lanes[i]);
        tx_set_wl(tx, (uint8_t)v[0], raw, 0);
        return 0;
    }
    case OP_BBX_MOV2XWL2WW: {
        const uint8_t *hi = c->wl[v[1] & 3], *lo = c->wl[v[2] & 3];
        int64_t out[16];
        for (int i = 0; i < 8; i++) {
            out[i]     = bbe32_s56((int64_t)bbe32_rd_le64(lo + i * 8));
            out[8 + i] = bbe32_s56((int64_t)bbe32_rd_le64(hi + i * 8));
        }
        tx_set_wwv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_MULANX24: {
        uint8_t rw = (uint8_t)v[0];
        const int32_t *a = c->lvec[v[1] & 15], *d = c->lvec[v[2] & 15];
        int64_t out[16];
        for (int i = 0; i < 16; i++)
            out[i] = bbe32_s56(c->wwv[rw & 3u][i] + (int64_t)a[i] * (int64_t)d[i]);
        tx_set_wwv(tx, rw, out);
        return 0;
    }
    case OP_BBX_MULNX24C: {
        const int32_t *a = c->lvec[v[1] & 15], *d = c->lvec[v[2] & 15];
        int64_t out[16];
        for (int k = 0; k < 8; k++) {
            int64_t ar = a[2 * k], ai = a[2 * k + 1];
            int64_t dr = d[2 * k], di = d[2 * k + 1];
            out[2 * k]     = bbe32_s56(ar * dr - ai * di);
            out[2 * k + 1] = bbe32_s56(ar * di + ai * dr);
        }
        tx_set_wwv(tx, (uint8_t)v[0], out);
        return 0;
    }
    case OP_BBX_PACKVNX56: {
        const int64_t *src = c->wwv[v[1] & 3];
        const uint8_t *shs = c->s[v[2] & 7];
        int32_t out[16];
        for (int i = 0; i < 16; i++)
            out[i] = bbe32_sat24(src[i] >> (shs[i] & 63u));
        tx_set_lvec(tx, (uint8_t)v[0], out);
        return 0;
    }

    /* --- 7. BBX ORAM Bank Accesses & SPT W-Registers --- */
    case OP_BBX_INITOPBR: {
        uint32_t breg = bbe32_get_a_fast(c, (unsigned)v[1]);
        tx->h.state_mask |= 0x20u;
        tx->bbx_opbr0 = (uint8_t)(breg & 0xFFu);
        tx->bbx_opbr1 = (uint8_t)((breg >> 8) & 0xFFu);
        tx->bbx_opbw0 = (uint8_t)((breg >> 16) & 0xFFu);
        tx_set_a(tx, (uint8_t)v[0], 0u);
        return 0;
    }
    case OP_BBX_LOB0NX16_I:
    case OP_BBX_LOB1NX16_I: {
        int32_t bank = (s->op == OP_BBX_LOB0NX16_I) ? c->bbx_opbr0 : c->bbx_opbr1;
        int32_t col = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) + v[2];
        uint8_t raw[32];
        bbe32_oram_read(c, bank, col, raw, 32);
        tx_set_v(tx, (uint8_t)v[0], raw);
        return 0;
    }
    case OP_BBX_SOB0NX16_I: {
        int32_t bank = c->bbx_opbw0;
        int32_t col  = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) + v[3];
        uint16_t vb  = c->vb[v[2] & 7];
        const uint8_t *src = c->v[v[0] & 15];
        uint8_t cur[32];
        bbe32_oram_read(c, bank, col, cur, 32);
        for (int lane = 0; lane < 16; lane++) {
            if ((vb >> lane) & 1u) {
                cur[2 * lane]     = src[2 * lane];
                cur[2 * lane + 1] = src[2 * lane + 1];
            }
        }
        uint8_t n = tx->h.n_oram++;
        tx->oram_bank[n] = bank;
        tx->oram_col[n]  = col;
        tx->oram_len[n]  = 32;
        memcpy(tx->oram_data[n], cur, 32);
        return 0;
    }
    case OP_BBX_LOB0NX24_IP: {
        uint8_t ra = (uint8_t)v[1];
        int32_t col = (int32_t)bbe32_get_a_fast(c, ra);
        uint8_t raw[64];
        bbe32_oram_read(c, c->bbx_opbr0, col, raw, 64);
        int32_t lanes[16];
        for (int i = 0; i < 16; i++)
            lanes[i] = bbe32_s24((int32_t)bbe32_rd_le32(raw + i * 4));
        tx_set_lvec(tx, (uint8_t)v[0], lanes);
        tx_set_a(tx, ra, (uint32_t)(col + v[2]));
        return 0;
    }
    case OP_BBX_LLU0NX24_I: {
        int32_t idx = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) + v[2];
        int32_t lanes[16];
        bbe32_wreg_read(c, idx, lanes);
        tx_set_lvec(tx, (uint8_t)v[0], lanes);
        return 0;
    }
    case OP_BBX_SLU0NX16_I: {
        int32_t idx = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) + v[3];
        uint16_t vb = c->vb[v[2] & 7];
        const uint8_t *p = c->v[v[0] & 15];
        int32_t cur[16];
        bbe32_wreg_read(c, idx, cur);
        for (int i = 0; i < 16; i++)
            if ((vb >> i) & 1u)
                cur[i] = (int32_t)(int16_t)bbe32_rd_le16(p + i * 2);
        uint8_t n = tx->h.n_wreg++;
        tx->wreg_idx[n] = idx;
        memcpy(tx->wreg_lanes[n], cur, sizeof(cur));
        return 0;
    }
    case OP_BBX_SLU0NX24_I: {
        int32_t idx = (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]) + v[3];
        uint16_t vb = c->vb[v[2] & 7];
        const int32_t *src = c->lvec[v[0] & 15];
        int32_t cur[16];
        bbe32_wreg_read(c, idx, cur);
        for (int i = 0; i < 16; i++)
            if ((vb >> i) & 1u) cur[i] = src[i];
        uint8_t n = tx->h.n_wreg++;
        tx->wreg_idx[n] = idx;
        memcpy(tx->wreg_lanes[n], cur, sizeof(cur));
        return 0;
    }
    case OP_BBX_SLU0NX24_IP: {
        uint8_t ra, rl;
        if (s->rf[0] == BBE32_RF_AR) { ra = (uint8_t)v[0]; rl = (uint8_t)v[1]; }
        else                         { rl = (uint8_t)v[0]; ra = (uint8_t)v[1]; }
        int32_t idx = (int32_t)bbe32_get_a_fast(c, ra);
        uint16_t vb = c->vb[v[2] & 7];
        const int32_t *src = c->lvec[rl & 15u];
        int32_t cur[16];
        bbe32_wreg_read(c, idx, cur);
        for (int i = 0; i < 16; i++)
            if ((vb >> i) & 1u) cur[i] = src[i];
        uint8_t n = tx->h.n_wreg++;
        tx->wreg_idx[n] = idx;
        memcpy(tx->wreg_lanes[n], cur, sizeof(cur));
        tx_set_a(tx, ra, (uint32_t)(idx + v[3]));
        return 0;
    }

    /* --- 8. BBX stateA..D, state0, selects0/1 --- */
    case OP_BBX_LOAD_ST_I: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[0]) + (uint32_t)v[1];
        uint8_t st_idx = s->sub & 3u;
        if (read_lvec_mem(c, addr, tx->bbx_state[st_idx]) != 0) return -1;
        tx->h.state_mask |= (uint8_t)(1u << st_idx);
        return 0;
    }
    case OP_BBX_LOAD_ST_XP: {
        uint8_t ra = (uint8_t)v[0];
        uint32_t addr = bbe32_get_a_fast(c, ra);
        uint8_t st_idx = s->sub & 3u;
        if (read_lvec_mem(c, addr, tx->bbx_state[st_idx]) != 0) return -1;
        tx->h.state_mask |= (uint8_t)(1u << st_idx);
        tx_set_a(tx, ra, addr + bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    }
    case OP_BBX_MOVL2ST: {
        uint8_t st_idx = s->sub & 3u;
        memcpy(tx->bbx_state[st_idx], c->lvec[v[0] & 15], 16 * sizeof(int32_t));
        tx->h.state_mask |= (uint8_t)(1u << st_idx);
        return 0;
    }
    case OP_BBX_MOVST2L:
        tx_set_lvec(tx, (uint8_t)v[0], c->bbx_state[s->sub & 3u]);
        return 0;
    case OP_BBX_LDS0: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[0]) + (uint32_t)v[1];
        if (bbe32_mem_read_checked(c, addr, tx->bbx_state0, 16) != 0) return -1;
        tx->h.state_mask |= 0x10u;
        return 0;
    }
    case OP_BBX_STS0: {
        uint32_t addr = bbe32_get_a_fast(c, (unsigned)v[0]) + (uint32_t)v[1];
        tx_write_mem(tx, addr, c->bbx_state0, 16);
        return 0;
    }
    case OP_BBX_MOVI2S0:
        tx->h.state_mask |= 0x40u;
        tx->bbx_sel0 = (uint8_t)(v[0] & 0x3F);
        return 0;
    case OP_BBX_MOVI2S1:
        tx->h.state_mask |= 0x80u;
        tx->bbx_sel1 = (uint8_t)(v[0] & 0x3F);
        return 0;

    default:
        return -1;
    }
}
