/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP SPT 3.5 instruction execution engine:
 *   - Control & scalar ALU: set/get/add/sub/cmp/jump/loop/next/repeat/sel/
 *     thread/evt/wait/sync/watchdog/stop/dsp
 *   - FFT & window: rdx4/rdx2/irdx4/irdx2/win (silicon 0-bit Q24.2 DIT)
 *   - Vector math & radar ops: vmt(sq1 + sq2s1/s2/s3), scp, fir, hist, maxs, sort
 */

#include "spt35_priv.h"

#include <stdlib.h>
#include <string.h>

static const unsigned SHFT_LUT[8] = { 0u, 1u, 2u, 3u, 4u, 8u, 0u, 0u };

/* Unpack SPT 3.5 TRAM reordered window (S32R41 RM §68.9.9.7) to linear 0..n-1. */
static void unpack_tram_window(const int32_t *tr_re, const int32_t *tr_im,
                               uint32_t tr_off, uint32_t tr_cap, uint32_t n,
                               int32_t *out_re, int32_t *out_im) {
    if (n < 16u || (n & (n - 1u)) != 0u) {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = (tr_off + i) & (tr_cap - 1u);
            out_re[i] = tr_re[idx];
            out_im[i] = tr_im[idx];
        }
        return;
    }
    uint32_t q = n >> 2;
    uint32_t h = q >> 1;
    uint32_t s = h >> 1;
    uint32_t k = 0;
    for (uint32_t hi = 0; hi < 2u; hi++) {
        uint32_t half = hi * h;
        for (uint32_t j = 0; j < s; j++) {
            for (uint32_t oi = 0; oi < 2u; oi++) {
                uint32_t off = oi * s;
                for (uint32_t quad = 0; quad < 4u; quad++) {
                    uint32_t lin = half + j + off + quad * q;
                    uint32_t tidx = (tr_off + k) & (tr_cap - 1u);
                    out_re[lin] = tr_re[tidx];
                    out_im[lin] = tr_im[tidx];
                    k++;
                }
            }
        }
    }
}

/* ---- RDX4 / IRDX4 ---- */

static int exec_rdx4(spt35_core *c, const spt35_insn *in, int inv,
                     int32_t src_adj, int32_t dst_adj, int32_t coef_adj) {
    unsigned wt          = (unsigned)spt35_bits(in, 120, 119);
    unsigned rnd         = (unsigned)spt35_bits(in, 118, 116);
    unsigned adptv       = (unsigned)spt35_bits(in, 114, 114);
    unsigned adptv_23dn  = (unsigned)spt35_bits(in, 113, 113);
    unsigned qext        = (unsigned)spt35_bits(in, 112, 112);
    unsigned ima         = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n           = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr    = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr    = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t coef_addr   = (uint32_t)spt35_bits(in, 63, 48);
    uint32_t si          = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di          = (uint32_t)spt35_bits(in, 39, 32);
    unsigned adptv_ofst  = (unsigned)spt35_bits(in, 27, 25);
    unsigned adptv_wr    = (unsigned)spt35_bits(in, 15, 10);
    unsigned sh_code     = (unsigned)spt35_bits(in, 6, 4);

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u;
    src_addr  = (uint32_t)((int32_t)src_addr  + src_adj)  & 0xFFFFu;
    dst_addr  = (uint32_t)((int32_t)dst_addr  + dst_adj)  & 0xFFFFu;
    coef_addr = (uint32_t)((int32_t)coef_addr + coef_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    int32_t *s_re, *s_im, *d_re, *d_im;
    uint32_t s_off, s_cap, d_off, d_cap;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;
    if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) return -1;

    int32_t *xr = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *xi = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *yr = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *yi = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *tw_r = NULL, *tw_i = NULL, *win_r = NULL, *win_i = NULL;
    if (!xr || !xi || !yr || !yi) {
        free(xr); free(xi); free(yr); free(yi);
        return -1;
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
        xr[i] = s_re[idx];
        xi[i] = s_im[idx];
    }

    int32_t *c_re = NULL, *c_im = NULL;
    uint32_t c_off = 0, c_cap = 0;
    int has_coef = (spt35_bank_ptrs(c, coef_addr, &c_re, &c_im, &c_off, &c_cap) == 0);

    if (rnd == 0u && wt != 0u && has_coef) {
        win_r = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        win_i = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (!win_r || !win_i) {
            free(xr); free(xi); free(yr); free(yi); free(win_r); free(win_i);
            return -1;
        }
        unpack_tram_window(c_re, c_im, c_off, c_cap, n, win_r, win_i);
    } else if (rnd > 0u && has_coef) {
        tw_r = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        tw_i = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (!tw_r || !tw_i) {
            free(xr); free(xi); free(yr); free(yi); free(tw_r); free(tw_i);
            return -1;
        }
        if (qext) {
            spt35_build_twiddle_qext(c_re + c_off, c_im + c_off, n, tw_r, tw_i);
        } else {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t idx = (c_off + i) & (c_cap - 1u);
                tw_r[i] = c_re[idx];
                tw_i[i] = c_im[idx];
            }
        }
    }

    uint32_t gain = spt35_rdx4_dit_stage(xr, xi, yr, yi, n, rnd,
                                         tw_r, tw_i, win_r, win_i,
                                         (int)wt, SHFT_LUT[sh_code],
                                         (int)adptv, (int)adptv_23dn, inv);

    if (adptv) {
        unsigned bit_pos = adptv_ofst * 6u;
        uint64_t mask = 0x3FULL << bit_pos;
        if (rnd == 0u) {
            c->wr[adptv_wr & 0x3Fu] = (c->wr[adptv_wr & 0x3Fu] & ~mask) | (((uint64_t)gain & 0x3FULL) << bit_pos);
        } else {
            uint64_t cur = (c->wr[adptv_wr & 0x3Fu] >> bit_pos) & 0x3FULL;
            c->wr[adptv_wr & 0x3Fu] = (c->wr[adptv_wr & 0x3Fu] & ~mask) | (((cur + gain) & 0x3FULL) << bit_pos);
        }
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
        d_re[idx] = yr[i];
        d_im[idx] = yi[i];
    }

    free(xr); free(xi); free(yr); free(yi);
    free(tw_r); free(tw_i); free(win_r); free(win_i);
    return 0;
}

/* ---- RDX2 / IRDX2 ---- */

static int exec_rdx2(spt35_core *c, const spt35_insn *in, int inv,
                     int32_t src_adj, int32_t dst_adj, int32_t coef_adj) {
    unsigned opsplit     = (unsigned)spt35_bits(in, 115, 115);
    unsigned adptv       = (unsigned)spt35_bits(in, 114, 114);
    unsigned adptv_23dn  = (unsigned)spt35_bits(in, 113, 113);
    unsigned qext        = (unsigned)spt35_bits(in, 112, 112);
    unsigned ima         = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n           = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr    = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr    = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t coef_addr   = (uint32_t)spt35_bits(in, 63, 48);
    uint32_t si          = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di          = (uint32_t)spt35_bits(in, 39, 32);
    unsigned adptv_ofst  = (unsigned)spt35_bits(in, 27, 25);
    unsigned adptv_wr    = (unsigned)spt35_bits(in, 15, 10);
    unsigned sh_code     = (unsigned)spt35_bits(in, 6, 4);

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u;
    src_addr  = (uint32_t)((int32_t)src_addr  + src_adj)  & 0xFFFFu;
    dst_addr  = (uint32_t)((int32_t)dst_addr  + dst_adj)  & 0xFFFFu;
    coef_addr = (uint32_t)((int32_t)coef_addr + coef_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    int32_t *s_re, *s_im, *d_re, *d_im;
    uint32_t s_off, s_cap, d_off, d_cap;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;
    if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) return -1;

    int32_t *xr = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *xi = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *yr = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *yi = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *tw_r = NULL, *tw_i = NULL;
    if (!xr || !xi || !yr || !yi) {
        free(xr); free(xi); free(yr); free(yi);
        return -1;
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
        xr[i] = s_re[idx];
        xi[i] = s_im[idx];
    }

    int32_t *c_re = NULL, *c_im = NULL;
    uint32_t c_off = 0, c_cap = 0;
    if (!opsplit && spt35_bank_ptrs(c, coef_addr, &c_re, &c_im, &c_off, &c_cap) == 0) {
        tw_r = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        tw_i = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (tw_r && tw_i) {
            if (qext) {
                spt35_build_twiddle_qext(c_re + c_off, c_im + c_off, n, tw_r, tw_i);
            } else {
                for (uint32_t i = 0; i < n; i++) {
                    uint32_t idx = (c_off + i) & (c_cap - 1u);
                    tw_r[i] = c_re[idx];
                    tw_i[i] = c_im[idx];
                }
            }
        }
    }

    uint32_t gain = spt35_rdx2_dit_stage(xr, xi, yr, yi, n, tw_r, tw_i,
                                         (int)opsplit, SHFT_LUT[sh_code],
                                         (int)adptv, (int)adptv_23dn, inv);

    if (adptv) {
        unsigned bit_pos = adptv_ofst * 6u;
        uint64_t mask = 0x3FULL << bit_pos;
        uint64_t cur = (c->wr[adptv_wr & 0x3Fu] >> bit_pos) & 0x3FULL;
        c->wr[adptv_wr & 0x3Fu] = (c->wr[adptv_wr & 0x3Fu] & ~mask) | (((cur + gain) & 0x3FULL) << bit_pos);
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
        d_re[idx] = yr[i];
        d_im[idx] = yi[i];
    }

    free(xr); free(xi); free(yr); free(yi); free(tw_r); free(tw_i);
    return 0;
}

/* ---- WIN (opcode 0x21) ---- */

static int exec_win(spt35_core *c, const spt35_insn *in,
                    int32_t src_adj, int32_t dst_adj, int32_t coef_adj) {
    unsigned in_cmplx = (unsigned)spt35_bits(in, 121, 121);
    unsigned wt       = (unsigned)spt35_bits(in, 120, 119);
    unsigned ima      = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n        = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t coef_addr= (uint32_t)spt35_bits(in, 63, 48);
    uint32_t si       = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di       = (uint32_t)spt35_bits(in, 39, 32);
    unsigned mca_mod  = (unsigned)spt35_bits(in, 31, 28);
    uint32_t mca_inc  = (uint32_t)spt35_bits(in, 24, 16);
    unsigned mm       = (unsigned)spt35_bits(in, 9, 8);
    unsigned sh_code  = (unsigned)spt35_bits(in, 6, 4);
    unsigned pre_sh   = SHFT_LUT[sh_code];

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u;
    src_addr  = (uint32_t)((int32_t)src_addr  + src_adj)  & 0xFFFFu;
    dst_addr  = (uint32_t)((int32_t)dst_addr  + dst_adj)  & 0xFFFFu;
    coef_addr = (uint32_t)((int32_t)coef_addr + coef_adj) & 0xFFFFu;

    int32_t *s_re, *s_im, *d_re, *d_im;
    uint32_t s_off, s_cap, d_off, d_cap;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;
    if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) return -1;

    int32_t *c_re = NULL, *c_im = NULL;
    uint32_t c_off = 0, c_cap = 0;
    if (mm == 2u) { /* .caddr */
        if (spt35_bank_ptrs(c, coef_addr, &c_re, &c_im, &c_off, &c_cap) != 0) return -1;
    }

    int64_t const_re = 0, const_im = 0;
    if (mm == 0u) { /* .immed */
        const_im = spt35_sext(spt35_bits(in, 63, 48), 16u);
        const_re = spt35_sext(spt35_bits(in, 31, 16), 16u);
    } else if (mm == 1u) { /* .const (WR/cell) */
        uint64_t cv = spt35_cell_read48(c, coef_addr);
        const_re = spt35_sext(cv & 0xFFFFFFULL, 24u);
        const_im = spt35_sext((cv >> 24) & 0xFFFFFFULL, 24u);
    }

    int64_t pre_scale = (int64_t)(1ULL << pre_sh);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t sidx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
        uint32_t didx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
        int64_t xr = (int64_t)s_re[sidx] * pre_scale;
        int64_t xi = in_cmplx ? ((int64_t)s_im[sidx] * pre_scale) : 0LL;

        int64_t wr = const_re, wi = const_im;
        if (mm == 2u) {
            uint32_t c_rel = (i >> 3) * (mca_inc << 3);
            if (mca_mod > 0u && mca_mod < 12u)
                c_rel &= (1u << (mca_mod + 3u)) - 1u;
            uint32_t cidx = (c_off + c_rel + (i & 7u)) & (c_cap - 1u);
            wr = c_re[cidx];
            wi = c_im[cidx];
        }

        int64_t pr, pi;
        if (wt == 3u) { /* real_win_real_tram */
            pr = spt35_rha0(xr * wr, 15u);
            pi = in_cmplx ? spt35_rha0(xi * wr, 15u) : 0LL;
        } else if (wt == 2u) { /* real_win_im_tram */
            pr = spt35_rha0(xr * wi, 15u);
            pi = in_cmplx ? spt35_rha0(xi * wi, 15u) : 0LL;
        } else { /* cmplx_win */
            pr = spt35_rha0(xr * wr - xi * wi, 15u);
            pi = spt35_rha0(xr * wi + xi * wr, 15u);
        }
        d_re[didx] = spt35_sat24(pr);
        d_im[didx] = spt35_sat24(pi);
    }
    return 0;
}

/* ---- VMT (opcode 0x26) ---- */

static int exec_vmt(spt35_core *c, const spt35_insn *in,
                    int32_t src_adj, int32_t dst_adj) {
    unsigned rst      = (unsigned)spt35_bits(in, 121, 121);
    unsigned in_cmplx = (unsigned)spt35_bits(in, 120, 120);
    unsigned sq1      = (unsigned)spt35_bits(in, 119, 119);
    unsigned s1       = (unsigned)spt35_bits(in, 118, 117);
    unsigned s2       = (unsigned)spt35_bits(in, 116, 114);
    unsigned s3       = (unsigned)spt35_bits(in, 113, 113);
    unsigned op_pack  = (unsigned)spt35_bits(in, 112, 112);
    unsigned ip_pack  = (unsigned)spt35_bits(in, 111, 110);
    unsigned ima      = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n        = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t wr_addr  = (uint32_t)spt35_bits(in, 63, 48);
    uint32_t si       = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di       = (uint32_t)spt35_bits(in, 39, 32);
    uint32_t imdt     = (uint32_t)spt35_bits(in, 31, 16);
    uint32_t extra    = (uint32_t)spt35_bits(in, 15, 0);

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u; /* RSDK MAX_VEC_SIZE = 0 encodes 8192 operands */
    src_addr = (uint32_t)((int32_t)src_addr + src_adj) & 0xFFFFu;
    dst_addr = (uint32_t)((int32_t)dst_addr + dst_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    int32_t *s_re, *s_im;
    uint32_t s_off, s_cap;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;

    /* Packed real mode: !in_cmplx && ip_pack == 2 (.in_48/.in_48packed) reads 2 reals per cell */
    int real_packed_in = (!in_cmplx && ip_pack == 2u);

    /* Sequence 1: Mag2 + Log2 (u6.8) */
    if (sq1) {
        int32_t *d_re, *d_im;
        uint32_t d_off, d_cap;
        if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) return -1;
        uint16_t *out_v = (uint16_t *)malloc((size_t)(n ? n : 1u) * sizeof(uint16_t));
        if (!out_v) return -1;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t sidx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
            int32_t val;
            if (in_cmplx) {
                val = spt35_vmt_mag(s_re[sidx], s_im[sidx]);
            } else if (ip_pack == 1u) {
                val = s_im[sidx];
            } else {
                val = s_re[sidx];
            }
            out_v[i] = spt35_vmt_sq1_real(val);
        }
        if (op_pack) {
            /* Pack 2 consecutive u6.8 values into one 48-bit cell (re=even, im=odd) */
            for (uint32_t i = 0; i + 1u < n; i += 2u) {
                uint32_t didx = spt35_vec_addr(d_off, i >> 1, di) & (d_cap - 1u);
                d_re[didx] = (int32_t)out_v[i];
                d_im[didx] = (int32_t)out_v[i + 1u];
            }
        } else {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t didx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
                d_re[didx] = (int32_t)out_v[i];
                d_im[didx] = 0;
            }
        }
        free(out_v);
        return 0;
    }

    /* Sequence 2: Stage 1 (abs/mag/conj) -> Stage 2 (shift/wr_off/imm_off/vec) -> Stage 3 (sum) */
    int64_t *vr = (int64_t *)malloc((size_t)(n ? n : 1u) * sizeof(int64_t));
    int64_t *vi = (int64_t *)malloc((size_t)(n ? n : 1u) * sizeof(int64_t));
    if (!vr || !vi) { free(vr); free(vi); return -1; }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t sidx = spt35_vec_addr(s_off, real_packed_in ? (i >> 1) : i, si) & (s_cap - 1u);
        int64_t r = real_packed_in ? (int64_t)((i & 1u) ? s_im[sidx] : s_re[sidx])
                  : ((ip_pack == 1u) ? (int64_t)s_im[sidx] : (int64_t)s_re[sidx]);
        int64_t m = in_cmplx ? (int64_t)s_im[sidx] : 0LL;

        /* Stage 1 */
        if (s1 == 1u) { /* abs */
            r = r < 0 ? -r : r;
            m = m < 0 ? -m : m;
        } else if (s1 == 2u) { /* mag (exact 2-segment silicon formula) */
            r = (int64_t)spt35_vmt_mag((int32_t)r, (int32_t)m);
            m = 0;
        } else if (s1 == 3u) { /* conj */
            m = -m;
        }
        vr[i] = r;
        vi[i] = m;
    }

    /* Stage 2 */
    if (s2 == 1u) { /* shift from WR */
        int sh = (int)spt35_sext(c->wr[extra & 0x3Fu] & 0x3FULL, 6u);
        for (uint32_t i = 0; i < n; i++) {
            if (sh >= 0) {
                int64_t sc = (int64_t)(1ULL << (unsigned)sh);
                vr[i] *= sc;
                vi[i] *= sc;
            } else {
                unsigned rsh = (unsigned)(-sh);
                vr[i] = spt35_asr64(vr[i], rsh);
                vi[i] = spt35_asr64(vi[i], rsh);
            }
            if (op_pack) vi[i] = 0;
        }
    } else if (s2 == 2u) { /* wr_off */
        uint64_t ov = c->wr[extra & 0x3Fu];
        int64_t or_ = spt35_sext(ov & 0xFFFFFFULL, 24u);
        int64_t oi_ = spt35_sext((ov >> 24) & 0xFFFFFFULL, 24u);
        for (uint32_t i = 0; i < n; i++) {
            vr[i] += or_;
            if (in_cmplx) vi[i] += oi_;
        }
    } else if (s2 == 3u) { /* imm_off */
        int64_t or_ = spt35_sext(extra, 16u);
        int64_t oi_ = spt35_sext(imdt, 16u);
        for (uint32_t i = 0; i < n; i++) {
            vr[i] += or_;
            if (in_cmplx) vi[i] += oi_;
        }
    } else if (s2 == 4u || s2 == 7u) { /* vec_add / vec_sub */
        int32_t *v2_re = NULL, *v2_im = NULL;
        uint32_t v2_off = 0, v2_cap = 0;
        if (spt35_bank_ptrs(c, extra, &v2_re, &v2_im, &v2_off, &v2_cap) == 0) {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t idx2 = (v2_off + i) & (v2_cap - 1u);
                if (s2 == 7u) {
                    vr[i] -= v2_re[idx2];
                    if (in_cmplx) vi[i] -= v2_im[idx2];
                } else {
                    vr[i] += v2_re[idx2];
                    if (in_cmplx) vi[i] += v2_im[idx2];
                }
            }
        }
    } else if (s2 == 5u) { /* per-element signed 6-bit vector shift from OPRAM/TRAM */
        int32_t *v2_re = NULL, *v2_im = NULL;
        uint32_t v2_off = 0, v2_cap = 0;
        if (spt35_bank_ptrs(c, extra, &v2_re, &v2_im, &v2_off, &v2_cap) == 0) {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t idx2 = (v2_off + i) & (v2_cap - 1u);
                int sh = (int)spt35_sext((uint64_t)(uint32_t)v2_re[idx2] & 0x3FULL, 6u);
                if (sh >= 0) {
                    int64_t sc = (int64_t)(1ULL << (unsigned)sh);
                    vr[i] *= sc;
                    vi[i] *= sc;
                } else {
                    unsigned rsh = (unsigned)(-sh);
                    vr[i] = spt35_asr64(vr[i], rsh);
                    vi[i] = spt35_asr64(vi[i], rsh);
                }
                if (op_pack) vi[i] = 0;
            }
        }
    } else if (s2 == 6u) { /* CORDIC vectoring-mode atan2(im, re) in Q3.20 radians */
        unsigned iters = extra & 0x1Fu;
        for (uint32_t i = 0; i < n; i++) {
            vr[i] = (int64_t)spt35_vmt_atan2_q20((int32_t)vr[i], (int32_t)vi[i], iters);
            vi[i] = 0;
        }
    }

    /* Stage 3: sum_sq2s3 */
    if (s3) {
        if (rst) c->vmt_sum = 0;
        for (uint32_t i = 0; i < n; i++)
            c->vmt_sum += vr[i];
        uint64_t mv = c->wr[wr_addr & 0x3Fu];
        int64_t mul_s = spt35_sext(mv & 0xFFFFULL, 16u);
        unsigned exp_n = (unsigned)((mv >> 24) & 0x3Fu);
        int32_t res = spt35_sat24(spt35_asr64(c->vmt_sum * mul_s, exp_n));
        spt35_cell_write48(c, dst_addr, (uint64_t)((uint32_t)res & 0xFFFFFFu));
    } else {
        int32_t *d_re, *d_im;
        uint32_t d_off, d_cap;
        if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) {
            free(vr); free(vi);
            return -1;
        }
        if (op_pack && !in_cmplx) {
            for (uint32_t i = 0; i + 1u < n; i += 2u) {
                uint32_t didx = spt35_vec_addr(d_off, i >> 1, di) & (d_cap - 1u);
                d_re[didx] = spt35_sat24(vr[i]);
                d_im[didx] = spt35_sat24(vr[i + 1u]);
            }
        } else {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t didx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
                d_re[didx] = spt35_sat24(vr[i]);
                d_im[didx] = spt35_sat24(vi[i]);
            }
        }
    }

    free(vr);
    free(vi);
    return 0;
}

/* ---- SCP / FIR (opcodes 0x2A, 0x29) ---- */

static int exec_scp_fir(spt35_core *c, const spt35_insn *in, int is_fir,
                        int32_t src_adj, int32_t dst_adj, int32_t coef_adj) {
    unsigned in_cmplx = (unsigned)spt35_bits(in, 121, 121);
    unsigned cmode    = (unsigned)spt35_bits(in, 120, 119); /* 0=cmplx, 2=im, 3=re */
    uint32_t taps     = (uint32_t)spt35_bits(in, 115, 112);
    if (taps == 0u) taps = 16u; /* direct 4-bit field: 1..15, 0 encodes 16 taps */
    unsigned ima      = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n        = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t coef_addr= (uint32_t)spt35_bits(in, 63, 48);
    uint32_t si       = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di       = (uint32_t)spt35_bits(in, 39, 32);
    unsigned sh_code  = (unsigned)spt35_bits(in, 6, 4);
    unsigned pre_sh   = SHFT_LUT[sh_code];

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u;
    src_addr  = (uint32_t)((int32_t)src_addr  + src_adj)  & 0xFFFFu;
    dst_addr  = (uint32_t)((int32_t)dst_addr  + dst_adj)  & 0xFFFFu;
    coef_addr = (uint32_t)((int32_t)coef_addr + coef_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    int32_t *s_re, *s_im, *d_re, *d_im, *c_re, *c_im;
    uint32_t s_off, s_cap, d_off, d_cap, c_off, c_cap;
    if (spt35_bank_ptrs(c, src_addr,  &s_re, &s_im, &s_off, &s_cap) != 0) return -1;
    if (spt35_bank_ptrs(c, dst_addr,  &d_re, &d_im, &d_off, &d_cap) != 0) return -1;
    if (spt35_bank_ptrs(c, coef_addr, &c_re, &c_im, &c_off, &c_cap) != 0) return -1;

    /* Hardware shift after Q2 tap accumulation: 2 (Q2->Q0) + ceil(log2(taps)) */
    unsigned tap_sh = 0u;
    while ((1u << tap_sh) < taps) tap_sh++;
    unsigned out_sh = 2u + tap_sh;

    if (!is_fir) {
        /* SCP: non-overlapping blocks of `taps` elements -> n / taps outputs */
        uint32_t n_out = n / taps;
        for (uint32_t o = 0; o < n_out; o++) {
            int64_t acc_r = 0, acc_i = 0;
            for (uint32_t t = 0; t < taps; t++) {
                uint32_t sidx = spt35_vec_addr(s_off, o * taps + t, si) & (s_cap - 1u);
                uint32_t cidx = (c_off + t) & (c_cap - 1u);
                int64_t pre_scale = (int64_t)(1ULL << pre_sh);
                int64_t xr = (int64_t)s_re[sidx] * pre_scale;
                int64_t xi = in_cmplx ? ((int64_t)s_im[sidx] * pre_scale) : 0LL;
                int64_t wr = (cmode == 2u) ? (int64_t)c_im[cidx] : (int64_t)c_re[cidx];
                int64_t wi = (cmode == 0u) ? (int64_t)c_im[cidx] : 0LL;
                int64_t pr, pi;
                if (cmode == 0u) {
                    spt35_cmul_q2(xr, xi, wr, wi, &pr, &pi);
                } else {
                    pr = spt35_rha0(xr * wr, 13u);
                    pi = in_cmplx ? spt35_rha0(xi * wr, 13u) : 0LL;
                }
                acc_r += pr;
                acc_i += pi;
            }
            uint32_t didx = spt35_vec_addr(d_off, o, di) & (d_cap - 1u);
            d_re[didx] = spt35_sat24(spt35_rha0(acc_r, out_sh));
            d_im[didx] = in_cmplx ? spt35_sat24(spt35_rha0(acc_i, out_sh)) : 0;
        }
    } else {
        /* FIR: sliding window of `taps` elements across `n` inputs */
        int32_t *out_r = (int32_t *)malloc((size_t)(n ? n : 1u) * sizeof(int32_t));
        int32_t *out_i = (int32_t *)malloc((size_t)(n ? n : 1u) * sizeof(int32_t));
        if (!out_r || !out_i) { free(out_r); free(out_i); return -1; }
        for (uint32_t o = 0; o < n; o++) {
            int64_t acc_r = 0, acc_i = 0;
            for (uint32_t t = 0; t < taps; t++) {
                if (o + t >= n) break;
                uint32_t sidx = spt35_vec_addr(s_off, o + t, si) & (s_cap - 1u);
                uint32_t cidx = (c_off + t) & (c_cap - 1u);
                int64_t pre_scale = (int64_t)(1ULL << pre_sh);
                int64_t xr = (int64_t)s_re[sidx] * pre_scale;
                int64_t xi = in_cmplx ? ((int64_t)s_im[sidx] * pre_scale) : 0LL;
                int64_t wr = (cmode == 2u) ? (int64_t)c_im[cidx] : (int64_t)c_re[cidx];
                int64_t wi = (cmode == 0u) ? (int64_t)c_im[cidx] : 0LL;
                int64_t pr, pi;
                if (cmode == 0u) spt35_cmul_q2(xr, xi, wr, wi, &pr, &pi);
                else { pr = spt35_rha0(xr * wr, 13u); pi = in_cmplx ? spt35_rha0(xi * wr, 13u) : 0LL; }
                acc_r += pr;
                acc_i += pi;
            }
            out_r[o] = spt35_sat24(spt35_rha0(acc_r, out_sh));
            out_i[o] = in_cmplx ? spt35_sat24(spt35_rha0(acc_i, out_sh)) : 0;
        }
        for (uint32_t o = 0; o < n; o++) {
            uint32_t didx = spt35_vec_addr(d_off, o, di) & (d_cap - 1u);
            d_re[didx] = out_r[o];
            d_im[didx] = out_i[o];
        }
        free(out_r);
        free(out_i);
    }
    return 0;
}

/* ---- HIST (opcode 0x24) ---- */

static int exec_hist(spt35_core *c, const spt35_insn *in,
                     int32_t src_adj, int32_t dst_adj) {
    unsigned hmode    = (unsigned)spt35_bits(in, 117, 116); /* 0=read_store, 1=read, 2=acc, 3=store */
    unsigned bin_sz   = (unsigned)spt35_bits(in, 115, 114); /* 0=16/24, 1=32, 2=64 */
    unsigned pack_en  = (unsigned)spt35_bits(in, 111, 110); /* 0=real, 1=im, 2=pack(2 per cell) */
    uint32_t n        = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t si       = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di       = (uint32_t)spt35_bits(in, 39, 32);
    unsigned nbins    = (bin_sz == 2u) ? 64u : ((bin_sz == 1u) ? 32u : 16u);

    if (n == 0u) n = 8192u;
    src_addr = (uint32_t)((int32_t)src_addr + src_adj) & 0xFFFFu;
    dst_addr = (uint32_t)((int32_t)dst_addr + dst_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    if (hmode == 0u || hmode == 1u)
        memset(c->hist_acc, 0, sizeof(c->hist_acc));

    if (hmode != 3u) {
        int32_t *s_re, *s_im;
        uint32_t s_off, s_cap;
        if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t val;
            if (pack_en == 2u) {
                uint32_t sidx = spt35_vec_addr(s_off, i >> 1, si) & (s_cap - 1u);
                val = (uint32_t)((i & 1u) ? s_im[sidx] : s_re[sidx]) & 0xFFFFu;
            } else {
                uint32_t sidx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
                val = (uint32_t)((pack_en == 1u) ? s_im[sidx] : s_re[sidx]) & 0xFFFFu;
            }
            unsigned bin = (val >> 8);
            if (bin >= nbins) bin = nbins - 1u;
            c->hist_acc[bin]++;
        }
    }

    if (hmode == 0u || hmode == 3u) {
        int32_t *d_re, *d_im;
        uint32_t d_off, d_cap;
        if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) return -1;
        /* Store 64 bins packed 2 per OPRAM cell: cell[b].re = bin[2b], cell[b].im = bin[2b+1].
         * When DMA'd out via .16cmplx (im first, re second), this naturally produces
         * the hardware-exact pair-swapped ncc_hist_out.dat! */
        for (unsigned b = 0; b < nbins; b += 2u) {
            uint32_t didx = spt35_vec_addr(d_off, b >> 1, di) & (d_cap - 1u);
            d_re[didx] = (int32_t)c->hist_acc[b];
            d_im[didx] = (int32_t)c->hist_acc[b + 1u];
        }
    }
    return 0;
}

/* ---- MAXS (opcode 0x27) ---- */

static int exec_maxs(spt35_core *c, const spt35_insn *in,
                     int32_t src_adj, int32_t dst_adj,
                     int in_rpt, uint32_t rpt_idx) {
    unsigned pre       = (unsigned)spt35_bits(in, 119, 118);
    unsigned in_tag    = (unsigned)spt35_bits(in, 116, 116);
    unsigned mode      = (unsigned)spt35_bits(in, 115, 114); /* 0=gm, 1=lm, 2=lmth, 3=th */
    unsigned cyc_ext   = (unsigned)spt35_bits(in, 113, 113);
    unsigned in_pack   = (unsigned)spt35_bits(in, 111, 110);
    unsigned ima       = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n         = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr  = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr  = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t si        = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di        = (uint32_t)spt35_bits(in, 39, 32);
    unsigned thld_ge   = (unsigned)spt35_bits(in, 22, 22);
    unsigned out_mode  = (unsigned)spt35_bits(in, 21, 20); /* 0=bfld, 1=tag, 2=idx */
    uint32_t thr_addr  = (uint32_t)spt35_bits(in, 15, 0);

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u; /* RSDK MAX_VEC_SIZE = 0 encodes 8192 operands */
    uint32_t dst_base = dst_addr;
    src_addr = (uint32_t)((int32_t)src_addr + src_adj) & 0xFFFFu;
    dst_addr = (uint32_t)((int32_t)dst_addr + dst_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    int32_t *s_re, *s_im;
    uint32_t s_off, s_cap;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;

    int32_t *vals = (int32_t *)malloc((size_t)(n ? n : 1u) * sizeof(int32_t));
    uint8_t *tags = (uint8_t *)malloc((size_t)(n ? n : 1u));
    if (!vals || !tags) { free(vals); free(tags); return -1; }

    int packed_real = (in_pack == 2u && pre != 2u);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t sidx = spt35_vec_addr(s_off, packed_real ? (i >> 1) : i, si) & (s_cap - 1u);
        int32_t raw = packed_real ? ((i & 1u) ? s_im[sidx] : s_re[sidx])
                    : ((in_pack == 1u) ? s_im[sidx] : s_re[sidx]);
        if (in_tag) {
            tags[i] = (uint8_t)(((uint32_t)raw >> 23) & 1u);
            vals[i] = raw & 0xFFFF;
        } else {
            tags[i] = 1u;
            if (pre == 1u)      vals[i] = raw < 0 ? -raw : raw;
            else if (pre == 2u) vals[i] = spt35_vmt_mag(s_re[sidx], s_im[sidx]);
            else                vals[i] = raw;
        }
    }

    if (mode == 0u) {
        /* Global maximum -> dst cell (re=max_val, im=max_idx) */
        c->spr_maxs_cnt = (n > 0u) ? 1u : 0u;
        uint32_t best_i = 0;
        int32_t  best_v = n ? vals[0] : 0;
        for (uint32_t i = 1; i < n; i++) {
            if (vals[i] > best_v) {
                best_v = vals[i];
                best_i = i;
            }
        }
        uint64_t packed = (((uint64_t)best_i & 0xFFFFFFULL) << 24)
                        | ((uint64_t)(uint32_t)best_v & 0xFFFFFFULL);
        if (in_rpt && dst_base >= 0x4000u) {
            /* Under REPEAT, MAXS.GM packs consecutive scalar results across slices
             * of each OPRAM/TRAM column (advancing columns by dest_add_inc `di`),
             * regardless of whether rpt_addr_incr1 is coded as 1 or 8 (MEM_SLICES). */
            int32_t *d_re = NULL, *d_im = NULL;
            uint32_t d_off = 0, d_cap = 0;
            if (spt35_bank_ptrs(c, dst_base, &d_re, &d_im, &d_off, &d_cap) == 0) {
                uint32_t didx = spt35_vec_addr(d_off, rpt_idx, di) & (d_cap - 1u);
                d_re[didx] = (int32_t)spt35_sext(packed & 0xFFFFFFULL, 24u);
                d_im[didx] = (int32_t)spt35_sext((packed >> 24) & 0xFFFFFFULL, 24u);
            } else {
                spt35_cell_write48(c, dst_addr, packed);
            }
        } else {
            spt35_cell_write48(c, dst_addr, packed);
        }
        free(vals); free(tags);
        return 0;
    }

    /* Local maximum / threshold modes (lm, lmth, th) */
    int32_t thr = 0;
    if (mode == 2u || mode == 3u) {
        thr = (int32_t)spt35_sext(spt35_cell_read48(c, thr_addr) & 0xFFFFFFULL, 24u);
    }

    uint8_t *hit = (uint8_t *)calloc((size_t)(n ? n : 1u), 1u);
    if (!hit) { free(vals); free(tags); return -1; }

    uint32_t hit_cnt = 0u;
    for (uint32_t i = 0; i < n; i++) {
        int32_t cv = vals[i];
        int ok = tags[i] ? 1 : 0;
        if (ok && (mode == 1u || mode == 2u)) {
            int32_t lv = (i > 0u) ? vals[i - 1u] : (cyc_ext ? vals[n - 1u] : 0);
            int32_t rv = (i + 1u < n) ? vals[i + 1u] : (cyc_ext ? vals[0] : 0);
            /* Exact silicon tie-breaking: strict > left, >= right */
            if (!(cv > lv && cv >= rv))
                ok = 0;
        }
        if (ok && (mode == 2u || mode == 3u)) {
            if (thld_ge ? !(cv >= thr) : !(cv > thr))
                ok = 0;
        }
        hit[i] = (uint8_t)ok;
        if (ok) hit_cnt++;
    }
    c->spr_maxs_cnt = hit_cnt;

    int32_t *d_re, *d_im;
    uint32_t d_off, d_cap;
    if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) {
        free(vals); free(tags); free(hit);
        return -1;
    }

    if (out_mode == 1u) {
        /* .tag output: value in bits [15:0], peak tag in bit 23 (sign-extended 0xFF80xxxx) */
        if (packed_real) {
            for (uint32_t i = 0; i + 1u < n; i += 2u) {
                uint32_t didx = spt35_vec_addr(d_off, i >> 1, di) & (d_cap - 1u);
                uint64_t r0 = (uint64_t)(vals[i]      & 0xFFFF) | (hit[i]      ? (1ULL << 23) : 0ULL);
                uint64_t r1 = (uint64_t)(vals[i + 1u] & 0xFFFF) | (hit[i + 1u] ? (1ULL << 23) : 0ULL);
                d_re[didx] = (int32_t)spt35_sext(r0, 24u);
                d_im[didx] = (int32_t)spt35_sext(r1, 24u);
            }
        } else {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t didx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
                uint64_t r0 = (uint64_t)(vals[i] & 0xFFFF) | (hit[i] ? (1ULL << 23) : 0ULL);
                d_re[didx] = (int32_t)spt35_sext(r0, 24u);
                d_im[didx] = 0;
            }
        }
    } else if (out_mode == 0u) {
        /* .bfld output: pack 32 peak bits per OPRAM cell (re=bits[15:0], im=bits[31:16])
         * -> .16cmplx writes [im, re] = standard 32-bit word with bit (r%32) for range r! */
        uint32_t n_words = (n + 31u) >> 5;
        for (uint32_t w = 0; w < n_words; w++) {
            uint32_t word = 0u;
            for (uint32_t b = 0; b < 32u; b++) {
                uint32_t idx = w * 32u + b;
                if (idx < n && hit[idx])
                    word |= (1u << b);
            }
            uint32_t didx = spt35_vec_addr(d_off, w, di) & (d_cap - 1u);
            d_re[didx] = (int32_t)(word & 0xFFFFu);
            d_im[didx] = (int32_t)((word >> 16) & 0xFFFFu);
        }
    } else {
        /* .idx output: list of peak indices */
        uint32_t k = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (hit[i]) {
                uint32_t didx = spt35_vec_addr(d_off, k++, di) & (d_cap - 1u);
                d_re[didx] = (int32_t)i;
                d_im[didx] = vals[i];
            }
        }
    }

    free(vals);
    free(tags);
    free(hit);
    return 0;
}

/* ---- SORT (opcodes 0x1D / 0x2D) ---- */

static int cmp_i32_asc(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static int exec_sort(spt35_core *c, const spt35_insn *in,
                     int32_t src_adj, int32_t dst_adj) {
    unsigned thr_idx  = (unsigned)spt35_bits(in, 115, 112);
    unsigned ip_pack  = (unsigned)spt35_bits(in, 111, 110);
    unsigned ima      = (unsigned)spt35_bits(in, 109, 109);
    unsigned ss_code  = (unsigned)spt35_bits(in, 17, 16);
    uint32_t set_sz   = (ss_code == 2u) ? 16u : ((ss_code == 1u) ? 8u : 4u);
    uint32_t n        = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t si       = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di       = (uint32_t)spt35_bits(in, 39, 32);
    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u;
    src_addr = (uint32_t)((int32_t)src_addr + src_adj) & 0xFFFFu;
    dst_addr = (uint32_t)((int32_t)dst_addr + dst_adj) & 0xFFFFu;
    if (si == 0u) si = 1u;
    if (di == 0u) di = 1u;

    int32_t *s_re, *s_im, *d_re, *d_im;
    uint32_t s_off, s_cap, d_off, d_cap;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0) return -1;
    if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0) return -1;

    int packed = (ip_pack == 2u);
    int32_t *vals = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *outs = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!vals || !outs) { free(vals); free(outs); return -1; }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t sidx = spt35_vec_addr(s_off, packed ? (i >> 1) : i, si) & (s_cap - 1u);
        vals[i] = packed ? ((i & 1u) ? s_im[sidx] : s_re[sidx])
                         : ((ip_pack == 1u) ? s_im[sidx] : s_re[sidx]);
    }

    int32_t buf[16];
    if (thr_idx > 0u) {
        /* Sliding-window order statistic (OS-CFAR): pick thr_idx-th sorted sample per block */
        uint32_t pick = (thr_idx < set_sz) ? thr_idx : (set_sz - 1u);
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t k = 0; k < set_sz; k++)
                buf[k] = (i + k < n) ? vals[i + k] : vals[n - 1u];
            qsort(buf, set_sz, sizeof(int32_t), cmp_i32_asc);
            outs[i] = buf[pick];
        }
    } else {
        for (uint32_t base = 0; base + set_sz <= n; base += set_sz) {
            for (uint32_t k = 0; k < set_sz; k++) buf[k] = vals[base + k];
            qsort(buf, set_sz, sizeof(int32_t), cmp_i32_asc);
            for (uint32_t k = 0; k < set_sz; k++) outs[base + k] = buf[k];
        }
    }

    if (packed) {
        for (uint32_t i = 0; i + 1u < n; i += 2u) {
            uint32_t didx = spt35_vec_addr(d_off, i >> 1, di) & (d_cap - 1u);
            d_re[didx] = outs[i];
            d_im[didx] = outs[i + 1u];
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t didx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            d_re[didx] = outs[i];
            d_im[didx] = 0;
        }
    }
    free(vals);
    free(outs);
    return 0;
}

/* ---- Top-level single-instruction dispatcher (with hardware REPEAT support) ---- */

static int exec_vector_op(spt35_core *c, const spt35_insn *in,
                          int32_t a0, int32_t a1, int32_t a2,
                          int in_rpt, uint32_t rpt_idx) {
    switch (in->opcode) {
    case SPT35_OP_RDX4:   return exec_rdx4(c, in, 0, a0, a1, a2);
    case SPT35_OP_IRDX4:  return exec_rdx4(c, in, 1, a0, a1, a2);
    case SPT35_OP_RDX2:   return exec_rdx2(c, in, 0, a0, a1, a2);
    case SPT35_OP_IRDX2:  return exec_rdx2(c, in, 1, a0, a1, a2);
    case SPT35_OP_WIN:    return exec_win(c, in, a0, a1, a2);
    case SPT35_OP_COPY:   return spt35_exec_copy(c, in, a0, a1, a2);
    case SPT35_OP_VMT:    return exec_vmt(c, in, a0, a1);
    case SPT35_OP_SCP:    return exec_scp_fir(c, in, 0, a0, a1, a2);
    case SPT35_OP_FIR:    return exec_scp_fir(c, in, 1, a0, a1, a2);
    case SPT35_OP_HIST:   return exec_hist(c, in, a0, a1);
    case SPT35_OP_MAXS:   return exec_maxs(c, in, a0, a1, in_rpt, rpt_idx);
    case SPT35_OP_PDMA:   return spt35_exec_pdma(c, in, a0, a1);
    case SPT35_OP_SORT:
    case SPT35_OP_SORT2D: return exec_sort(c, in, a0, a1);
    default:              return -2;
    }
}

int spt35_exec_one(spt35_core *c, const spt35_insn *in, uint32_t *next_pc,
                   spt35_stop *stop_reason) {
    *next_pc = c->pc + 16u;
    *stop_reason = SPT35_STOP_BUDGET; /* sentinel: keep running */

    switch (in->opcode) {
    case SPT35_OP_STOP:
        if (c->active_thread != 0u) {
            /* Sub-thread stop: rejoin main command sequencer at next instruction */
            c->active_thread = 0u;
            return 0;
        }
        *stop_reason = SPT35_STOP_OK;
        return 0;

    case SPT35_OP_SET: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned ima  = (unsigned)spt35_bits(in, 109, 109);
        uint32_t src  = (uint32_t)spt35_bits(in, 95, 80);
        uint32_t dst  = (uint32_t)spt35_bits(in, 79, 64);
        uint64_t imm  = spt35_bits(in, 47, 0);
        if (mode == 0u) {
            spt35_cell_write48(c, dst, imm);
        } else if (ima) {
            uint64_t iv = c->wr[src & 0x3Fu];
            uint32_t s_a = (uint32_t)((iv >> 24) & 0xFFFFu);
            uint32_t d_a = (uint32_t)(iv & 0xFFFFu);
            spt35_cell_write48(c, d_a, spt35_cell_read48(c, s_a));
        } else {
            spt35_cell_write48(c, dst, spt35_cell_read48(c, src));
        }
        return 0;
    }

    case SPT35_OP_GET: {
        unsigned ima = (unsigned)spt35_bits(in, 109, 109);
        uint32_t src = (uint32_t)spt35_bits(in, 95, 80);
        uint32_t dst = (uint32_t)spt35_bits(in, 79, 64);
        if (ima) {
            uint64_t iv = c->wr[src & 0x3Fu];
            uint32_t m_a = (uint32_t)((iv >> 24) & 0xFFFFu);
            uint32_t d_w = (uint32_t)(iv & 0xFFFFu);
            spt35_cell_write48(c, d_w, spt35_cell_read48(c, m_a));
        } else {
            spt35_cell_write48(c, dst, spt35_cell_read48(c, src));
        }
        return 0;
    }

    case SPT35_OP_ADD:
    case SPT35_OP_SUB: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned sh   = (unsigned)spt35_bits(in, 120, 120);
        unsigned mod  = (unsigned)spt35_bits(in, 100, 96);
        uint32_t src  = (uint32_t)spt35_bits(in, 95, 80);
        uint32_t dst  = (uint32_t)spt35_bits(in, 79, 64);
        uint32_t src2 = (uint32_t)spt35_bits(in, 63, 48);
        uint64_t lhs  = spt35_cell_read48(c, src);
        uint64_t rhs  = (mode == 0u) ? spt35_bits(in, 47, 0) : spt35_cell_read48(c, src2);

        uint32_t lre = (uint32_t)(lhs & 0xFFFFFFULL);
        uint32_t lim = (uint32_t)((lhs >> 24) & 0xFFFFFFULL);
        uint32_t rre = (uint32_t)(rhs & 0xFFFFFFULL);
        uint32_t rim = (uint32_t)((rhs >> 24) & 0xFFFFFFULL);
        uint32_t ore, oim;
        if (in->opcode == SPT35_OP_ADD) {
            ore = (lre + rre) & 0xFFFFFFu;
            oim = (lim + rim) & 0xFFFFFFu;
        } else {
            ore = (lre - rre) & 0xFFFFFFu;
            oim = (lim - rim) & 0xFFFFFFu;
        }
        if (sh) {
            ore = (ore << 1) & 0xFFFFFFu;
            oim = (oim << 1) & 0xFFFFFFu;
        }
        if (mod > 0u && mod < 24u) {
            uint32_t mm = (1u << mod) - 1u;
            ore &= mm;
            oim &= mm;
        }
        spt35_cell_write48(c, dst, ((uint64_t)oim << 24) | ore);
        return 0;
    }

    case SPT35_OP_CMP: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        uint32_t src  = (uint32_t)spt35_bits(in, 95, 80);
        uint32_t dst  = (uint32_t)spt35_bits(in, 79, 64);
        uint32_t src2 = (uint32_t)spt35_bits(in, 63, 48);
        uint64_t lhs  = spt35_cell_read48(c, src);
        uint64_t rhs  = (mode == 0u) ? spt35_bits(in, 47, 0) : spt35_cell_read48(c, src2);
        int32_t are = (int32_t)spt35_sext(lhs & 0xFFFFFFULL, 24u);
        int32_t aim = (int32_t)spt35_sext((lhs >> 24) & 0xFFFFFFULL, 24u);
        int32_t bre = (int32_t)spt35_sext(rhs & 0xFFFFFFULL, 24u);
        int32_t bim = (int32_t)spt35_sext((rhs >> 24) & 0xFFFFFFULL, 24u);
        uint64_t flags = 0;
        if (are == bre) flags |= (1ULL << 0);
        if (are <= bre) flags |= (1ULL << 1);
        if (are <  bre) flags |= (1ULL << 2);
        if (are >= bre) flags |= (1ULL << 3);
        if (are >  bre) flags |= (1ULL << 4);
        if (aim == bim) flags |= (1ULL << 5);
        if (aim <= bim) flags |= (1ULL << 6);
        if (aim <  bim) flags |= (1ULL << 7);
        if (aim >= bim) flags |= (1ULL << 8);
        if (aim >  bim) flags |= (1ULL << 9);
        spt35_cell_write48(c, dst, flags);
        return 0;
    }

    case SPT35_OP_SEL: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned wr   = (unsigned)spt35_bits(in, 85, 80);
        uint32_t dst  = (uint32_t)spt35_bits(in, 79, 64);
        uint32_t s2   = (uint32_t)spt35_bits(in, 63, 48);
        uint32_t s3   = (uint32_t)spt35_bits(in, 47, 32);
        uint32_t s1   = (uint32_t)spt35_bits(in, 31, 16);
        uint64_t fv   = c->wr[wr & 0x3Fu];
        if (mode) {
            /* 3-way compare select: bit0/5=EQ(s2), bit2/7=LT(s1), bit4/9=GT(s3) */
            unsigned sh = spt35_bits(in, 120, 120) ? 5u : 0u;
            uint32_t chosen = s2;
            if ((fv >> (sh + 2u)) & 1ULL)      chosen = s1;
            else if ((fv >> (sh + 4u)) & 1ULL) chosen = s3;
            spt35_cell_write48(c, dst, spt35_cell_read48(c, chosen));
        } else {
            unsigned bit = (unsigned)spt35_bits(in, 120, 117);
            int cond = (int)((fv >> bit) & 1ULL);
            spt35_cell_write48(c, dst, spt35_cell_read48(c, cond ? s1 : s3));
        }
        return 0;
    }

    case SPT35_OP_JUMP: {
        unsigned cond = (unsigned)spt35_bits(in, 121, 121);
        unsigned sel  = (unsigned)spt35_bits(in, 120, 117);
        unsigned wr   = (unsigned)spt35_bits(in, 85, 80);
        int32_t  rel  = (int32_t)spt35_bits(in, 63, 32);
        int take = (!cond) || (((c->wr[wr & 0x3Fu] >> sel) & 1ULL) != 0ULL);
        if (take)
            *next_pc = c->pc + (uint32_t)rel;
        return 0;
    }

    case SPT35_OP_LOOP: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        uint32_t cnt  = mode ? (uint32_t)(c->wr[spt35_bits(in, 85, 80) & 0x3Fu] & 0xFFFFFFULL)
                             : (uint32_t)spt35_bits(in, 111, 96);
        if (c->loop_sp >= SPT35_MAX_LOOP_DEPTH)
            return -1;
        c->loops[c->loop_sp].body_pc   = c->pc + 16u;
        c->loops[c->loop_sp].remaining = cnt;
        c->loop_sp++;
        return 0;
    }

    case SPT35_OP_NEXT: {
        if (c->loop_sp <= 0)
            return -1;
        spt35_loop_frame *top = &c->loops[c->loop_sp - 1];
        if (top->remaining > 1u) {
            top->remaining--;
            *next_pc = top->body_pc;
        } else {
            c->loop_sp--;
        }
        return 0;
    }

    case SPT35_OP_REPEAT: {
        c->rpt.active = 1;
        c->rpt.count  = (uint32_t)spt35_bits(in, 108, 96);
        c->rpt.inc[0] = (int32_t)spt35_bits(in, 63, 48);
        c->rpt.inc[1] = (int32_t)spt35_bits(in, 47, 32);
        c->rpt.inc[2] = (int32_t)spt35_bits(in, 31, 16);
        c->rpt.inc[3] = (int32_t)spt35_bits(in, 15, 0);
        return 0;
    }

    case SPT35_OP_SYNC:
    case SPT35_OP_WATCHDOG:
        return 0;

    case SPT35_OP_THREAD:
        c->active_thread = (uint8_t)spt35_bits(in, 3, 0);
        return 0;

    case SPT35_OP_EVT: {
        int lvl = (int)spt35_bits(in, 121, 121);
        s32r_ev_type tp = (s32r_ev_type)spt35_bits(in, 120, 119);
        uint32_t ev = (uint32_t)spt35_bits(in, 114, 112);
        if (ev == 0u) ev = (uint32_t)spt35_bits(in, 98, 96);
        c->stats.events++;
        if (c->cb.on_evt && c->cb.on_evt(c, c->cb.opaque, tp, lvl, ev) != 0)
            *stop_reason = SPT35_STOP_HOOK;
        return 0;
    }

    case SPT35_OP_WAIT: {
        s32r_ev_type tp = (s32r_ev_type)spt35_bits(in, 120, 119);
        uint32_t ev = (uint32_t)spt35_bits(in, 102, 96);
        c->stats.waits++;
        if (c->cb.on_wait && c->cb.on_wait(c, c->cb.opaque, tp, ev) != 0) {
            *stop_reason = SPT35_STOP_WAIT;
            *next_pc = c->pc; /* resume at wait if paused */
        }
        return 0;
    }

    case SPT35_OP_DSP: {
        uint64_t cmd63 = spt35_bits(in, 62, 0);
        c->stats.dsp_calls++;
        if (c->cb.on_dsp && c->cb.on_dsp(c, c->cb.opaque, cmd63) != 0)
            *stop_reason = SPT35_STOP_HOOK;
        return 0;
    }

    default: {
        /* Vector / DMA opcodes honor active `repeat` prefix */
        if (c->rpt.active) {
            uint32_t cnt = c->rpt.count;
            int32_t i0 = c->rpt.inc[0], i1 = c->rpt.inc[1], i2 = c->rpt.inc[2];
            c->rpt.active = 0;
            for (uint32_t r = 0; r < cnt; r++) {
                int rc = exec_vector_op(c, in, (int32_t)r * i0, (int32_t)r * i1, (int32_t)r * i2, 1, r);
                if (rc != 0) return rc;
            }
            return 0;
        }
        return exec_vector_op(c, in, 0, 0, 0, 0, 0u);
    }
    }
}
