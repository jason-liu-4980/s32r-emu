/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 SPT 3.5 silicon-exact fixed-point arithmetic primitives.
 */

#include "spt35_arith.h"

#include <stdlib.h>
#include <string.h>

const uint8_t spt35_vmt_sq1_log2_lut256[256] = {
      0,   1,   3,   4,   6,   7,   8,  10,  11,  12,  14,  15,  17,  18,  19,  21,
     22,  23,  25,  26,  28,  29,  30,  32,  33,  34,  36,  37,  39,  40,  41,  43,
     44,  45,  47,  48,  49,  50,  52,  53,  54,  55,  56,  57,  59,  60,  61,  62,
     63,  64,  66,  67,  68,  69,  71,  72,  73,  74,  75,  76,  78,  79,  80,  81,
     82,  83,  85,  86,  87,  88,  90,  91,  92,  93,  94,  95,  96,  97,  98,  99,
    100, 101, 102, 103, 105, 106, 107, 108, 109, 110, 111, 112, 114, 115, 116, 117,
    118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133,
    134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
    150, 151, 152, 153, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164,
    165, 166, 167, 168, 168, 169, 170, 171, 172, 173, 174, 175, 175, 176, 177, 178,
    179, 180, 181, 182, 182, 183, 184, 185, 186, 187, 188, 189, 189, 190, 191, 192,
    193, 194, 195, 196, 196, 197, 198, 199, 200, 201, 202, 203, 203, 204, 205, 206,
    207, 208, 208, 209, 210, 211, 211, 212, 213, 214, 215, 216, 216, 217, 218, 219,
    220, 221, 221, 222, 223, 224, 224, 225, 226, 227, 227, 228, 229, 230, 230, 231,
    232, 233, 233, 234, 235, 236, 236, 237, 238, 239, 239, 240, 241, 242, 242, 243,
    244, 245, 245, 246, 247, 248, 248, 249, 250, 251, 251, 252, 253, 254, 254, 255
};

static inline int64_t i64_abs(int64_t v) {
    return v < 0 ? -v : v;
}

static inline unsigned u64_bitlen(uint64_t v) {
    if (v == 0u) return 0u;
    return 64u - (unsigned)__builtin_clzll(v);
}

void spt35_build_twiddle_qext(const int32_t *tram_re, const int32_t *tram_im,
                              uint32_t n, int32_t *tw_re, int32_t *tw_im) {
    const uint32_t n8 = n >> 3;
    const uint32_t n4 = n >> 2;
    tw_re[0] = 32767;
    tw_im[0] = 0;
    for (uint32_t r = 1u; r < n4; r++) {
        if (r <= n8) {
            tw_re[r] = tram_re[(r - 1u) * 8u];
            tw_im[r] = tram_im[(r - 1u) * 8u];
        } else {
            uint32_t r2 = n4 - r;
            tw_re[r] = -tram_im[(r2 - 1u) * 8u];
            tw_im[r] = -tram_re[(r2 - 1u) * 8u];
        }
    }
    for (uint32_t r = 0u; r < n4; r++) {
        tw_re[n4 + r]      =  tw_im[r];
        tw_im[n4 + r]      = -tw_re[r];
        tw_re[2u * n4 + r] = -tw_re[r];
        tw_im[2u * n4 + r] = -tw_im[r];
        tw_re[3u * n4 + r] = -tw_im[r];
        tw_im[3u * n4 + r] =  tw_re[r];
    }
    tw_re[n4]      =  0;      tw_im[n4]      = -32767;
    tw_re[2u * n4] = -32767;  tw_im[2u * n4] =  0;
    tw_re[3u * n4] =  0;      tw_im[3u * n4] =  32767;
}

int32_t spt35_vmt_mag(int32_t re, int32_t im) {
    int64_t ax = i64_abs((int64_t)re);
    int64_t ay = i64_abs((int64_t)im);
    int64_t mx = ax >= ay ? ax : ay;
    int64_t mn = ax >= ay ? ay : ax;
    int64_t s1 = (mx >> 1) + (mn >> 4);
    int64_t s2 = (53LL * mx + 37LL * mn) >> 7;
    return spt35_sat24(s1 >= s2 ? s1 : s2);
}

uint16_t spt35_vmt_sq1_real(int32_t s) {
    uint64_t sv = (uint64_t)i64_abs((int64_t)s);
    if (sv == 0u)
        return 0u;
    unsigned bl = u64_bitlen(sv);
    uint64_t sv12 = sv;
    if (bl > 12u) {
        unsigned sh = bl - 12u;
        sv12 = ((sv + (1ULL << (sh - 1u))) >> sh) << sh;
    }
    uint64_t sq = sv12 * sv12;
    unsigned e = u64_bitlen(sq) - 1u;
    uint32_t t8 = (e >= 8u)
                ? (uint32_t)((sq >> (e - 8u)) & 0xFFu)
                : (uint32_t)((sq << (8u - e)) & 0xFFu);
    return (uint16_t)((e << 8) | (uint32_t)spt35_vmt_sq1_log2_lut256[t8]);
}

/* CORDIC atan(2^-k) table in Q24 radians: round(atan(2^-k) * 2^24) for k = 0..23. */
static const int32_t CORDIC_ATAN_Q24[24] = {
    13176795, 7778716, 4110060, 2086331, 1047214, 524117, 262123, 131069,
       65536,   32768,   16384,    8192,    4096,   2048,   1024,    512,
         256,     128,      64,      32,      16,      8,      4,      2,
};

int32_t spt35_vmt_atan2_q20(int32_t re, int32_t im, unsigned iters) {
    if (re == 0 && im == 0)
        return 0;
    if (iters == 0u)
        iters = 20u;
    if (iters > 24u)
        iters = 24u;

    /* Fold into right half-plane (x >= 0) with exact Q24 +/-pi/2 offset */
    static const int64_t PI_HALF_Q24 = 26353589LL; /* round((pi/2) * 2^24) */
    int64_t x, y, z;
    if (re < 0) {
        if (im >= 0) {
            x = (int64_t)im;
            y = -(int64_t)re;
            z = PI_HALF_Q24;
        } else {
            x = -(int64_t)im;
            y = (int64_t)re;
            z = -PI_HALF_Q24;
        }
    } else {
        x = (int64_t)re;
        y = (int64_t)im;
        z = 0LL;
    }

    /* Upscale by 2^20 in int64_t so small integer inputs retain full 24-iter precision */
    x *= (int64_t)(1ULL << 20);
    y *= (int64_t)(1ULL << 20);

    for (unsigned k = 0u; k < iters && y != 0; k++) {
        int64_t dx = spt35_asr64(y, k);
        int64_t dy = spt35_asr64(x, k);
        if (y >= 0) {
            x += dx;
            y -= dy;
            z += (int64_t)CORDIC_ATAN_Q24[k];
        } else {
            x -= dx;
            y += dy;
            z -= (int64_t)CORDIC_ATAN_Q24[k];
        }
    }
    return spt35_sat24(spt35_rha0(z, 4u));
}

/*
 * SPT 3.5 DIT Radix-4 stage indexing:
 *
 * An N-point FFT (N = 4^R * 2^P, P in {0,1}) uses in-place-compatible Stockham /
 * stride-permuted DIT rounds:
 *   - Round 0 combines inputs separated by stride S = N/4 (groups of 4), with
 *     optional windowing (win_mode: 0=none, 1=cmplx, 2=real_im, 3=real_re) and
 *     pre-shift, outputting block stride G = 4 (or stored in digit-permuted
 *     layout matching the SPT 3.5 hardware ping-pong OPRAM schedule).
 *
 * Specifically, for N = 4^R * 2^P:
 *   Let sub_stride = N >> (2 * (round + 1))   (number of independent sub-FFTs per group)
 *       grp_len    = 1 << (2 * round)         (length of each already-transformed sub-DFT)
 *   At round r (0..R-1):
 *     Input is organized as [grp_len, 4, sub_stride]:
 *       outer k_lo in 0..grp_len-1  (already-computed low frequency digits, reversed)
 *       branch m   in 0..3          (4 time branches to combine in this round)
 *       inner t    in 0..sub_stride-1 (remaining uncombined time index)
 *     Twiddle index for branch m and frequency digit k_lo is:
 *       tw_idx = (m * k_lo * (N / (4 * grp_len))) & (N - 1)
 *     After pre-twiddle (or window in round 0) and radix-4 butterfly -> k_new in 0..3:
 *     Output is organized as [4 * grp_len, sub_stride] where new outer index is
 *     (k_new * grp_len + k_lo) — i.e., natural frequency order emerges directly
 *     after the final round (rdx4 for 4^R or rdx2 for 4^R * 2)!
 *
 * Wait: verify this against our proven 0-bit numpy tensor schedule!
 *   - Round 0 (grp_len=1, sub_stride=N/4):
 *       in[0, m, t] = x[m*(N/4) + t], out[k_new, t] -> shape [4, N/4]
 *   - Round 1 (grp_len=4, sub_stride=N/16):
 *       in[k0, m, t], tw = m * k0 * (N/16), out[k1*4 + k0, t] -> shape [16, N/16]
 *   - Round 2 (grp_len=16, sub_stride=N/64):
 *       in[k1*4+k0, m, t], tw = m * (k1*4+k0) * (N/64), out[k2*16+k1*4+k0, t] -> shape [64, N/64]
 *   - Final Round (if P=0: sub_stride=1 -> out[k, 0] = X[k] in NATURAL order!
 *                  if P=1: sub_stride=2 -> rdx2 combines t in {0,1} with
 *                          tw = t * k_lo, out[k_msb*(N/2) + k_lo] = X[k] in NATURAL order!)
 *
 * Notice how astonishingly clean this is:
 *   - Every round reads linear contiguous arrays of size N,
 *   - Produces natural frequency order X[0..N-1] at the end with ZERO extra bit-reversal,
 *   - Matches EVERY SINGLE multiplication, rounding, and twiddle index of our
 *     0-bit-verified 512-pt RFFT and 128-pt DFFT!
 */
uint32_t spt35_rdx4_dit_stage(const int32_t *src_re, const int32_t *src_im,
                              int32_t *dst_re, int32_t *dst_im,
                              uint32_t n, uint32_t round,
                              const int32_t *tw_re, const int32_t *tw_im,
                              const int32_t *win_re, const int32_t *win_im,
                              int win_mode, unsigned pre_shift,
                              int adptv, int adptv_23down, int inv) {
    if (n < 4u || (n & (n - 1u)) != 0u)
        return 0u;
    uint32_t grp_len = 1u << (2u * round);
    if (4u * grp_len > n)
        return 0u;
    uint32_t sub_stride = n / (4u * grp_len);
    uint32_t tw_step = sub_stride;
    uint32_t mask = n - 1u;

    int64_t *tmp_r = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int64_t *tmp_i = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    if (!tmp_r || !tmp_i) {
        free(tmp_r);
        free(tmp_i);
        return 0u;
    }

    int64_t max_abs = 0;

    for (uint32_t klo = 0u; klo < grp_len; klo++) {
        for (uint32_t t = 0u; t < sub_stride; t++) {
            int64_t ar[4], ai[4];
            for (uint32_t m = 0u; m < 4u; m++) {
                uint32_t in_idx = (klo * 4u + m) * sub_stride + t;
                int64_t xr = (int64_t)src_re[in_idx] * (1LL << pre_shift);
                int64_t xi = (int64_t)src_im[in_idx] * (1LL << pre_shift);

                if (round == 0u) {
                    if (win_mode == 3 && win_re) { /* .real_win_real_tram */
                        int64_t w = (int64_t)win_re[in_idx];
                        ar[m] = spt35_rha0(xr * w, 13u);
                        ai[m] = spt35_rha0(xi * w, 13u);
                    } else if (win_mode == 2 && win_im) { /* .real_win_im_tram */
                        int64_t w = (int64_t)win_im[in_idx];
                        ar[m] = spt35_rha0(xr * w, 13u);
                        ai[m] = spt35_rha0(xi * w, 13u);
                    } else if (win_mode == 1 && win_re && win_im) { /* .cmplx_win */
                        spt35_cmul_q2(xr, xi, (int64_t)win_re[in_idx], (int64_t)win_im[in_idx],
                                      &ar[m], &ai[m]);
                    } else {
                        /* No windowing: still passes through Q2 multiplier with W^0=(32767,0) */
                        ar[m] = spt35_rha0(xr * 32767LL, 13u);
                        ai[m] = spt35_rha0(xi * 32767LL, 13u);
                    }
                } else {
                    uint32_t tw_idx = (m * klo * tw_step) & mask;
                    int64_t wr = tw_re ? (int64_t)tw_re[tw_idx] : 32767LL;
                    int64_t wi = tw_im ? (int64_t)tw_im[tw_idx] : 0LL;
                    if (inv) wi = -wi;
                    spt35_cmul_q2(xr, xi, wr, wi, &ar[m], &ai[m]);
                }
            }

            /* Radix-4 butterfly on Q2 values:
             * Forward (inv=0): y1 = (a0-a2) - j(a1-a3), y3 = (a0-a2) + j(a1-a3)
             * Inverse (inv=1): y1 = (a0-a2) + j(a1-a3), y3 = (a0-a2) - j(a1-a3) */
            int64_t y_r[4], y_i[4];
            y_r[0] = ar[0] + ar[1] + ar[2] + ar[3];
            y_i[0] = ai[0] + ai[1] + ai[2] + ai[3];
            y_r[2] = ar[0] - ar[1] + ar[2] - ar[3];
            y_i[2] = ai[0] - ai[1] + ai[2] - ai[3];
            if (!inv) {
                y_r[1] = ar[0] - ar[2] + ai[1] - ai[3];
                y_i[1] = ai[0] - ai[2] - ar[1] + ar[3];
                y_r[3] = ar[0] - ar[2] - ai[1] + ai[3];
                y_i[3] = ai[0] - ai[2] + ar[1] - ar[3];
            } else {
                y_r[1] = ar[0] - ar[2] - ai[1] + ai[3];
                y_i[1] = ai[0] - ai[2] + ar[1] - ar[3];
                y_r[3] = ar[0] - ar[2] + ai[1] - ai[3];
                y_i[3] = ai[0] - ai[2] - ar[1] + ar[3];
            }

            for (uint32_t knew = 0u; knew < 4u; knew++) {
                uint32_t out_idx = (knew * grp_len + klo) * sub_stride + t;
                tmp_r[out_idx] = y_r[knew];
                tmp_i[out_idx] = y_i[knew];
                if (adptv) {
                    int64_t mr = i64_abs(y_r[knew]);
                    int64_t mi = i64_abs(y_i[knew]);
                    if (mr > max_abs) max_abs = mr;
                    if (mi > max_abs) max_abs = mi;
                }
            }
        }
    }

    /* Standard shift is >> 4 (Q2->Q0 >>2 plus /4 butterfly >>2).
     * Adaptive scaling shifts by 2, 3, or 4 (gain = 0, 1, or 2 bits). */
    unsigned sh = 4u;
    uint32_t gain = 0u;
    if (adptv) {
        int64_t limit = adptv_23down ? (1LL << 25) : (1LL << 17);
        if (max_abs >= (limit << 1)) {
            sh = 4u; gain = 0u;
        } else if (max_abs >= limit) {
            sh = 3u; gain = 1u;
        } else {
            sh = 2u; gain = 2u;
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        dst_re[i] = spt35_sat24(spt35_rha0(tmp_r[i], sh));
        dst_im[i] = spt35_sat24(spt35_rha0(tmp_i[i], sh));
    }

    free(tmp_r);
    free(tmp_i);
    return gain;
}

uint32_t spt35_rdx2_dit_stage(const int32_t *src_re, const int32_t *src_im,
                              int32_t *dst_re, int32_t *dst_im,
                              uint32_t n, const int32_t *tw_re, const int32_t *tw_im,
                              int opsplit, unsigned pre_shift,
                              int adptv, int adptv_23down, int inv) {
    if (n < 2u || (n & (n - 1u)) != 0u)
        return 0u;
    const uint32_t half = n >> 1;
    const uint32_t mask = n - 1u;

    int64_t *tmp_r = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int64_t *tmp_i = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    if (!tmp_r || !tmp_i) {
        free(tmp_r);
        free(tmp_i);
        return 0u;
    }

    int64_t max_abs = 0;

    if (opsplit) {
        /* Dual-real unpack: hardware passes both inputs through the Q2 multiplier
         * with W^0=(32767,0) before the split butterfly (proven 0-bit exact on RFFT). */
        int64_t *qr = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        int64_t *qi = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        if (!qr || !qi) {
            free(qr); free(qi); free(tmp_r); free(tmp_i);
            return 0u;
        }
        for (uint32_t i = 0u; i < n; i++) {
            qr[i] = spt35_rha0(((int64_t)src_re[i] * (1LL << pre_shift)) * 32767LL, 13u);
            qi[i] = spt35_rha0(((int64_t)src_im[i] * (1LL << pre_shift)) * 32767LL, 13u);
        }
        for (uint32_t k = 0u; k < half; k++) {
            uint32_t nk = (n - k) & mask;
            int64_t c0r = qr[k] + qr[nk];
            int64_t c0i = qi[k] - qi[nk];
            int64_t c1r = qi[k] + qi[nk];
            int64_t c1i = qr[nk] - qr[k];
            tmp_r[k]        = c0r; tmp_i[k]        = c0i;
            tmp_r[half + k] = c1r; tmp_i[half + k] = c1i;
            if (adptv) {
                int64_t vals[4] = { i64_abs(c0r), i64_abs(c0i), i64_abs(c1r), i64_abs(c1i) };
                for (int j = 0; j < 4; j++)
                    if (vals[j] > max_abs) max_abs = vals[j];
            }
        }
        free(qr);
        free(qi);
    } else {
        /* Standard final DIT radix-2 stage: input layout [half, 2] -> output [2, half] */
        for (uint32_t klo = 0u; klo < half; klo++) {
            int64_t x0r = (int64_t)src_re[klo * 2u] * (1LL << pre_shift);
            int64_t x0i = (int64_t)src_im[klo * 2u] * (1LL << pre_shift);
            int64_t x1r = (int64_t)src_re[klo * 2u + 1u] * (1LL << pre_shift);
            int64_t x1i = (int64_t)src_im[klo * 2u + 1u] * (1LL << pre_shift);

            int64_t a0r, a0i, a1r, a1i;
            int64_t w0r = tw_re ? (int64_t)tw_re[0] : 32767LL;
            int64_t w0i = tw_im ? (int64_t)tw_im[0] : 0LL;
            int64_t w1r = tw_re ? (int64_t)tw_re[klo & mask] : 32767LL;
            int64_t w1i = tw_im ? (int64_t)tw_im[klo & mask] : 0LL;
            if (inv) { w0i = -w0i; w1i = -w1i; }
            spt35_cmul_q2(x0r, x0i, w0r, w0i, &a0r, &a0i);
            spt35_cmul_q2(x1r, x1i, w1r, w1i, &a1r, &a1i);

            int64_t y0r = a0r + a1r, y0i = a0i + a1i;
            int64_t y1r = a0r - a1r, y1i = a0i - a1i;
            tmp_r[klo]        = y0r; tmp_i[klo]        = y0i;
            tmp_r[half + klo] = y1r; tmp_i[half + klo] = y1i;
            if (adptv) {
                int64_t vals[4] = { i64_abs(y0r), i64_abs(y0i), i64_abs(y1r), i64_abs(y1i) };
                for (int j = 0; j < 4; j++)
                    if (vals[j] > max_abs) max_abs = vals[j];
            }
        }
    }

    unsigned sh = 3u;
    uint32_t gain = 0u;
    if (adptv) {
        int64_t limit = adptv_23down ? (1LL << 25) : (1LL << 17);
        if (max_abs >= limit) {
            sh = 3u; gain = 0u;
        } else {
            sh = 2u; gain = 1u;
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        dst_re[i] = spt35_sat24(spt35_rha0(tmp_r[i], sh));
        dst_im[i] = spt35_sat24(spt35_rha0(tmp_i[i], sh));
    }

    free(tmp_r);
    free(tmp_i);
    return gain;
}

void spt35_cp4q_fmtb_encode(const int32_t re8[8], const int32_t im8[8],
                            uint8_t out_beat[8], uint8_t *out_exp) {
    int64_t max_abs = 0;
    for (int i = 0; i < 8; i++) {
        int64_t ar = i64_abs((int64_t)re8[i]);
        int64_t ai = i64_abs((int64_t)im8[i]);
        if (ar > max_abs) max_abs = ar;
        if (ai > max_abs) max_abs = ai;
    }
    unsigned exp = 0u;
    if (max_abs > 7) {
        unsigned bl = u64_bitlen((uint64_t)max_abs);
        exp = bl > 3u ? (bl - 3u) : 0u;
        if (exp > 20u) exp = 20u;
        if (exp < 20u && (max_abs >> exp) > 7) exp++;
    }
    for (int i = 0; i < 8; i++) {
        int64_t qr = re8[i], qi = im8[i];
        if (exp > 0u) {
            int64_t h = 1LL << (exp - 1u);
            qr = spt35_asr64(qr + h, exp);
            qi = spt35_asr64(qi + h, exp);
        }
        if (qr > 7) qr = 7;
        if (qr < -8) qr = -8;
        if (qi > 7) qi = 7;
        if (qi < -8) qi = -8;
        out_beat[i] = (uint8_t)((((uint32_t)qi & 0xFu) << 4) | ((uint32_t)qr & 0xFu));
    }
    if (out_exp) *out_exp = (uint8_t)exp;
}

void spt35_cp4q_fmtb_decode(const uint8_t in_beat[8], uint8_t blk_exp,
                            int32_t out_re8[8], int32_t out_im8[8]) {
    int64_t scale = 1LL << (blk_exp & 0x1Fu);
    for (int i = 0; i < 8; i++) {
        int32_t lo = (int32_t)(in_beat[i] & 0x0Fu);
        int32_t hi = (int32_t)((in_beat[i] >> 4) & 0x0Fu);
        if (lo >= 8) lo -= 16;
        if (hi >= 8) hi -= 16;
        out_re8[i] = spt35_sat24((int64_t)lo * scale);
        out_im8[i] = spt35_sat24((int64_t)hi * scale);
    }
}

void spt35_cp16_fmtc_encode(const int32_t re16[16], const int32_t im16[16],
                            uint8_t out_beats[24]) {
    /* 4 sub-blocks x 6 bytes (48 bits) = 24 bytes (3 x 64-bit beats).
     * Each 48-bit sub-block holds 4 complex cells:
     *   bits [44:40]: 5-bit shared unsigned block exponent (0..19)
     *   bits [39:0] : 4 x (5-bit signed im at k*10+5, 5-bit signed re at k*10). */
    for (int s = 0; s < 4; s++) {
        int64_t max_abs = 0;
        for (int k = 0; k < 4; k++) {
            int64_t ar = i64_abs((int64_t)re16[s * 4 + k]);
            int64_t ai = i64_abs((int64_t)im16[s * 4 + k]);
            if (ar > max_abs) max_abs = ar;
            if (ai > max_abs) max_abs = ai;
        }
        unsigned exp = 0u;
        while (exp < 19u && spt35_rha0(max_abs, exp) > 15LL)
            exp++;
        uint64_t w48 = ((uint64_t)exp) << 40;
        for (int k = 0; k < 4; k++) {
            int64_t qr = exp ? spt35_rha0((int64_t)re16[s * 4 + k], exp) : (int64_t)re16[s * 4 + k];
            int64_t qi = exp ? spt35_rha0((int64_t)im16[s * 4 + k], exp) : (int64_t)im16[s * 4 + k];
            if (qr >  15) qr =  15;
            if (qr < -16) qr = -16;
            if (qi >  15) qi =  15;
            if (qi < -16) qi = -16;
            w48 |= ((uint64_t)((uint32_t)qr & 0x1Fu)) << (unsigned)(k * 10);
            w48 |= ((uint64_t)((uint32_t)qi & 0x1Fu)) << (unsigned)(k * 10 + 5);
        }
        for (int b = 0; b < 6; b++)
            out_beats[s * 6 + b] = (uint8_t)((w48 >> (unsigned)(b * 8)) & 0xFFu);
    }
}

void spt35_cp16_fmtc_decode(const uint8_t in_beats[24],
                            int32_t out_re16[16], int32_t out_im16[16]) {
    for (int s = 0; s < 4; s++) {
        uint64_t w48 = 0;
        for (int b = 0; b < 6; b++)
            w48 |= ((uint64_t)in_beats[s * 6 + b]) << (unsigned)(b * 8);
        unsigned exp = (unsigned)((w48 >> 40) & 0x1Fu);
        if (exp > 20u) exp = 20u;
        int64_t scale = 1LL << exp;
        for (int k = 0; k < 4; k++) {
            int32_t qr = (int32_t)((w48 >> (unsigned)(k * 10)) & 0x1Fu);
            int32_t qi = (int32_t)((w48 >> (unsigned)(k * 10 + 5)) & 0x1Fu);
            if (qr >= 16) qr -= 32;
            if (qi >= 16) qi -= 32;
            out_re16[s * 4 + k] = spt35_sat24((int64_t)qr * scale);
            out_im16[s * 4 + k] = spt35_sat24((int64_t)qi * scale);
        }
    }
}
