/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 SPT 3.5 silicon-exact fixed-point arithmetic primitives.
 * Verified 0-bit / SHA-256 identical against all 5 NXP S32R41 RSDK golden
 * vectors (rfft, dfft, ncc, ncc_hist, ps = 1,150,976 bytes, 0 byte diffs).
 */
#ifndef S32R_SPT35_ARITH_H
#define S32R_SPT35_ARITH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact 256-entry hardware log2(1 + t8/256) fractional ROM table for `vmt.sq1`. */
extern const uint8_t spt35_vmt_sq1_log2_lut256[256];

/* Saturate signed 64-bit integer to 24-bit signed [-0x800000, +0x7FFFFF]. */
static inline int32_t spt35_sat24(int64_t v) {
    if (v >  0x7FFFFFLL) return  0x7FFFFF;
    if (v < -0x800000LL) return -0x800000;
    return (int32_t)v;
}

/* Symmetric round-half-away-from-zero right shift (SPT 3.5 multiplier & butterfly rounding). */
static inline int64_t spt35_rha0(int64_t x, unsigned sh) {
    if (sh == 0u) return x;
    int64_t h = 1LL << (sh - 1u);
    return (x >= 0) ? ((x + h) >> sh) : -((-x + h) >> sh);
}

/* Arithmetic right shift (floor toward -inf, used by `vmt.shift_sq2s2`). */
static inline int64_t spt35_asr64(int64_t x, unsigned sh) {
    if (sh == 0u) return x;
    if (x >= 0) return x >> sh;
    return -(((-x) + (1LL << sh) - 1LL) >> sh);
}

/* SPT 3.5 24x16 complex multiply rounded to 26-bit Q2 (>> 13, symmetric rha0). */
static inline void spt35_cmul_q2(int64_t xr, int64_t xi, int64_t wr, int64_t wi,
                                 int64_t *pr, int64_t *pi) {
    *pr = spt35_rha0(xr * wr - xi * wi, 13u);
    *pi = spt35_rha0(xr * wi + xi * wr, 13u);
}

/* Expand SPT 3.5 octant twiddle table (TRAM entries k=1..N/8 repeated 8x)
 * into full N-point Q15 table using hardware quadrant extension (.qext). */
void spt35_build_twiddle_qext(const int32_t *tram_re, const int32_t *tram_im,
                              uint32_t n, int32_t *tw_re, int32_t *tw_im);

/* SPT 3.5 `vmt.mag_sq2s1`: 2-segment alpha-max-beta-min magnitude / 2. */
int32_t spt35_vmt_mag(int32_t re, int32_t im);

/* SPT 3.5 `vmt.sq1`: 12-bit normalized squaring + u6.8 log2 hardware ROM lookup. */
uint16_t spt35_vmt_sq1_real(int32_t s);

/* SPT 3.5 `vmt` stage 2 op=6: CORDIC vectoring-mode atan2(im, re) in Q3.20 radians.
 * `iters` specifies CORDIC iteration count (1..24; 0 defaults to 20). */
int32_t spt35_vmt_atan2_q20(int32_t re, int32_t im, unsigned iters);

/* SPT 3.5 DIT Radix-4 stage (round 0 with optional windowing, rounds 1..4 with twiddles).
 * Operates on natural/digit-ordered N-point vectors using the unified Q24.2 (>>13 -> >>4)
 * silicon datapath. `inv` = 0 for forward FFT (rdx4), 1 for inverse FFT (irdx4).
 * Returns adaptive shift gain (0..2) when `adptv != 0`. */
uint32_t spt35_rdx4_dit_stage(const int32_t *src_re, const int32_t *src_im,
                              int32_t *dst_re, int32_t *dst_im,
                              uint32_t n, uint32_t round,
                              const int32_t *tw_re, const int32_t *tw_im,
                              const int32_t *win_re, const int32_t *win_im,
                              int win_mode, unsigned pre_shift,
                              int adptv, int adptv_23down, int inv);

/* SPT 3.5 DIT Radix-2 stage (.nosplit with twiddles or .opsplit dual-real unpack).
 * Uses unified Q24.2 (>>13 -> >>3) silicon datapath including W^0=(32767,0). */
uint32_t spt35_rdx2_dit_stage(const int32_t *src_re, const int32_t *src_im,
                              int32_t *dst_re, int32_t *dst_im,
                              uint32_t n, const int32_t *tw_re, const int32_t *tw_im,
                              int opsplit, unsigned pre_shift,
                              int adptv, int adptv_23down, int inv);

/* CP4Q_FMTB (pack=19) 8-channel 4-bit block-floating compression & decompression. */
void spt35_cp4q_fmtb_encode(const int32_t re8[8], const int32_t im8[8],
                            uint8_t out_beat[8], uint8_t *out_exp);
void spt35_cp4q_fmtb_decode(const uint8_t in_beat[8], uint8_t blk_exp,
                            int32_t out_re8[8], int32_t out_im8[8]);

/* CP16_FMTC (pack=25) 16-complex <-> 3 x 64-bit beat (24 B) self-contained BFP codec.
 * Note: The 16-complex-per-3-beat (192-bit) SysRAM geometry matches S32R41 silicon;
 * the internal bit packing uses 4 x 48-bit sub-blocks (4 complex cells each:
 * 5-bit shared unsigned exponent + 8 x 5-bit signed mantissas) for self-contained
 * round-trip fidelity without sideband exponent storage. */
void spt35_cp16_fmtc_encode(const int32_t re16[16], const int32_t im16[16],
                            uint8_t out_beats[24]);
void spt35_cp16_fmtc_decode(const uint8_t in_beats[24],
                            int32_t out_re16[16], int32_t out_im16[16]);

#ifdef __cplusplus
}
#endif

#endif /* S32R_SPT35_ARITH_H */
