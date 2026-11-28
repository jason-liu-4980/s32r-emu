/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Scalar IEEE-754 binary32 VFPU instructions (mapped onto v0..v15 lane 0) and
 * shared bit-level helpers for ConnX BBE32EP vector FP32 (`_2xf32`).
 *
 * PRECISION & SILICON-VERIFICATION NOTES:
 *   1. FMA (`madd.s`, `msub.s`, `divn.s`, `bbe_mulann_2xf32`, `bbe_mulsnn_2xf32`,
 *      `bbe_mulmasn_2xf32`): uses C11 `fmaf()` compiled with `-ffp-contract=off
 *      -frounding-math` for true single-rounding IEEE-754 binary32 FMA (0 ULP).
 *   2. Approximate seed tables (`div0.s`, `sqrt0.s`, `recip0.s`, `rsqrt0.s` and
 *      vector `bbe_*0n_2xf32`): NOT dumped from Cadence/Tensilica silicon ROM;
 *      modeled via the exact reciprocal/rsqrt truncated to 8 mantissa bits
 *      (`& 0xFFFF8000u`). Multi-step Newton-Raphson sequences (such as `xt-xcc`
 *      division and square-root) converge to 0-1 ULP, whereas single-step
 *      approximate reciprocals/rsqrts may differ by a few ULP from silicon.
 *   3. `FCR` non-default rounding modes (RZ/RP/RM) and subnormal flush-to-zero
 *      (FTZ) are NOT yet silicon-verified; default IEEE round-to-nearest-even
 *      (RN) is used throughout.
 */

#include "bbe32_priv.h"

#include <limits.h>
#include <math.h>

const uint32_t bbe32_fp_const_table[16] = {
    0x00000000u, /* 0: 0.0f */
    0x3F800000u, /* 1: 1.0f */
    0x40000000u, /* 2: 2.0f */
    0x3F000000u, /* 3: 0.5f */
    0x3F800000u, 0x3F800000u, 0x3F800000u, 0x3F800000u,
    0x3F800000u, 0x3F800000u, 0x3F800000u, 0x3F800000u,
    0x3F800000u, 0x3F800000u, 0x3F800000u, 0x3F800000u,
};

float bbe32_fmaf(float a, float b, float c) {
    return fmaf(a, b, c);
}

float bbe32_round_nearest_even_f32(float x) {
    if (isnan(x) || isinf(x) || x == 0.0f)
        return x;
    double fl = floor((double)x);
    double diff = (double)x - fl;
    if (diff > 0.5)
        return (float)(fl + 1.0);
    if (diff < 0.5)
        return (float)fl;
    /* Exact tie: pick even integer */
    long long fli = (long long)fl;
    return (float)((fli & 1ll) == 0 ? fl : fl + 1.0);
}

int32_t bbe32_trunc_to_i32(float x, int scale_pow2) {
    if (isnan(x))
        return INT32_MAX;
    double val = ldexp((double)x, scale_pow2);
    if (val >= 2147483647.0)
        return INT32_MAX;
    if (val <= -2147483648.0)
        return INT32_MIN;
    return (int32_t)trunc(val);
}

uint32_t bbe32_trunc_to_u32(float x, int scale_pow2) {
    if (isnan(x))
        return 0xFFFFFFFFu;
    double val = ldexp((double)x, scale_pow2);
    if (val <= 0.0)
        return 0u;
    if (val >= 4294967295.0)
        return 0xFFFFFFFFu;
    return (uint32_t)trunc(val);
}

/* ------------------------------------------------------------------------- */
/* Xtensa FP2000 / BBE32EP division & square-root helper instructions        */
/* ------------------------------------------------------------------------- */

enum {
    ADJ_NORMAL = 0,
    ADJ_ZERO   = 1,
    ADJ_INF    = 2,
    ADJ_NAN    = 3,
};

uint32_t bbe32_nexp01_bits(uint32_t bits) {
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (mant == 0u) ? (bits | 0x80000000u) : (0x7FC00000u | mant);
    }
    if (exp == 0u) {
        if (mant == 0u)
            return 0x80000000u; /* -0.0f */
        int e = 1;
        uint32_t m = mant;
        while ((m & 0x800000u) == 0u) {
            m <<= 1;
            e--;
        }
        mant = m & 0x7FFFFFu;
        uint32_t exp_out = (e & 1) ? 0x7Du : 0x7Eu;
        return 0x80000000u | (exp_out << 23) | mant;
    }
    uint32_t exp_out = (exp & 1u) ? 0x7Du : 0x7Eu;
    return 0x80000000u | (exp_out << 23) | mant;
}

/* Approximate 8-bit mantissa seed model (unverified against Cadence silicon ROM). */
uint32_t bbe32_div0_bits(uint32_t bits) {
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu)
        return (mant != 0u) ? (0x7FC00000u | mant) : 0x00000000u;
    if (exp == 0u && mant == 0u)
        return 0x7F800000u;
    uint32_t norm_bits = bbe32_nexp01_bits(bits) & 0x7FFFFFFFu;
    float norm_val = bbe32_u32_to_f32(norm_bits);
    uint32_t seed_bits = bbe32_f32_to_u32((float)(1.0 / (double)norm_val));
    return seed_bits & 0xFFFF8000u;
}

/* Approximate 8-bit mantissa seed model (unverified against Cadence silicon ROM). */
uint32_t bbe32_sqrt0_bits(uint32_t bits) {
    uint32_t sign = (bits >> 31) & 1u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu)
        return (mant != 0u || sign) ? 0x7FC00000u : 0x7F800000u;
    if (exp == 0u && mant == 0u)
        return bits;
    if (sign)
        return 0x7FC00000u;
    uint32_t norm_bits = bbe32_nexp01_bits(bits) & 0x7FFFFFFFu;
    float norm_val = bbe32_u32_to_f32(norm_bits);
    uint32_t seed_bits = bbe32_f32_to_u32((float)(1.0 / sqrt((double)norm_val)));
    return seed_bits & 0xFFFF8000u;
}

/* Approximate 8-bit mantissa seed model (unverified against Cadence silicon ROM). */
uint32_t bbe32_recip0_bits(uint32_t bits) {
    float val = bbe32_u32_to_f32(bits);
    if (isnan(val))
        return 0x7FC00000u;
    if (val == 0.0f)
        return (bits & 0x80000000u) | 0x7F800000u;
    if (isinf(val))
        return bits & 0x80000000u;
    return bbe32_f32_to_u32((float)(1.0 / (double)val)) & 0xFFFF8000u;
}

/* Approximate 8-bit mantissa seed model (unverified against Cadence silicon ROM). */
uint32_t bbe32_rsqrt0_bits(uint32_t bits) {
    float val = bbe32_u32_to_f32(bits);
    if (isnan(val) || val < 0.0f)
        return 0x7FC00000u;
    if (val == 0.0f)
        return (bits & 0x80000000u) | 0x7F800000u;
    if (isinf(val))
        return 0x00000000u;
    return bbe32_f32_to_u32((float)(1.0 / sqrt((double)val))) & 0xFFFF8000u;
}

static int unbiased_even_shift(uint32_t bits, int *kind_out) {
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        *kind_out = mant ? ADJ_NAN : ADJ_INF;
        return 0;
    }
    if (exp == 0u) {
        if (mant == 0u) {
            *kind_out = ADJ_ZERO;
            return 0;
        }
        int e = 1;
        uint32_t m = mant;
        while ((m & 0x800000u) == 0u) {
            m <<= 1;
            e--;
        }
        int exp_out = (e & 1) ? 0x7D : 0x7E;
        *kind_out = ADJ_NORMAL;
        return e - exp_out;
    }
    int exp_out = (exp & 1u) ? 0x7D : 0x7E;
    *kind_out = ADJ_NORMAL;
    return (int)exp - exp_out;
}

uint32_t bbe32_mkdadj_bits(uint32_t denom_bits, uint32_t numer_bits) {
    uint32_t sign = (denom_bits ^ numer_bits) & 0x80000000u;
    int kn = 0, kd = 0;
    int sh_n = unbiased_even_shift(numer_bits, &kn);
    int sh_d = unbiased_even_shift(denom_bits, &kd);
    uint32_t tag = ADJ_NORMAL;
    if (kn == ADJ_NAN || kd == ADJ_NAN ||
        (kn == ADJ_ZERO && kd == ADJ_ZERO) || (kn == ADJ_INF && kd == ADJ_INF)) {
        tag = ADJ_NAN;
    } else if (kn == ADJ_ZERO || kd == ADJ_INF) {
        tag = ADJ_ZERO;
    } else if (kn == ADJ_INF || kd == ADJ_ZERO) {
        tag = ADJ_INF;
    }
    int delta = sh_n - sh_d;
    int ef = delta + 127;
    if (ef < 0) ef = 0;
    if (ef > 255) ef = 255;
    uint32_t mant_field = (tag << 20) | ((uint32_t)(delta + 512) & 0xFFFu);
    return sign | ((uint32_t)ef << 23) | mant_field;
}

uint32_t bbe32_mksadj_bits(uint32_t src_bits) {
    uint32_t sign = src_bits & 0x80000000u;
    int kind = 0;
    int sh = unbiased_even_shift(src_bits, &kind);
    uint32_t tag = ADJ_NORMAL;
    if (kind == ADJ_NAN || (sign && kind != ADJ_ZERO))
        tag = ADJ_NAN;
    else if (kind == ADJ_ZERO)
        tag = ADJ_ZERO;
    else if (kind == ADJ_INF)
        tag = ADJ_INF;
    int delta = (sh >= 0) ? (sh / 2) : -((-sh + 1) / 2);
    int ef = delta + 127;
    if (ef < 0) ef = 0;
    if (ef > 255) ef = 255;
    uint32_t mant_field = (tag << 20) | ((uint32_t)(delta + 512) & 0xFFFu);
    return ((kind == ADJ_ZERO) ? sign : 0u) | ((uint32_t)ef << 23) | mant_field;
}

static uint32_t scale_f32_pow2(uint32_t bits, int delta, int flip_sign) {
    float val = bbe32_u32_to_f32(bits);
    if (flip_sign)
        val = -val;
    if (isnan(val) || isinf(val) || val == 0.0f)
        return bbe32_f32_to_u32(val);
    double scaled = ldexp((double)val, delta);
    if (isinf(scaled))
        return (val < 0.0f) ? 0xFF800000u : 0x7F800000u;
    return bbe32_f32_to_u32((float)scaled);
}

uint32_t bbe32_addexp_bits(uint32_t fr_bits, uint32_t fs_bits) {
    uint32_t mant = fs_bits & 0xFFFFFu;
    uint32_t tag  = (fs_bits >> 20) & 0x7u;
    if (mant != 0u && tag <= ADJ_NAN) {
        if (tag == ADJ_NAN)  return 0x7FC00000u;
        if (tag == ADJ_ZERO) return fs_bits & 0x80000000u;
        if (tag == ADJ_INF)  return (fs_bits & 0x80000000u) | 0x7F800000u;
        int delta = (int)(mant & 0xFFFu) - 512;
        return scale_f32_pow2(fr_bits, delta, (fs_bits & 0x80000000u) != 0u);
    }
    int delta = (int)((fs_bits >> 23) & 0xFFu) - 127;
    return scale_f32_pow2(fr_bits, delta, 0);
}

uint32_t bbe32_addexpm_bits(uint32_t fr_bits, uint32_t fs_bits) {
    uint32_t mant = fs_bits & 0xFFFFFu;
    uint32_t tag  = (fs_bits >> 20) & 0x7u;
    uint32_t sign = fs_bits & 0x80000000u;
    if (tag == ADJ_NAN)  return 0x7FC00000u;
    if (tag == ADJ_ZERO) return sign;
    if (tag == ADJ_INF)  return sign | 0x7F800000u;
    int delta = (mant != 0u) ? ((int)(mant & 0xFFFu) - 512)
                             : ((int)((fs_bits >> 23) & 0xFFu) - 127);
    return scale_f32_pow2(fr_bits, delta, sign != 0u);
}

uint32_t bbe32_divn_bits(uint32_t fr_bits, uint32_t fs_bits, uint32_t ft_bits) {
    float fr = bbe32_u32_to_f32(fr_bits);
    if (isnan(fr) || isinf(fr) || fr == 0.0f)
        return fr_bits;
    float fs = bbe32_u32_to_f32(fs_bits);
    float ft = bbe32_u32_to_f32(ft_bits);
    if (isnan(fs) || isnan(ft) || isinf(fs) || isinf(ft))
        return fr_bits;
    return bbe32_f32_to_u32(bbe32_fmaf(fs, ft, fr));
}

/* ------------------------------------------------------------------------- */
/* Scalar VFPU slot executor                                                 */
/* ------------------------------------------------------------------------- */

int bbe32_exec_fp(bbe32_core *c, const bbe32_bundle *b, const bbe32_slot *s, bbe32_tx *tx) {
    (void)b;
    const int32_t *v = s->val;

    switch (s->op) {
    case OP_WFR:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_a_fast(c, (unsigned)v[1]));
        return 0;
    case OP_RFR:
        tx_set_a(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOV_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    case OP_CONST_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_fp_const_table[v[1] & 15]);
        return 0;
    case OP_ABS_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]) & 0x7FFFFFFFu);
        return 0;
    case OP_NEG_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]) ^ 0x80000000u);
        return 0;
    case OP_ADD_S:
        tx_set_f32(tx, (uint8_t)v[0], bbe32_get_f32_fast(c, (unsigned)v[1]) + bbe32_get_f32_fast(c, (unsigned)v[2]));
        return 0;
    case OP_SUB_S:
        tx_set_f32(tx, (uint8_t)v[0], bbe32_get_f32_fast(c, (unsigned)v[1]) - bbe32_get_f32_fast(c, (unsigned)v[2]));
        return 0;
    case OP_MUL_S:
        tx_set_f32(tx, (uint8_t)v[0], bbe32_get_f32_fast(c, (unsigned)v[1]) * bbe32_get_f32_fast(c, (unsigned)v[2]));
        return 0;
    case OP_MADD_S: {
        uint8_t rd = (uint8_t)v[0];
        tx_set_f32(tx, rd, bbe32_fmaf(bbe32_get_f32_fast(c, (unsigned)v[1]),
                                      bbe32_get_f32_fast(c, (unsigned)v[2]),
                                      bbe32_get_f32_fast(c, rd)));
        return 0;
    }
    case OP_MSUB_S: {
        uint8_t rd = (uint8_t)v[0];
        tx_set_f32(tx, rd, bbe32_fmaf(-bbe32_get_f32_fast(c, (unsigned)v[1]),
                                      bbe32_get_f32_fast(c, (unsigned)v[2]),
                                      bbe32_get_f32_fast(c, rd)));
        return 0;
    }
    case OP_ADDSUB_S: {
        float a = bbe32_get_f32_fast(c, (unsigned)v[2]);
        float d = bbe32_get_f32_fast(c, (unsigned)v[3]);
        tx_set_f32(tx, (uint8_t)v[0], a + d);
        tx_set_f32(tx, (uint8_t)v[1], a - d);
        return 0;
    }
    case OP_MIN_S: {
        uint32_t ba = bbe32_get_f32_bits_fast(c, (unsigned)v[1]);
        uint32_t bb = bbe32_get_f32_bits_fast(c, (unsigned)v[2]);
        float a = bbe32_u32_to_f32(ba), d = bbe32_u32_to_f32(bb);
        if (isnan(a) || isnan(d))       tx_set_f32_bits(tx, (uint8_t)v[0], 0x7FC00000u);
        else if (a == 0.0f && d == 0.0f) tx_set_f32_bits(tx, (uint8_t)v[0], ba | bb);
        else                            tx_set_f32(tx, (uint8_t)v[0], a < d ? a : d);
        return 0;
    }
    case OP_MAX_S: {
        uint32_t ba = bbe32_get_f32_bits_fast(c, (unsigned)v[1]);
        uint32_t bb = bbe32_get_f32_bits_fast(c, (unsigned)v[2]);
        float a = bbe32_u32_to_f32(ba), d = bbe32_u32_to_f32(bb);
        if (isnan(a) || isnan(d))       tx_set_f32_bits(tx, (uint8_t)v[0], 0x7FC00000u);
        else if (a == 0.0f && d == 0.0f) tx_set_f32_bits(tx, (uint8_t)v[0], ba & bb);
        else                            tx_set_f32(tx, (uint8_t)v[0], a > d ? a : d);
        return 0;
    }
    case OP_MINNUM_S: {
        uint32_t ba = bbe32_get_f32_bits_fast(c, (unsigned)v[1]);
        uint32_t bb = bbe32_get_f32_bits_fast(c, (unsigned)v[2]);
        float a = bbe32_u32_to_f32(ba), d = bbe32_u32_to_f32(bb);
        if (isnan(a) && isnan(d))       tx_set_f32_bits(tx, (uint8_t)v[0], 0x7FC00000u);
        else if (isnan(a))              tx_set_f32_bits(tx, (uint8_t)v[0], bb);
        else if (isnan(d))              tx_set_f32_bits(tx, (uint8_t)v[0], ba);
        else if (a == 0.0f && d == 0.0f) tx_set_f32_bits(tx, (uint8_t)v[0], ba | bb);
        else                            tx_set_f32(tx, (uint8_t)v[0], a < d ? a : d);
        return 0;
    }
    case OP_MAXNUM_S: {
        uint32_t ba = bbe32_get_f32_bits_fast(c, (unsigned)v[1]);
        uint32_t bb = bbe32_get_f32_bits_fast(c, (unsigned)v[2]);
        float a = bbe32_u32_to_f32(ba), d = bbe32_u32_to_f32(bb);
        if (isnan(a) && isnan(d))       tx_set_f32_bits(tx, (uint8_t)v[0], 0x7FC00000u);
        else if (isnan(a))              tx_set_f32_bits(tx, (uint8_t)v[0], bb);
        else if (isnan(d))              tx_set_f32_bits(tx, (uint8_t)v[0], ba);
        else if (a == 0.0f && d == 0.0f) tx_set_f32_bits(tx, (uint8_t)v[0], ba & bb);
        else                            tx_set_f32(tx, (uint8_t)v[0], a > d ? a : d);
        return 0;
    }
    case OP_FLOAT_S: {
        int32_t iv = (s->rf[1] == BBE32_RF_VEC)
            ? (int32_t)bbe32_get_f32_bits_fast(c, (unsigned)v[1])
            : (int32_t)bbe32_get_a_fast(c, (unsigned)v[1]);
        tx_set_f32(tx, (uint8_t)v[0], (float)ldexp((double)iv, -v[2]));
        return 0;
    }
    case OP_UFLOAT_S: {
        uint32_t uv = (s->rf[1] == BBE32_RF_VEC)
            ? bbe32_get_f32_bits_fast(c, (unsigned)v[1])
            : bbe32_get_a_fast(c, (unsigned)v[1]);
        tx_set_f32(tx, (uint8_t)v[0], (float)ldexp((double)uv, -v[2]));
        return 0;
    }
    case OP_TRUNC_S: {
        uint32_t iv = (uint32_t)bbe32_trunc_to_i32(bbe32_get_f32_fast(c, (unsigned)v[1]), v[2]);
        if (s->rf[0] == BBE32_RF_VEC)
            tx_set_f32_bits(tx, (uint8_t)v[0], iv);
        else
            tx_set_a(tx, (uint8_t)v[0], iv);
        return 0;
    }
    case OP_UTRUNC_S: {
        uint32_t uv = bbe32_trunc_to_u32(bbe32_get_f32_fast(c, (unsigned)v[1]), v[2]);
        if (s->rf[0] == BBE32_RF_VEC)
            tx_set_f32_bits(tx, (uint8_t)v[0], uv);
        else
            tx_set_a(tx, (uint8_t)v[0], uv);
        return 0;
    }
    case OP_FIROUND_S:
        tx_set_f32(tx, (uint8_t)v[0], bbe32_round_nearest_even_f32(bbe32_get_f32_fast(c, (unsigned)v[1])));
        return 0;
    case OP_FIFLOOR_S: {
        float x = bbe32_get_f32_fast(c, (unsigned)v[1]);
        tx_set_f32(tx, (uint8_t)v[0], (isnan(x) || isinf(x)) ? x : floorf(x));
        return 0;
    }
    case OP_FICEIL_S: {
        float x = bbe32_get_f32_fast(c, (unsigned)v[1]);
        tx_set_f32(tx, (uint8_t)v[0], (isnan(x) || isinf(x)) ? x : ceilf(x));
        return 0;
    }
    case OP_MOVT_S: {
        uint32_t bit = (s->rf[2] == BBE32_RF_VBOOL)
            ? (c->vb[v[2] & 7] & 1u)
            : ((c->br >> (v[2] & 15)) & 1u);
        if (bit)
            tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    }
    case OP_MOVF_S: {
        uint32_t bit = (s->rf[2] == BBE32_RF_VBOOL)
            ? (c->vb[v[2] & 7] & 1u)
            : ((c->br >> (v[2] & 15)) & 1u);
        if (!bit)
            tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    }
    case OP_MOVEQZ_S:
        if (bbe32_get_a_fast(c, (unsigned)v[2]) == 0u)
            tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVNEZ_S:
        if (bbe32_get_a_fast(c, (unsigned)v[2]) != 0u)
            tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVLTZ_S:
        if ((int32_t)bbe32_get_a_fast(c, (unsigned)v[2]) < 0)
            tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    case OP_MOVGEZ_S:
        if ((int32_t)bbe32_get_a_fast(c, (unsigned)v[2]) >= 0)
            tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_get_f32_bits_fast(c, (unsigned)v[1]));
        return 0;
    case OP_CMP_S: {
        float a = bbe32_get_f32_fast(c, (unsigned)v[1]);
        float d = bbe32_get_f32_fast(c, (unsigned)v[2]);
        int un = isnan(a) || isnan(d);
        uint16_t res = 0;
        switch (s->sub) {
        case FPCMP_OEQ:  res = (!un && a == d) ? 1u : 0u; break;
        case FPCMP_OLE:  res = (!un && a <= d) ? 1u : 0u; break;
        case FPCMP_OLT:  res = (!un && a <  d) ? 1u : 0u; break;
        case FPCMP_UN:   res = un ? 1u : 0u; break;
        case FPCMP_UEQ:  res = (un || a == d) ? 1u : 0u; break;
        case FPCMP_ULE:  res = (un || a <= d) ? 1u : 0u; break;
        case FPCMP_ULT:  res = (un || a <  d) ? 1u : 0u; break;
        case FPCMP_UNEQ: res = (un || a != d) ? 1u : 0u; break;
        case FPCMP_ONEQ: res = (!un && a != d) ? 1u : 0u; break;
        default: return -1;
        }
        if (s->rf[0] == BBE32_RF_VBOOL)
            tx_set_vb(tx, (uint8_t)v[0], res);
        else
            tx_set_br_bit(tx, (uint8_t)v[0], (uint8_t)res);
        return 0;
    }
    case OP_NEXP01_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_nexp01_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_DIV0_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_div0_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_SQRT0_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_sqrt0_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_RECIP0_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_recip0_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_RSQRT0_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_rsqrt0_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_MKDADJ_S:
        tx_set_f32_bits(tx, (uint8_t)v[0],
                        bbe32_mkdadj_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[0]),
                                          bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_MKSADJ_S:
        tx_set_f32_bits(tx, (uint8_t)v[0], bbe32_mksadj_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_ADDEXP_S:
        tx_set_f32_bits(tx, (uint8_t)v[0],
                        bbe32_addexp_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[0]),
                                          bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_ADDEXPM_S:
        tx_set_f32_bits(tx, (uint8_t)v[0],
                        bbe32_addexpm_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[0]),
                                           bbe32_get_f32_bits_fast(c, (unsigned)v[1])));
        return 0;
    case OP_DIVN_S:
        tx_set_f32_bits(tx, (uint8_t)v[0],
                        bbe32_divn_bits(bbe32_get_f32_bits_fast(c, (unsigned)v[0]),
                                        bbe32_get_f32_bits_fast(c, (unsigned)v[1]),
                                        bbe32_get_f32_bits_fast(c, (unsigned)v[2])));
        return 0;
    default:
        return -1;
    }
}
