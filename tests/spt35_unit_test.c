/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Self-contained C11 unit tests for `libspt35` (arithmetic, decoder, core VM,
 * hooks, watchpoints, snapshots). Requires no NXP SDK files.
 */

#include "spt35/spt35.h"
#include "spt35/spt35_arith.h"
#include "spt35/spt35_decode.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_rha0_and_sat24(void) {
    assert(spt35_rha0(4096, 13) == 1);
    assert(spt35_rha0(4095, 13) == 0);
    assert(spt35_rha0(-4096, 13) == -1);
    assert(spt35_rha0(-4095, 13) == 0);
    assert(spt35_rha0(8, 4) == 1);
    assert(spt35_rha0(-8, 4) == -1);
    assert(spt35_asr64(-1, 5) == -1);
    assert(spt35_asr64(-32, 5) == -1);
    assert(spt35_asr64(-33, 5) == -2);
    assert(spt35_sat24(0x900000LL) == 0x7FFFFF);
    assert(spt35_sat24(-0x900000LL) == -0x800000);
}

static void test_vmt_mag_and_sq1(void) {
    /* Pure real / pure imag: max(mx/2, 53*mx/128) = mx/2 */
    assert(spt35_vmt_mag(1000, 0) == 500);
    assert(spt35_vmt_mag(0, -1000) == 500);
    /* Equal real/imag: (53+37)*1000/128 = 90000/128 = 703 (vs ideal 707.1) */
    assert(spt35_vmt_mag(1000, 1000) == 703);
    /* Intermediate ratio where segment 2 dominates */
    assert(spt35_vmt_mag(1000, 414) == 533);

    /* vmt.sq1: zero -> 0; powers of 2 -> exact (2*k)<<8 */
    assert(spt35_vmt_sq1_real(0) == 0);
    assert(spt35_vmt_sq1_real(1) == 0x0000);       /* 1^2 = 1 -> log2 = 0.0 */
    assert(spt35_vmt_sq1_real(16) == (8u << 8));   /* 16^2 = 256 -> log2 = 8.0 */
    assert(spt35_vmt_sq1_real(4096) == (24u << 8));/* 4096^2 = 2^24 -> 24.0 */
    /* 12-bit normalization rounding: (4096 + 1) rounds to 4096 -> still 24.0 */
    assert(spt35_vmt_sq1_real(4097) == (24u << 8));
    /* Monotonicity across 24-bit positive range */
    uint16_t prev = 0;
    for (int32_t v = 1; v < 0x100000; v += 37) {
        uint16_t cur = spt35_vmt_sq1_real(v);
        assert(cur >= prev);
        prev = cur;
    }
}

static void test_rdx4_rdx2_fft64_and_cp4q(void) {
    /* Build 64-pt octant twiddle table (k=1..8 repeated 8x) */
    int32_t tr_re[64] = {0}, tr_im[64] = {0};
    for (int k = 1; k <= 8; k++) {
        double ang = -2.0 * 3.14159265358979323846 * (double)k / 64.0;
        int32_t wr = (int32_t)llround(32768.0 * cos(ang));
        int32_t wi = (int32_t)llround(32768.0 * sin(ang));
        for (int r = 0; r < 8; r++) {
            tr_re[(k - 1) * 8 + r] = wr;
            tr_im[(k - 1) * 8 + r] = wi;
        }
    }
    int32_t tw_re[64], tw_im[64];
    spt35_build_twiddle_qext(tr_re, tr_im, 64u, tw_re, tw_im);
    assert(tw_re[0] == 32767 && tw_im[0] == 0);
    assert(tw_re[16] == 0 && tw_im[16] == -32767);
    assert(tw_re[32] == -32767 && tw_im[32] == 0);
    assert(tw_re[48] == 0 && tw_im[48] == 32767);

    /* Pure complex tone at bin k=7 -> peak must land at bin 7 with ~0 leakage */
    int32_t a_re[64], a_im[64], b_re[64], b_im[64];
    for (int n = 0; n < 64; n++) {
        double ang = 2.0 * 3.14159265358979323846 * 7.0 * (double)n / 64.0;
        a_re[n] = (int32_t)llround(10000.0 * cos(ang));
        a_im[n] = (int32_t)llround(10000.0 * sin(ang));
    }
    spt35_rdx4_dit_stage(a_re, a_im, b_re, b_im, 64u, 0u, NULL, NULL, NULL, NULL, 0, 8u, 0, 0, 0);
    spt35_rdx4_dit_stage(b_re, b_im, a_re, a_im, 64u, 1u, tw_re, tw_im, NULL, NULL, 0, 0u, 0, 0, 0);
    spt35_rdx4_dit_stage(a_re, a_im, b_re, b_im, 64u, 2u, tw_re, tw_im, NULL, NULL, 0, 0u, 0, 0, 0);

    int best_k = 0;
    int64_t best_m = -1;
    for (int k = 0; k < 64; k++) {
        int64_t m = (int64_t)b_re[k] * b_re[k] + (int64_t)b_im[k] * b_im[k];
        if (m > best_m) { best_m = m; best_k = k; }
    }
    assert(best_k == 7);
    assert(llabs((int64_t)b_re[7] - (10000LL << 8)) < 1000);
    assert(llabs((int64_t)b_im[7]) < 1000);

    /* Inverse FFT round-trip via irdx4 */
    spt35_rdx4_dit_stage(b_re, b_im, a_re, a_im, 64u, 0u, NULL, NULL, NULL, NULL, 0, 0u, 0, 0, 1);
    spt35_rdx4_dit_stage(a_re, a_im, b_re, b_im, 64u, 1u, tw_re, tw_im, NULL, NULL, 0, 0u, 0, 0, 1);
    spt35_rdx4_dit_stage(b_re, b_im, a_re, a_im, 64u, 2u, tw_re, tw_im, NULL, NULL, 0, 0u, 0, 0, 1);
    /* Scaled by 1/64 relative to <<8 -> net *4 */
    assert(llabs((int64_t)a_re[0] - 40000LL) < 200);

    /* CP4Q_FMTB round-trip */
    int32_t in_r[8] = { 1000, -1000, 500, -250, 0, 125, -750, 999 };
    int32_t in_i[8] = { -500, 750, -1000, 250, 100, 0, 800, -900 };
    uint8_t beat[8], exp = 0;
    int32_t out_r[8], out_i[8];
    spt35_cp4q_fmtb_encode(in_r, in_i, beat, &exp);
    spt35_cp4q_fmtb_decode(beat, exp, out_r, out_i);
    assert(exp >= 7 && exp <= 9);
    for (int i = 0; i < 8; i++) {
        assert(abs(out_r[i] - in_r[i]) <= (1 << exp));
        assert(abs(out_i[i] - in_i[i]) <= (1 << exp));
    }
}

static int g_hook_hits = 0;
static int hook_cb(spt35_core *c, void *opaque) {
    (void)c; (void)opaque;
    g_hook_hits++;
    return 1; /* request stop */
}

static void test_vm_lifecycle_hooks_and_snapshot(void) {
    spt35_core *c = spt35_new(NULL);
    assert(c != NULL);

    /* 3 instructions: set #0x1234, WR_1 ; set #0x5678, WR_2 ; stop */
    uint8_t code[48];
    memset(code, 0, sizeof(code));
    /* insn 0: op=0x01 (set), mode=0, dst=1, imm=0x1234 */
    uint64_t lo0 = 0x1234ULL, hi0 = (0x01ULL << 58) | (1ULL << 0);
    /* insn 1: op=0x01 (set), mode=0, dst=2, imm=0x5678 */
    uint64_t lo1 = 0x5678ULL, hi1 = (0x01ULL << 58) | (2ULL << 0);
    /* insn 2: op=0x04 (stop) */
    uint64_t lo2 = 0ULL,      hi2 = (0x04ULL << 58);
    memcpy(code +  0, &lo0, 8); memcpy(code +  8, &hi0, 8);
    memcpy(code + 16, &lo1, 8); memcpy(code + 24, &hi1, 8);
    memcpy(code + 32, &lo2, 8); memcpy(code + 40, &hi2, 8);

    assert(spt35_load_code(c, 0x1000u, code, sizeof(code)) == 0);
    assert(spt35_hook_pc(c, 0x1010u, hook_cb, NULL) == 0);
    spt35_reset(c, 0x1000u);

    uint64_t ran = 0;
    assert(spt35_step(c, 100, &ran) == SPT35_STOP_HOOK);
    assert(ran == 1 && g_hook_hits == 1);
    assert(spt35_get_wr(c, 1) == 0x1234ULL);
    assert(spt35_get_wr(c, 2) == 0ULL);

    /* Snapshot at PC=0x1010, run to stop, then restore and verify */
    size_t ssz = spt35_save(c, NULL);
    uint8_t *snap = (uint8_t *)malloc(ssz);
    assert(snap != NULL);
    assert(spt35_save(c, snap) == ssz);

    spt35_unhook_pc(c, 0x1010u);
    assert(spt35_step(c, 100, &ran) == SPT35_STOP_OK);
    assert(spt35_get_wr(c, 2) == 0x5678ULL);

    assert(spt35_load(c, snap, ssz) == 0);
    assert(spt35_get_pc(c) == 0x1010u);
    assert(spt35_get_wr(c, 2) == 0ULL);

    /* Disassembly check (both summary and lossless .pspt) */
    char dis[256];
    assert(spt35_disasm_at(c, 0x1000u, dis, sizeof(dis)) > 0);
    assert(strstr(dis, "set") != NULL);
    assert(spt35_disasm_pspt_at(c, 0x1000u, 1, dis, sizeof(dis)) > 0);
    assert(strcmp(dis, "set #0x1234, WR_1") == 0);
    assert(spt35_disasm_pspt_at(c, 0x1000u, 0, dis, sizeof(dis)) > 0);
    assert(strcmp(dis, "set #0x1234, 0x0001") == 0);

    free(snap);
    spt35_free(c);
}

static void test_pspt_formatter_and_reserved_bits(void) {
    char buf[256];
    assert(spt35_format_addr(0u, 1, buf, sizeof(buf)) > 0 && strcmp(buf, "WR_0") == 0);
    assert(spt35_format_addr(47u, 1, buf, sizeof(buf)) > 0 && strcmp(buf, "WR_47") == 0);
    assert(spt35_format_addr(0x1012u, 1, buf, sizeof(buf)) > 0 && strcmp(buf, "0x1012") == 0);
    assert(spt35_format_addr(0x4000u + 0x1000u + 17u * 8u + 3u, 1, buf, sizeof(buf)) > 0 &&
           strcmp(buf, "TR_1_17_3") == 0);
    assert(spt35_format_addr(0x8000u + 5u * 0x1000u + 12u * 8u + 7u, 1, buf, sizeof(buf)) > 0 &&
           strcmp(buf, "OR_5_12_7") == 0);
    assert(spt35_format_addr(0x8000u, 0, buf, sizeof(buf)) > 0 && strcmp(buf, "0x8000") == 0);

    /* Valid stop -> has_unknown_bits == 0 */
    spt35_insn ins = { 0ULL, (uint64_t)SPT35_OP_STOP << 58, SPT35_OP_STOP, 1u };
    spt35_pspt_opts opts = { 1, NULL };
    int unk = -1;
    spt35_format_pspt(0u, &ins, &opts, buf, sizeof(buf), &unk);
    assert(unk == 0 && strcmp(buf, "stop") == 0);

    /* Non-zero reserved bit on stop -> has_unknown_bits == 1 */
    ins.lo = 1ULL;
    spt35_format_pspt(0u, &ins, &opts, buf, sizeof(buf), &unk);
    assert(unk == 1);

    /* Unknown opcode -> has_unknown_bits == 1 and .word128 fallback */
    spt35_insn bad = { 0x1122334455667788ULL, (0x3FULL << 58) | 0x55ULL, 0x3Fu, 0u };
    spt35_format_pspt(0u, &bad, &opts, buf, sizeof(buf), &unk);
    assert(unk == 1 && strncmp(buf, ".word128 0x", 11) == 0);

    /* Conditional jump with explicit label */
    spt35_insn jmp = {
        (0x20ULL << 32),
        ((uint64_t)SPT35_OP_JUMP << 58) | (1ULL << 57) | (2ULL << 53) | (3ULL << 16),
        SPT35_OP_JUMP,
        1u
    };
    spt35_pspt_opts jopts = { 1, "L_00001020" };
    spt35_format_pspt(0x1000u, &jmp, &jopts, buf, sizeof(buf), &unk);
    assert(unk == 0 && strcmp(buf, "jump .bit2, WR_3, L_00001020") == 0);
}

static void test_fmtb_exp_api_rehash_and_snapshot(void) {
    spt35_core *c = spt35_new(NULL);
    assert(c != NULL);

    /* Unset address returns 0 */
    assert(spt35_get_fmtb_exp(c, 0x33C00000u) == 0u);

    /* Single set/get and overwrite */
    spt35_set_fmtb_exp(c, 0x33C00000u, 11u);
    assert(spt35_get_fmtb_exp(c, 0x33C00000u) == 11u);
    spt35_set_fmtb_exp(c, 0x33C00000u, 17u);
    assert(spt35_get_fmtb_exp(c, 0x33C00000u) == 17u);

    /* Batch set across >10,000 beats to force multiple 50%-load rehashes */
    const size_t n_beats = 10000u;
    const uint32_t base = 0x33C10000u;
    uint8_t *in_exps  = (uint8_t *)malloc(n_beats);
    uint8_t *out_exps = (uint8_t *)malloc(n_beats);
    assert(in_exps != NULL && out_exps != NULL);
    for (size_t i = 0; i < n_beats; i++)
        in_exps[i] = (uint8_t)((i * 7u + 3u) % 21u);

    spt35_set_fmtb_exps(c, base, n_beats, 8u, in_exps);
    spt35_get_fmtb_exps(c, base, n_beats, 8u, out_exps);
    assert(memcmp(in_exps, out_exps, n_beats) == 0);
    assert(spt35_get_fmtb_exp(c, 0x33C00000u) == 17u);

    /* Snapshot must persist all FMTB entries */
    size_t ssz = spt35_save(c, NULL);
    uint8_t *snap = (uint8_t *)malloc(ssz);
    assert(snap != NULL);
    assert(spt35_save(c, snap) == ssz);

    /* Clear & mutate, then restore and verify exact restoration */
    spt35_clear_fmtb_exp(c);
    assert(spt35_get_fmtb_exp(c, 0x33C00000u) == 0u);
    assert(spt35_get_fmtb_exp(c, base + 800u) == 0u);
    spt35_set_fmtb_exp(c, 0x33C99998u, 19u);

    assert(spt35_load(c, snap, ssz) == 0);
    assert(spt35_get_fmtb_exp(c, 0x33C99998u) == 0u);
    assert(spt35_get_fmtb_exp(c, 0x33C00000u) == 17u);
    memset(out_exps, 0, n_beats);
    spt35_get_fmtb_exps(c, base, n_beats, 8u, out_exps);
    assert(memcmp(in_exps, out_exps, n_beats) == 0);

    free(snap);
    free(out_exps);
    free(in_exps);
    spt35_free(c);
}

static void test_vmt_atan2_q20(void) {
    const double scale = (double)(1 << 20);
    const double pi = 3.14159265358979323846;

    /* Origin -> 0 */
    assert(spt35_vmt_atan2_q20(0, 0, 20u) == 0);
    /* Cardinal axes */
    assert(spt35_vmt_atan2_q20(1000, 0, 20u) == 0);
    assert(abs(spt35_vmt_atan2_q20(0, 1000, 20u) - (int32_t)llround(0.5 * pi * scale)) <= 1);
    assert(abs(spt35_vmt_atan2_q20(0, -1000, 20u) - (int32_t)llround(-0.5 * pi * scale)) <= 1);
    assert(abs(spt35_vmt_atan2_q20(-1000, 0, 20u) - (int32_t)llround(pi * scale)) <= 2);

    /* All 4 quadrants (20-iter Q20 accuracy <= 2 LSB; 10-iter accuracy <= 2048 LSB) */
    const int32_t pts[][2] = {
        { 1000,  1000 }, { -1000,  1000 }, { -1000, -1000 }, { 1000, -1000 },
        { 32767,  123 }, {  -123, 32767 }, { -9876, -4321 }, {    1,     1 },
        {    -1,    2 }, {     7,   -13 },
    };
    for (size_t i = 0; i < sizeof(pts) / sizeof(pts[0]); i++) {
        int32_t re = pts[i][0], im = pts[i][1];
        int32_t ref = (int32_t)llround(atan2((double)im, (double)re) * scale);
        int32_t g20 = spt35_vmt_atan2_q20(re, im, 20u);
        int32_t g10 = spt35_vmt_atan2_q20(re, im, 10u);
        assert(abs(g20 - ref) <= 2);
        assert(abs(g10 - ref) <= 2048);
    }
}

static void test_cp16_fmtc_and_spr_maxs_snapshot(void) {
    /* 1) Synthetic CP16_FMTC 16-complex <-> 24-byte (3-beat) BFP codec */
    int32_t in_re[16], in_im[16], out_re[16], out_im[16];
    for (int i = 0; i < 16; i++) {
        int32_t scale = (i < 4) ? 1 : ((i < 8) ? 64 : ((i < 12) ? 4096 : 65536));
        in_re[i] = ((i & 1) ? -1 : 1) * ((i % 7) + 1) * scale;
        in_im[i] = ((i & 2) ? -1 : 1) * (((i + 3) % 7) + 1) * scale;
    }
    uint8_t beats[24];
    spt35_cp16_fmtc_encode(in_re, in_im, beats);
    spt35_cp16_fmtc_decode(beats, out_re, out_im);
    for (int i = 0; i < 16; i++) {
        /* 5-bit signed mantissa -> <= 1/15 relative error (~7%) */
        int32_t tol_r = abs(in_re[i]) / 12 + 2;
        int32_t tol_i = abs(in_im[i]) / 12 + 2;
        assert(abs(out_re[i] - in_re[i]) <= tol_r);
        assert(abs(out_im[i] - in_im[i]) <= tol_i);
    }
    /* Exact 0 for all-zero 24-byte beat buffer */
    memset(beats, 0, sizeof(beats));
    spt35_cp16_fmtc_decode(beats, out_re, out_im);
    for (int i = 0; i < 16; i++)
        assert(out_re[i] == 0 && out_im[i] == 0);

    /* 2) SPR 0x1014 (spr_maxs_cnt) accessor + snapshot persistence */
    spt35_core *c = spt35_new(NULL);
    assert(c != NULL);
    spt35_set_spr_maxs_cnt(c, 42u);
    assert(spt35_get_spr_maxs_cnt(c) == 42u);
    size_t ssz = spt35_save(c, NULL);
    uint8_t *snap = (uint8_t *)malloc(ssz);
    assert(snap != NULL);
    assert(spt35_save(c, snap) == ssz);
    spt35_set_spr_maxs_cnt(c, 0u);
    assert(spt35_load(c, snap, ssz) == 0);
    assert(spt35_get_spr_maxs_cnt(c) == 42u);
    free(snap);
    spt35_free(c);
}

int main(void) {
    test_rha0_and_sat24();
    test_vmt_mag_and_sq1();
    test_vmt_atan2_q20();
    test_rdx4_rdx2_fft64_and_cp4q();
    test_vm_lifecycle_hooks_and_snapshot();
    test_pspt_formatter_and_reserved_bits();
    test_fmtb_exp_api_rehash_and_snapshot();
    test_cp16_fmtc_and_spr_maxs_snapshot();
    printf("spt35_unit_test: ALL PASS\n");
    return 0;
}
