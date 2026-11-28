/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Standalone C11 unit tests for `libbbe32` (ConnX BBE32EP + BBX execution core).
 */

#include "bbe32/bbe32.h"
#include "bbe32/bbe32_priv.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_basic_call_trace_watch_snapshot(void) {
    /* Real Xtensa machine code:
     *   0x24140000: 36 41 00   entry a1, 32
     *   0x24140003: 3a 22      add.n a2, a2, a3
     *   0x24140005: 4a 22      add.n a2, a2, a4
     *   0x24140007: 1d f0      retw.n
     */
    static const uint8_t code[] = { 0x36, 0x41, 0x00, 0x3a, 0x22, 0x4a, 0x22, 0x1d, 0xf0 };
    bbe32_core *c = bbe32_new(NULL);
    assert(c != NULL);
    assert(bbe32_mem_write(c, 0x24140000u, code, sizeof(code)) == 0);

    /* Snapshot before call */
    size_t snap_sz = bbe32_save(c, NULL);
    uint8_t *snap = (uint8_t *)malloc(snap_sz);
    assert(snap != NULL);
    assert(bbe32_save(c, snap) == snap_sz);

    /* Disasm check */
    char dis[128];
    assert(bbe32_disasm_at(c, 0x24140000u, dis, sizeof(dis)) == 3);
    assert(strstr(dis, "entry") != NULL);

    uint32_t args[3] = { 10u, 20u, 12u };
    uint64_t ran = 0;
    uint32_t ret = 0;
    bbe32_stop st = bbe32_call(c, 0x24140000u, args, 3, 2, 0x2411F800u, 0x20000000u,
                               1000, &ran, &ret);
    assert(st == BBE32_STOP_OK);
    assert(ret == 42u);
    assert(ran == 4u);

    /* Second call should hit bundle cache */
    bbe32_stats s1, s2;
    bbe32_get_stats(c, &s1);
    st = bbe32_call(c, 0x24140000u, args, 3, 2, 0x2411F800u, 0x20000000u,
                    1000, &ran, &ret);
    assert(st == BBE32_STOP_OK && ret == 42u);
    bbe32_get_stats(c, &s2);
    assert(s2.cache_hits >= s1.cache_hits + 4u);

    /* Restore snapshot */
    assert(bbe32_load(c, snap, snap_sz) == 0);
    assert(bbe32_get_steps(c) == 0u);
    free(snap);
    bbe32_free(c);
}

typedef struct {
    uint32_t pcs[16];
    int      n;
} trace_rec;

static void on_trace(bbe32_core *c, void *opaque, uint32_t pc) {
    (void)c;
    trace_rec *r = (trace_rec *)opaque;
    if (r->n < 16)
        r->pcs[r->n++] = pc;
}

typedef struct {
    uint32_t addr;
    size_t   size;
    int      count;
} watch_rec;

static void on_watch(bbe32_core *c, void *opaque, uint32_t addr, size_t size) {
    (void)c;
    watch_rec *w = (watch_rec *)opaque;
    w->addr = addr;
    w->size = size;
    w->count++;
}

static int on_hook_stub(bbe32_core *c, void *opaque) {
    int *hits = (int *)opaque;
    (*hits)++;
    /* Emulate stub: return a2*2 to caller via call8 return convention */
    uint32_t a10 = bbe32_get_a(c, 10);
    uint32_t a8  = bbe32_get_a(c, 8);
    bbe32_set_a(c, 10, a10 * 2u);
    bbe32_set_pc(c, (0x24140000u & 0xC0000000u) | (a8 & 0x3FFFFFFFu));
    return 2; /* handled & continue */
}

static void test_reloc_hook_watch_trace(void) {
    /*
     * 0x24140000: 36 41 00     entry a1, 32
     * 0x24140003: ad 02        mov.n a10, a2
     * 0x24140005: 25 00 00     call8 <patched to 0x24140100>
     * 0x24140008: a9 03        s32i.n a10, a3, 0
     * 0x2414000A: 2d 0a        mov.n a2, a10
     * 0x2414000C: 1d f0        retw.n
     */
    uint8_t code[] = {
        0x36, 0x41, 0x00,
        0xad, 0x02,
        0x25, 0x00, 0x00,
        0xa9, 0x03,
        0x2d, 0x0a,
        0x1d, 0xf0,
    };
    /* Patch call8 at PC=0x24140005 slot 0 -> target 0x24140100 using binary reloc API */
    assert(bbe32_apply_slot_reloc(code + 5, 3, 0x24140005u, 0, 0, 0x24140100u) == 0);

    bbe32_core *c = bbe32_new(NULL);
    assert(c != NULL);
    assert(bbe32_mem_write(c, 0x24140000u, code, sizeof(code)) == 0);

    int stub_hits = 0;
    assert(bbe32_hook_pc(c, 0x24140100u, on_hook_stub, &stub_hits) == 0);

    trace_rec tr = { {0}, 0 };
    bbe32_set_trace(c, on_trace, &tr);

    watch_rec wr = { 0, 0, 0 };
    assert(bbe32_watch_writes(c, 0x24100200u, 0x24100207u, on_watch, &wr) == 0);

    uint32_t args[2] = { 21u, 0x24100200u };
    uint32_t ret = 0;
    uint64_t ran = 0;
    bbe32_stop st = bbe32_call(c, 0x24140000u, args, 2, 2, 0x2411F800u, 0x20000000u,
                               1000, &ran, &ret);
    assert(st == BBE32_STOP_OK);
    assert(ret == 42u);
    assert(stub_hits == 1);
    assert(wr.count == 1 && wr.addr == 0x24100200u && wr.size == 4u);
    assert(tr.n == 6);
    assert(tr.pcs[0] == 0x24140000u && tr.pcs[2] == 0x24140005u && tr.pcs[5] == 0x2414000Cu);

    uint8_t out4[4] = {0};
    assert(bbe32_mem_read(c, 0x24100200u, out4, 4) == 0);
    assert(bbe32_rd_le32(out4) == 42u);

    bbe32_free(c);
}

static void test_fma_and_fp_helpers(void) {
    /* Verify true single-rounding IEEE-754 binary32 FMA:
     * (1 + 2^-23) * (1 - 2^-23) + (-1) = -2^-46 (double-rounding gives 0.0f!). */
    float a = 1.0f + ldexpf(1.0f, -23);
    float b = 1.0f - ldexpf(1.0f, -23);
    float r = bbe32_fmaf(a, b, -1.0f);
    assert(r == -ldexpf(1.0f, -46));

    /* Verify Xtensa div sequence convergence on 7.5f / -0.25f = -30.0f */
    uint32_t nb = bbe32_f32_to_u32(7.5f);
    uint32_t db = bbe32_f32_to_u32(-0.25f);
    uint32_t n0 = bbe32_nexp01_bits(nb);
    uint32_t d0 = bbe32_nexp01_bits(db);
    uint32_t y  = bbe32_div0_bits(db);
    uint32_t adj = bbe32_mkdadj_bits(db, nb);
    /* 3 NR iterations on y ~= 1/|d0| */
    float fd0 = bbe32_u32_to_f32(d0);
    float fy  = bbe32_u32_to_f32(y);
    for (int i = 0; i < 3; i++) {
        float err = bbe32_fmaf(fd0, fy, 1.0f);
        fy = bbe32_fmaf(err, fy, fy);
    }
    float q0 = -bbe32_u32_to_f32(n0) * fy;
    float q_scaled = bbe32_u32_to_f32(bbe32_addexpm_bits(bbe32_f32_to_u32(q0), adj));
    assert(fabsf(q_scaled - (-30.0f)) < 1e-5f);
}

static void test_oram_and_queues(void) {
    bbe32_core *c = bbe32_new(NULL);
    assert(c != NULL);
    uint8_t in32[32], out32[32];
    for (int i = 0; i < 32; i++) in32[i] = (uint8_t)(i * 7 + 3);
    bbe32_oram_write(c, 2, 17, in32, 32);
    bbe32_oram_read(c, 2, 17, out32, 32);
    assert(memcmp(in32, out32, 32) == 0);

    uint8_t cmd[16] = { 1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16 };
    assert(bbe32_spt_cmd_push(c, cmd) == 0);
    assert(bbe32_spt_cmd_count(c) == 1);
    bbe32_crlu_write(c, 5, 0xCAFEBABEu);
    assert(bbe32_crlu_read(c, 5) == 0xCAFEBABEu);
    bbe32_free(c);
}

typedef struct {
    uint32_t ids[8];
    uint32_t vals[8];
    uint32_t pcs[8];
    int      n;
    uint32_t reply_reg;
    uint32_t reply_val;
} crlu_log;

static void on_crlu_write(bbe32_core *c, void *opaque, uint32_t reg_id, uint32_t val) {
    crlu_log *log = (crlu_log *)opaque;
    if (log->n < 8) {
        log->ids[log->n]  = reg_id;
        log->vals[log->n] = val;
        log->pcs[log->n]  = bbe32_get_pc(c);
        log->n++;
    }
    /* Value must already be committed before callback runs */
    assert(bbe32_crlu_read(c, reg_id) == val);
    /* Host write inside callback must NOT re-trigger callback */
    if (log->reply_reg != 0u) {
        bbe32_crlu_write(c, log->reply_reg, log->reply_val);
    }
}

static int on_rsr_ccount_hook(bbe32_core *c, void *opaque) {
    uint32_t *tick = (uint32_t *)opaque;
    bbe32_set_ccount(c, *tick);
    return 0; /* proceed and execute rsr.ccount immediately */
}

static void test_ccount_crlu_cb_and_wreg_enum(void) {
    /* Program 1: entry a1,32 ; rsr.ccount a2 ; retw.n */
    static const uint8_t prog_cc[] = {
        0x36, 0x41, 0x00, /* +0: entry a1, 32 */
        0x20, 0xea, 0x03, /* +3: rsr.ccount a2 */
        0x1d, 0xf0,       /* +6: retw.n */
    };
    bbe32_core *c = bbe32_new(NULL);
    assert(c != NULL);
    assert(bbe32_mem_write(c, 0x24140000u, prog_cc, sizeof(prog_cc)) == 0);

    /* 32-bit wraparound: entry increments ccount 0xFFFFFFFF -> 0x00000000, rsr reads 0 */
    bbe32_set_ccount(c, 0xFFFFFFFFu);
    assert(bbe32_get_ccount(c) == 0xFFFFFFFFu);
    uint64_t ran = 0;
    uint32_t ret = 123u;
    bbe32_stop st = bbe32_call(c, 0x24140000u, NULL, 0, 2, 0x2411F800u, 0x20000000u,
                               100, &ran, &ret);
    assert(st == BBE32_STOP_OK && ret == 0u);
    assert(bbe32_get_ccount(c) == 2u); /* entry(+1), rsr(+1), retw(+1) from 0xFFFFFFFF -> 2 */

    /* hook_pc on rsr.ccount dynamically injects ccount and returns 0 to execute instruction */
    uint32_t sim_tick = 0x12345678u;
    assert(bbe32_hook_pc(c, 0x24140003u, on_rsr_ccount_hook, &sim_tick) == 0);
    st = bbe32_call(c, 0x24140000u, NULL, 0, 2, 0x2411F800u, 0x20000000u,
                    100, &ran, &ret);
    assert(st == BBE32_STOP_OK && ret == 0x12345678u);
    bbe32_unhook_pc(c, 0x24140003u);

    /* Program 2: entry; {bbx_scrlu a2,a3; nop}; {bbx_lcrlu a4,a3; nop}; {bbx_llu0nx24_i lvec0,a5,0; nop};
     *            {bbx_slu0nx24_i lvec0,a6,vb0,0; nop}; mov.n a2, a4; retw.n
     * Note: a2=val, a3=crlu_reg, a5=src_wreg, a6=dst_wreg */
    static const uint8_t prog_bbx[] = {
        0x36, 0x41, 0x00,                   /* +0x00: entry a1, 32 */
        0x2f, 0x33, 0x24, 0xe0, 0x61, 0x7c, /* +0x03: { bbx_scrlu a2, a3; nop } */
        0x2f, 0x34, 0x05, 0xe0, 0x61, 0x7c, /* +0x09: { bbx_lcrlu a4, a3; nop } */
        0x2f, 0x00, 0x24, 0xe0, 0x51, 0xfc, /* +0x0F: { bbx_llu0nx24_i lvec0, a2, 0; nop } */
        0x2f, 0x00, 0x05, 0x80, 0x31, 0xfc, /* +0x15: { bbx_slu0nx24_i lvec0, a3, vb0, 0; nop } */
        0x2d, 0x04,                         /* +0x1B: mov.n a2, a4 */
        0x1d, 0xf0,                         /* +0x1D: retw.n */
    };
    assert(bbe32_mem_write(c, 0x24140100u, prog_bbx, sizeof(prog_bbx)) == 0);

    crlu_log log;
    memset(&log, 0, sizeof(log));
    log.reply_reg = 0x99u;
    log.reply_val = 0x55AA1234u;
    bbe32_set_crlu_cb(c, on_crlu_write, &log);

    /* Host write must NOT fire crlu_cb */
    bbe32_crlu_write(c, 0x10u, 0x1111u);
    assert(log.n == 0);
    assert(bbe32_crlu_has(c, 0x10u) == 1 && bbe32_crlu_has(c, 0x77u) == 0);

    /* Pre-populate wreg[7] and vb0=0xFFFF */
    int32_t w7[16] = { 7, -11, 22, -33, 44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12345 };
    bbe32_wreg_write(c, 7, w7);
    bbe32_set_vb(c, 0, 0xFFFFu);

    /* Call with a2=7 (val & src wreg idx), a3=9 (crlu reg & dst wreg idx) */
    uint32_t args[2] = { 7u, 9u };
    st = bbe32_call(c, 0x24140100u, args, 2, 2, 0x2411F800u, 0x20000000u, 100, &ran, &ret);
    assert(st == BBE32_STOP_OK);
    assert(ret == 7u);
    assert(log.n == 1);
    assert(log.ids[0] == 9u && log.vals[0] == 7u && log.pcs[0] == 0x24140103u);
    assert(bbe32_crlu_read(c, 0x99u) == 0x55AA1234u);
    assert(bbe32_crlu_count(c) == 3u);

    /* Verify wreg[9] written by bbx_slu0nx24_i is enumerable and equals w7 */
    assert(bbe32_wreg_count(c) == 2u);
    assert(bbe32_wreg_has(c, 9) == 1);
    int32_t got_w9[16] = {0};
    bbe32_wreg_read(c, 9, got_w9);
    assert(memcmp(got_w9, w7, sizeof(w7)) == 0);

    int32_t e_idx = -1, e_lanes[16];
    assert(bbe32_wreg_entry_at(c, 1, &e_idx, e_lanes) == 0 && e_idx == 9);
    assert(bbe32_wreg_del(c, 7) == 0 && bbe32_wreg_count(c) == 1u && bbe32_wreg_has(c, 7) == 0);
    bbe32_wreg_clear(c);
    assert(bbe32_wreg_count(c) == 0u);

    assert(bbe32_crlu_del(c, 0x10u) == 0 && bbe32_crlu_count(c) == 2u);
    bbe32_set_crlu_cb(c, NULL, NULL);
    st = bbe32_call(c, 0x24140100u, args, 2, 2, 0x2411F800u, 0x20000000u, 100, &ran, &ret);
    assert(st == BBE32_STOP_OK && log.n == 1); /* cleared callback must not fire */
    bbe32_crlu_clear(c);
    assert(bbe32_crlu_count(c) == 0u);

    bbe32_free(c);
}

int main(void) {
    test_basic_call_trace_watch_snapshot();
    test_reloc_hook_watch_trace();
    test_fma_and_fp_helpers();
    test_oram_and_queues();
    test_ccount_crlu_cb_and_wreg_enum();
    printf("bbe32_unit_test: ALL 5 C11 TESTS PASSED\n");
    return 0;
}
