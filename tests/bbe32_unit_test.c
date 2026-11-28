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

int main(void) {
    test_basic_call_trace_watch_snapshot();
    test_reloc_hook_watch_trace();
    test_fma_and_fp_helpers();
    test_oram_and_queues();
    printf("bbe32_unit_test: ALL 4 C11 TESTS PASSED\n");
    return 0;
}
