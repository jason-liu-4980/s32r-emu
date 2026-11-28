/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Internal state definitions for NXP SPT 3.5 C11 core.
 */
#ifndef S32R_SPT35_PRIV_H
#define S32R_SPT35_PRIV_H

#include "spt35.h"
#include "spt35_decode.h"
#include "spt35_arith.h"

#define SPT35_MAX_RAM_MAPS  32
#define SPT35_MAX_HOOKS     64
#define SPT35_MAX_WATCHES   32
#define SPT35_MAX_LOOP_DEPTH 8
#define SPT35_FMTB_HASH_SZ  4096

typedef struct {
    uint32_t base;
    uint32_t size;
    uint8_t *host;
} spt35_ram_map;

typedef struct {
    uint32_t      pc;
    spt35_hook_fn fn;
    void         *opaque;
} spt35_hook;

typedef struct {
    uint32_t       lo;
    uint32_t       hi;
    spt35_watch_fn fn;
    void          *opaque;
} spt35_watch;

typedef struct {
    uint32_t body_pc;
    uint32_t remaining;
} spt35_loop_frame;

typedef struct {
    int      active;
    uint32_t count;
    int32_t  inc[4];
} spt35_repeat_state;

typedef struct spt35_fmtb_ent {
    uint32_t addr;
    uint8_t  exp;
    uint8_t  used;
} spt35_fmtb_ent;

struct spt35_core {
    s32r_bus        bus;
    int             has_bus;
    spt35_callbacks cb;
    int             sysram_be;

    /* Dedicated microcode buffer (optional; falls back to SysRAM/bus if empty) */
    uint32_t code_base;
    size_t   code_size;
    uint8_t *code_buf;

    /* Mapped host RAM windows */
    spt35_ram_map ram[SPT35_MAX_RAM_MAPS];
    int           nram;

    /* Architectural state */
    uint32_t pc;
    uint32_t trap_pc;
    uint64_t wr[64];
    uint32_t spr_rej;      /* SPR 0x1012 copy.threshold_* rejection counter (!hit) */
    uint32_t spr_maxs_cnt; /* SPR 0x1014 MAXS hit counter */
    uint32_t hist_acc[64];
    int64_t  vmt_sum;

    int32_t  oram_re[SPT35_ORAM_CELLS];
    int32_t  oram_im[SPT35_ORAM_CELLS];
    int32_t  tram_re[SPT35_TRAM_CELLS];
    int32_t  tram_im[SPT35_TRAM_CELLS];

    spt35_loop_frame   loops[SPT35_MAX_LOOP_DEPTH];
    int                loop_sp;
    spt35_repeat_state rpt;
    uint8_t            active_thread; /* 0 = main sequencer, 1..15 = active sub-thread */

    /* Sideband block-exponent storage for CP4Q_FMTB / CP16_FMTB */
    spt35_fmtb_ent *fmtb_tab;
    size_t          fmtb_len;
    size_t          fmtb_cap;

    /* Hooks, watchpoints, trace, stats */
    spt35_hook     hooks[SPT35_MAX_HOOKS];
    int            nhooks;
    spt35_watch    watches[SPT35_MAX_WATCHES];
    int            nwatches;
    spt35_trace_fn trace_fn;
    void          *trace_opaque;
    spt35_stats    stats;
};

/* Internal helpers shared across spt35_mem.c / spt35_exec.c / spt35_core.c */
int      spt35_sys_read(spt35_core *c, uint32_t addr, uint8_t *dst, size_t len);
int      spt35_sys_write(spt35_core *c, uint32_t addr, const uint8_t *src, size_t len);
int      spt35_bank_ptrs(spt35_core *c, uint32_t addr, int32_t **re, int32_t **im,
                         uint32_t *off, uint32_t *cap);
uint32_t spt35_vec_addr(uint32_t off, uint32_t elem, uint32_t col_inc);
uint64_t spt35_cell_read48(const spt35_core *c, uint32_t addr);
void     spt35_cell_write48(spt35_core *c, uint32_t addr, uint64_t val48);

int spt35_exec_copy(spt35_core *c, const spt35_insn *in,
                    int32_t src_adj, int32_t dst_adj, int32_t tw_adj);
int spt35_exec_pdma(spt35_core *c, const spt35_insn *in,
                    int32_t or_adj, int32_t sys_adj);
int spt35_exec_one(spt35_core *c, const spt35_insn *in, uint32_t *next_pc,
                   spt35_stop *stop_reason);
void spt35_fmtb_reserve(spt35_core *c, size_t min_entries);

#endif /* S32R_SPT35_PRIV_H */
