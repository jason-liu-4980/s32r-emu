/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 / S32R45 SPT 3.5 bit-exact functional emulator -- public C API.
 */
#ifndef S32R_SPT35_H
#define S32R_SPT35_H

#include "s32r_bus.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPT35_ORAM_CELLS 32768u /* 0x8000..0xFFFF: 8 banks x 512 cols x 8 slices */
#define SPT35_TRAM_CELLS  8192u /* 0x4000..0x5FFF: 2 banks x 512 cols x 8 slices */
#define SPT35_NUM_WR        48u /* WR_0..WR_47 (48-bit: im24 << 24 | re24) */

typedef struct spt35_core spt35_core;

/* Reason spt35_step / spt35_run stopped. */
typedef enum spt35_stop {
    SPT35_STOP_OK      = 0, /* hit `stop` instruction cleanly */
    SPT35_STOP_BUDGET  = 1, /* ran out of step budget */
    SPT35_STOP_UNDEF   = 2, /* unimplemented / invalid opcode at trap PC */
    SPT35_STOP_HOOK    = 3, /* PC hook requested stop */
    SPT35_STOP_FAULT   = 4, /* unmapped instruction fetch or memory fault */
    SPT35_STOP_WAIT    = 5, /* `wait` callback requested pause */
} spt35_stop;

/* Optional event / synchronization / BBE32 dispatch callbacks. */
typedef struct spt35_callbacks {
    void *opaque;
    /* Called on `evt`: return nonzero to stop execution. */
    int (*on_evt)(spt35_core *c, void *opaque, s32r_ev_type ev_type, int level, uint32_t ev_id);
    /* Called on `wait`: return nonzero to pause with SPT35_STOP_WAIT. */
    int (*on_wait)(spt35_core *c, void *opaque, s32r_ev_type ev_type, uint32_t ev_id);
    /* Called on `dsp` (SPT -> BBE32 trigger): cmd63 is bits [62:0]. */
    int (*on_dsp)(spt35_core *c, void *opaque, uint64_t cmd63);
} spt35_callbacks;

typedef struct spt35_stats {
    uint64_t steps;
    uint64_t pdma_transfers;
    uint64_t pdma_bytes;
    uint64_t events;
    uint64_t waits;
    uint64_t dsp_calls;
} spt35_stats;

spt35_core *spt35_new(const s32r_bus *bus);
void        spt35_free(spt35_core *c);

/* Map host-backed SysRAM region directly (bypassing bus callback). */
int  spt35_map_ram(spt35_core *c, uint32_t base, uint32_t size, uint8_t *host);
void spt35_clear_ram_maps(spt35_core *c);

/* Load 128-bit SPT3.5 microcode buffer into dedicated code space at `base_va`.
 * If not loaded separately, instruction fetch reads from mapped SysRAM / bus. */
int  spt35_load_code(spt35_core *c, uint32_t base_va, const uint8_t *code, size_t size);

/* Configure SysRAM 16/32-bit packing byte order for PDMA:
 *   0 (default): little-endian (native S32R41 ARM/BBE32 SysRAM)
 *   1:           big-endian 64-bit word format (NXP RSDK offline .dat files) */
void spt35_set_sysram_be(spt35_core *c, int is_be);

/* Set external base addresses used by indirect PDMA / RSDK symbols if needed. */
void spt35_set_callbacks(spt35_core *c, const spt35_callbacks *cb);

void       spt35_reset(spt35_core *c, uint32_t entry_pc);
spt35_stop spt35_step(spt35_core *c, uint64_t budget, uint64_t *executed);

/* PC hooks (return nonzero to stop execution with SPT35_STOP_HOOK). */
typedef int (*spt35_hook_fn)(spt35_core *c, void *opaque);
int  spt35_hook_pc(spt35_core *c, uint32_t pc, spt35_hook_fn fn, void *opaque);
void spt35_unhook_pc(spt35_core *c, uint32_t pc);

/* SysRAM write watchpoints (called after PDMA writes overlapping [lo, hi]). */
typedef void (*spt35_watch_fn)(spt35_core *c, void *opaque, uint32_t addr, size_t size);
int  spt35_watch_writes(spt35_core *c, uint32_t lo, uint32_t hi,
                        spt35_watch_fn fn, void *opaque);

/* Optional per-instruction execution trace callback. */
typedef void (*spt35_trace_fn)(spt35_core *c, void *opaque, uint32_t pc);
void spt35_set_trace(spt35_core *c, spt35_trace_fn fn, void *opaque);

/* Architectural state accessors. */
uint32_t spt35_get_pc(const spt35_core *c);
void     spt35_set_pc(spt35_core *c, uint32_t pc);
uint32_t spt35_trap_pc(const spt35_core *c);
uint64_t spt35_get_wr(const spt35_core *c, unsigned idx);
void     spt35_set_wr(spt35_core *c, unsigned idx, uint64_t val48);
uint32_t spt35_get_spr_rej(const spt35_core *c); /* SPR 0x1012 threshold reject counter */
void     spt35_set_spr_rej(spt35_core *c, uint32_t val);
uint32_t spt35_get_spr_maxs_cnt(const spt35_core *c); /* SPR 0x1014 MAXS hit counter */
void     spt35_set_spr_maxs_cnt(spt35_core *c, uint32_t val);

/* Direct ORAM / TRAM 24-bit lane access (index 0..32767 / 0..8191). */
void     spt35_oram_read(const spt35_core *c, uint32_t idx, int32_t *re, int32_t *im);
void     spt35_oram_write(spt35_core *c, uint32_t idx, int32_t re, int32_t im);
void     spt35_tram_read(const spt35_core *c, uint32_t idx, int32_t *re, int32_t *im);
void     spt35_tram_write(spt35_core *c, uint32_t idx, int32_t re, int32_t im);
int32_t *spt35_oram_re_ptr(spt35_core *c);
int32_t *spt35_oram_im_ptr(spt35_core *c);
int32_t *spt35_tram_re_ptr(spt35_core *c);
int32_t *spt35_tram_im_ptr(spt35_core *c);

/* Debug memory access & disassembly. */
int  spt35_mem_read(spt35_core *c, uint32_t addr, uint8_t *dst, size_t len);
int  spt35_mem_write(spt35_core *c, uint32_t addr, const uint8_t *src, size_t len);
int  spt35_disasm_at(spt35_core *c, uint32_t addr, char *buf, size_t len);
int  spt35_disasm_pspt_at(spt35_core *c, uint32_t addr, int symbolize, char *buf, size_t len);
void spt35_get_stats(const spt35_core *c, spt35_stats *out);

/* CP4Q_FMTB / CP16_FMTB (pack=19/24) sideband block-exponent accessors. */
uint8_t spt35_get_fmtb_exp(const spt35_core *c, uint32_t addr);
void    spt35_get_fmtb_exps(const spt35_core *c, uint32_t base_addr,
                            size_t n_beats, uint32_t stride_bytes, uint8_t *out);
void    spt35_set_fmtb_exp(spt35_core *c, uint32_t addr, uint8_t exp);
void    spt35_set_fmtb_exps(spt35_core *c, uint32_t base_addr,
                            size_t n_beats, uint32_t stride_bytes, const uint8_t *exps);
void    spt35_clear_fmtb_exp(spt35_core *c);

/* Full architectural snapshots (WR + SPR + ORAM + TRAM + PC + loop/repeat state).
 * Call spt35_save(c, NULL) to query byte size. */
size_t spt35_save(const spt35_core *c, uint8_t *buf);
int    spt35_load(spt35_core *c, const uint8_t *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* S32R_SPT35_H */
