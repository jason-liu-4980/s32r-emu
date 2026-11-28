/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 / S32R45 ConnX BBE32EP + BBX native C11 functional emulator -- public C API.
 */
#ifndef S32R_BBE32_H
#define S32R_BBE32_H

#include "s32r_bus.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Virtual physical AR depth: 64 windows (256 registers) so deep bare-metal
 * call8/call12 stacks execute without needing WindowOverflow exception handlers. */
#define BBE32_NUM_PHYS_WINDOWS 64u
#define BBE32_NUM_PHYS_AR      (BBE32_NUM_PHYS_WINDOWS * 4u)
#define BBE32_NUM_V            16u
#define BBE32_NUM_VB           8u
#define BBE32_NUM_S            8u
#define BBE32_NUM_U            4u
#define BBE32_NUM_WV           4u
#define BBE32_NUM_LVEC         16u
#define BBE32_NUM_WWV          4u
#define BBE32_NUM_WL           4u

typedef struct bbe32_core bbe32_core;

/* Reason bbe32_step / bbe32_run_until / bbe32_call stopped. */
typedef enum bbe32_stop {
    BBE32_STOP_OK     = 0, /* reached a requested stop PC / return sentinel */
    BBE32_STOP_BUDGET = 1, /* ran out of step budget */
    BBE32_STOP_UNDEF  = 2, /* illegal encoding or unimplemented opcode at trap PC */
    BBE32_STOP_HOOK   = 3, /* PC hook requested stop (returned 1) */
    BBE32_STOP_TRAP   = 4, /* break / ill / simcall trap instruction */
    BBE32_STOP_FAULT  = 5, /* unmapped memory access (strict mode) or fetch fault */
} bbe32_stop;

typedef enum bbe32_trap_kind {
    BBE32_TRAP_NONE    = 0,
    BBE32_TRAP_BREAK   = 1,
    BBE32_TRAP_ILL     = 2,
    BBE32_TRAP_SIMCALL = 3,
    BBE32_TRAP_UNIMPL  = 4,
    BBE32_TRAP_NO_INSN = 5,
    BBE32_TRAP_MEM     = 6,
} bbe32_trap_kind;

typedef struct bbe32_stats {
    uint64_t steps;
    uint64_t bundles;
    uint64_t slots;
    uint64_t cache_hits;
    uint64_t cache_misses;
} bbe32_stats;

/* Lifecycle. If `bus` is non-NULL, all memory reads/writes go through `bus`
 * unless overridden by a direct `bbe32_map_ram(..., host != NULL)` mapping. */
bbe32_core *bbe32_new(const s32r_bus *bus);
void        bbe32_free(bbe32_core *c);
void        bbe32_reset(bbe32_core *c, uint32_t entry_pc);
void        bbe32_set_strict_mem(bbe32_core *c, int strict);

/* Map RAM region `[base, base+size)`.
 * - If `host != NULL`, binds host memory directly (fast path, bypassing bus/pages).
 * - If `host == NULL`, ensures sparse internal 4 KiB pages are allocated (for strict mode). */
int  bbe32_map_ram(bbe32_core *c, uint32_t base, uint32_t size, uint8_t *host);
void bbe32_clear_ram_maps(bbe32_core *c);

/* Raw memory read/write & decode cache invalidation. */
int  bbe32_mem_read(bbe32_core *c, uint32_t addr, uint8_t *dst, size_t len);
int  bbe32_mem_write(bbe32_core *c, uint32_t addr, const uint8_t *src, size_t len);
void bbe32_invalidate(bbe32_core *c);

/* Execution entrypoints. */
bbe32_stop bbe32_step(bbe32_core *c, uint64_t budget, uint64_t *executed);
bbe32_stop bbe32_run_until(bbe32_core *c, const uint32_t *stop_pcs, size_t n_stops,
                           uint64_t budget, uint64_t *executed);
bbe32_stop bbe32_call(bbe32_core *c, uint32_t entry_pc,
                      const uint32_t *args, size_t nargs,
                      int call_inc, uint32_t stack_top, uint32_t ret_sentinel,
                      uint64_t budget, uint64_t *executed, uint32_t *ret_a2);

/* PC hooks:
 *   return 0 -> proceed normally with instruction at PC
 *   return 1 -> stop execution immediately with BBE32_STOP_HOOK
 *   return 2 -> hook handled the instruction / stub (updated PC itself); continue loop */
typedef int (*bbe32_hook_fn)(bbe32_core *c, void *opaque);
int  bbe32_hook_pc(bbe32_core *c, uint32_t pc, bbe32_hook_fn fn, void *opaque);
void bbe32_unhook_pc(bbe32_core *c, uint32_t pc);

/* Memory write watchpoints (inclusive `[lo, hi]`). */
typedef void (*bbe32_watch_fn)(bbe32_core *c, void *opaque, uint32_t addr, size_t size);
int  bbe32_watch_writes(bbe32_core *c, uint32_t lo, uint32_t hi,
                        bbe32_watch_fn fn, void *opaque);
void bbe32_clear_watches(bbe32_core *c);

/* Optional per-instruction/bundle execution trace callback. */
typedef void (*bbe32_trace_fn)(bbe32_core *c, void *opaque, uint32_t pc);
void bbe32_set_trace(bbe32_core *c, bbe32_trace_fn fn, void *opaque);

/* Optional callback fired after each committed `bbx_scrlu` instruction
 * (NOT triggered by host `bbe32_crlu_write` calls). Pass fn == NULL to clear. */
typedef void (*bbe32_crlu_cb_fn)(bbe32_core *c, void *opaque, uint32_t reg_id, uint32_t val);
void bbe32_set_crlu_cb(bbe32_core *c, bbe32_crlu_cb_fn fn, void *opaque);

/* --- Architectural state accessors --- */
uint32_t        bbe32_get_pc(const bbe32_core *c);
void            bbe32_set_pc(bbe32_core *c, uint32_t pc);
uint32_t        bbe32_trap_pc(const bbe32_core *c);
bbe32_trap_kind bbe32_get_trap_kind(const bbe32_core *c);
const char     *bbe32_get_trap_info(const bbe32_core *c);

uint64_t bbe32_get_steps(const bbe32_core *c);
uint32_t bbe32_get_ccount(const bbe32_core *c);
void     bbe32_set_ccount(bbe32_core *c, uint32_t val);

uint32_t bbe32_get_a(const bbe32_core *c, unsigned idx);
void     bbe32_set_a(bbe32_core *c, unsigned idx, uint32_t val);
uint32_t bbe32_get_ar_phys(const bbe32_core *c, unsigned phys_idx);
void     bbe32_set_ar_phys(bbe32_core *c, unsigned phys_idx, uint32_t val);

uint32_t bbe32_get_windowbase(const bbe32_core *c);
void     bbe32_set_windowbase(bbe32_core *c, uint32_t wb);
uint32_t bbe32_get_windowstart(const bbe32_core *c);
void     bbe32_set_windowstart(bbe32_core *c, uint32_t ws);
uint32_t bbe32_get_ps(const bbe32_core *c);
void     bbe32_set_ps(bbe32_core *c, uint32_t ps);
uint32_t bbe32_get_lbeg(const bbe32_core *c);
void     bbe32_set_lbeg(bbe32_core *c, uint32_t val);
uint32_t bbe32_get_lend(const bbe32_core *c);
void     bbe32_set_lend(bbe32_core *c, uint32_t val);
uint32_t bbe32_get_lcount(const bbe32_core *c);
void     bbe32_set_lcount(bbe32_core *c, uint32_t val);
uint32_t bbe32_get_sar(const bbe32_core *c);
void     bbe32_set_sar(bbe32_core *c, uint32_t val);
uint16_t bbe32_get_br(const bbe32_core *c);
void     bbe32_set_br(bbe32_core *c, uint16_t val);
uint32_t bbe32_get_fcr(const bbe32_core *c);
void     bbe32_set_fcr(bbe32_core *c, uint32_t val);
uint32_t bbe32_get_fsr(const bbe32_core *c);
void     bbe32_set_fsr(bbe32_core *c, uint32_t val);
uint32_t bbe32_get_scf(const bbe32_core *c);
void     bbe32_set_scf(bbe32_core *c, uint32_t val);

void     bbe32_get_v(const bbe32_core *c, unsigned idx, uint8_t dst[32]);
void     bbe32_set_v(bbe32_core *c, unsigned idx, const uint8_t src[32]);
uint32_t bbe32_get_f32_bits(const bbe32_core *c, unsigned idx);
void     bbe32_set_f32_bits(bbe32_core *c, unsigned idx, uint32_t bits);
uint16_t bbe32_get_vb(const bbe32_core *c, unsigned idx);
void     bbe32_set_vb(bbe32_core *c, unsigned idx, uint16_t val);
void     bbe32_get_s(const bbe32_core *c, unsigned idx, uint8_t dst[16]);
void     bbe32_set_s(bbe32_core *c, unsigned idx, const uint8_t src[16]);
void     bbe32_get_u(const bbe32_core *c, unsigned idx, uint8_t dst[32], uint8_t *off);
void     bbe32_set_u(bbe32_core *c, unsigned idx, const uint8_t src[32], uint8_t off);
void     bbe32_get_wv(const bbe32_core *c, unsigned idx, int64_t dst[16]);
void     bbe32_set_wv(bbe32_core *c, unsigned idx, const int64_t src[16]);
void     bbe32_get_lvec(const bbe32_core *c, unsigned idx, int32_t dst[16]);
void     bbe32_set_lvec(bbe32_core *c, unsigned idx, const int32_t src[16]);
void     bbe32_get_wwv(const bbe32_core *c, unsigned idx, int64_t dst[16]);
void     bbe32_set_wwv(bbe32_core *c, unsigned idx, const int64_t src[16]);
void     bbe32_get_wl(const bbe32_core *c, unsigned idx, uint8_t dst[64], uint8_t *off);
void     bbe32_set_wl(bbe32_core *c, unsigned idx, const uint8_t src[64], uint8_t off);

/* Special/user register lookup by name (case-insensitive). */
uint32_t bbe32_sreg_read(const bbe32_core *c, const char *name);
void     bbe32_sreg_write(bbe32_core *c, const char *name, uint32_t val);

/* NXP BBX ORAM banks, SPT W-registers, CRLU mailbox, SPT command/resp queues. */
void     bbe32_oram_read(const bbe32_core *c, int32_t bank, int32_t col, uint8_t *dst, size_t len);
void     bbe32_oram_write(bbe32_core *c, int32_t bank, int32_t col, const uint8_t *src, size_t len);
void     bbe32_wreg_read(const bbe32_core *c, int32_t idx, int32_t dst[16]);
void     bbe32_wreg_write(bbe32_core *c, int32_t idx, const int32_t src[16]);
int      bbe32_wreg_has(const bbe32_core *c, int32_t idx);
size_t   bbe32_wreg_count(const bbe32_core *c);
int      bbe32_wreg_entry_at(const bbe32_core *c, size_t pos, int32_t *idx, int32_t dst[16]);
int      bbe32_wreg_del(bbe32_core *c, int32_t idx);
void     bbe32_wreg_clear(bbe32_core *c);
uint32_t bbe32_crlu_read(const bbe32_core *c, uint32_t reg_id);
void     bbe32_crlu_write(bbe32_core *c, uint32_t reg_id, uint32_t val);
int      bbe32_crlu_has(const bbe32_core *c, uint32_t reg_id);
size_t   bbe32_crlu_count(const bbe32_core *c);
int      bbe32_crlu_entry_at(const bbe32_core *c, size_t pos, uint32_t *reg_id, uint32_t *val);
int      bbe32_crlu_del(bbe32_core *c, uint32_t reg_id);
void     bbe32_crlu_clear(bbe32_core *c);
int      bbe32_spt_cmd_push(bbe32_core *c, const uint8_t cmd16[16]);
size_t   bbe32_spt_cmd_count(const bbe32_core *c);
int      bbe32_spt_resp_pop(bbe32_core *c, uint32_t *out);
size_t   bbe32_spt_resp_count(const bbe32_core *c);

/* Disassembly at memory address and binary Xtensa slot relocation patcher. */
int bbe32_disasm_at(bbe32_core *c, uint32_t addr, char *buf, size_t len);

/* Patch one `R_XTENSA_SLOT{slot_num}_{OP,ALT}` relocation directly into instruction bytes at `buf`.
 * `is_alt == 0` -> OP (lo16 for `const16`, or PC-relative target for branches/calls/loops).
 * `is_alt == 1` -> ALT (hi16 for `const16`).
 * Returns 0 on success, -1 on decode/encode/range error. */
int bbe32_apply_slot_reloc(uint8_t *buf, size_t len, uint32_t pc,
                           int slot_num, int is_alt, uint32_t target);

void   bbe32_get_stats(const bbe32_core *c, bbe32_stats *out);
size_t bbe32_save(const bbe32_core *c, uint8_t *buf);
int    bbe32_load(bbe32_core *c, const uint8_t *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* S32R_BBE32_H */
