/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP SPT 3.5 VM lifecycle, stepping loop, hooks, watchpoints, trace, and snapshots.
 */

#include "spt35_priv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPT35_SNAP_MAGIC   0x53505435u /* "SPT5" */
#define SPT35_SNAP_VERSION 4u

spt35_core *spt35_new(const s32r_bus *bus) {
    spt35_core *c = (spt35_core *)calloc(1, sizeof(spt35_core));
    if (!c)
        return NULL;
    if (bus) {
        c->bus = *bus;
        c->has_bus = 1;
    }
    return c;
}

void spt35_free(spt35_core *c) {
    if (!c)
        return;
    free(c->code_buf);
    free(c->fmtb_tab);
    free(c);
}

int spt35_map_ram(spt35_core *c, uint32_t base, uint32_t size, uint8_t *host) {
    if (!c || !host || size == 0 || c->nram >= SPT35_MAX_RAM_MAPS)
        return -1;
    c->ram[c->nram].base = base;
    c->ram[c->nram].size = size;
    c->ram[c->nram].host = host;
    c->nram++;
    return 0;
}

void spt35_clear_ram_maps(spt35_core *c) {
    if (c)
        c->nram = 0;
}

int spt35_load_code(spt35_core *c, uint32_t base_va, const uint8_t *code, size_t size) {
    if (!c || !code || size == 0)
        return -1;
    uint8_t *buf = (uint8_t *)malloc(size);
    if (!buf)
        return -1;
    memcpy(buf, code, size);
    free(c->code_buf);
    c->code_buf  = buf;
    c->code_base = base_va;
    c->code_size = size;
    return 0;
}

void spt35_set_sysram_be(spt35_core *c, int is_be) {
    if (c)
        c->sysram_be = is_be ? 1 : 0;
}

void spt35_set_callbacks(spt35_core *c, const spt35_callbacks *cb) {
    if (!c)
        return;
    if (cb)
        c->cb = *cb;
    else
        memset(&c->cb, 0, sizeof(c->cb));
}

void spt35_reset(spt35_core *c, uint32_t entry_pc) {
    if (!c)
        return;
    c->pc = entry_pc;
    c->trap_pc = 0;
    c->loop_sp = 0;
    memset(&c->rpt, 0, sizeof(c->rpt));
    c->active_thread = 0u;
    c->vmt_sum = 0;
}

static int fetch_insn_bytes(spt35_core *c, uint32_t pc, uint8_t out[16]) {
    if (c->code_buf && pc >= c->code_base
        && (uint64_t)(pc - c->code_base) + 16ULL <= c->code_size) {
        memcpy(out, c->code_buf + (pc - c->code_base), 16u);
        return 0;
    }
    return spt35_sys_read(c, pc, out, 16u);
}

spt35_stop spt35_step(spt35_core *c, uint64_t budget, uint64_t *executed) {
    if (!c)
        return SPT35_STOP_FAULT;
    uint64_t ran = 0;
    spt35_stop stop = SPT35_STOP_BUDGET;

    while (ran < budget) {
        /* Check PC hooks */
        int hooked = 0;
        for (int i = 0; i < c->nhooks; i++) {
            if (c->hooks[i].pc == c->pc) {
                hooked = 1;
                if (c->hooks[i].fn(c, c->hooks[i].opaque) != 0) {
                    stop = SPT35_STOP_HOOK;
                    goto done;
                }
                break;
            }
        }
        (void)hooked;

        if (c->trace_fn)
            c->trace_fn(c, c->trace_opaque, c->pc);

        uint8_t raw[16];
        if (fetch_insn_bytes(c, c->pc, raw) != 0) {
            c->trap_pc = c->pc;
            stop = SPT35_STOP_FAULT;
            goto done;
        }

        spt35_insn ins;
        if (!spt35_decode_bytes(raw, &ins)) {
            c->trap_pc = c->pc;
            stop = SPT35_STOP_UNDEF;
            goto done;
        }

        uint32_t next_pc = c->pc + 16u;
        spt35_stop reason = SPT35_STOP_BUDGET;
        int rc = spt35_exec_one(c, &ins, &next_pc, &reason);
        ran++;
        c->stats.steps++;

        if (rc == -2) {
            c->trap_pc = c->pc;
            stop = SPT35_STOP_UNDEF;
            goto done;
        }
        if (rc != 0) {
            c->trap_pc = c->pc;
            stop = SPT35_STOP_FAULT;
            goto done;
        }

        c->pc = next_pc;
        if (reason != SPT35_STOP_BUDGET) {
            stop = reason;
            goto done;
        }
    }

done:
    if (executed)
        *executed = ran;
    return stop;
}

int spt35_hook_pc(spt35_core *c, uint32_t pc, spt35_hook_fn fn, void *opaque) {
    if (!c || !fn)
        return -1;
    for (int i = 0; i < c->nhooks; i++) {
        if (c->hooks[i].pc == pc) {
            c->hooks[i].fn = fn;
            c->hooks[i].opaque = opaque;
            return 0;
        }
    }
    if (c->nhooks >= SPT35_MAX_HOOKS)
        return -1;
    c->hooks[c->nhooks].pc = pc;
    c->hooks[c->nhooks].fn = fn;
    c->hooks[c->nhooks].opaque = opaque;
    c->nhooks++;
    return 0;
}

void spt35_unhook_pc(spt35_core *c, uint32_t pc) {
    if (!c)
        return;
    for (int i = 0; i < c->nhooks; i++) {
        if (c->hooks[i].pc == pc) {
            c->hooks[i] = c->hooks[c->nhooks - 1];
            c->nhooks--;
            return;
        }
    }
}

int spt35_watch_writes(spt35_core *c, uint32_t lo, uint32_t hi,
                       spt35_watch_fn fn, void *opaque) {
    if (!c || !fn || c->nwatches >= SPT35_MAX_WATCHES)
        return -1;
    c->watches[c->nwatches].lo = lo;
    c->watches[c->nwatches].hi = hi;
    c->watches[c->nwatches].fn = fn;
    c->watches[c->nwatches].opaque = opaque;
    c->nwatches++;
    return 0;
}

void spt35_set_trace(spt35_core *c, spt35_trace_fn fn, void *opaque) {
    if (!c)
        return;
    c->trace_fn = fn;
    c->trace_opaque = opaque;
}

uint32_t spt35_get_pc(const spt35_core *c) { return c ? c->pc : 0u; }
void     spt35_set_pc(spt35_core *c, uint32_t pc) { if (c) c->pc = pc; }
uint32_t spt35_trap_pc(const spt35_core *c) { return c ? c->trap_pc : 0u; }

uint64_t spt35_get_wr(const spt35_core *c, unsigned idx) {
    return (c && idx < 64u) ? (c->wr[idx] & 0xFFFFFFFFFFFFULL) : 0ULL;
}

void spt35_set_wr(spt35_core *c, unsigned idx, uint64_t val48) {
    if (c && idx < 64u)
        c->wr[idx] = val48 & 0xFFFFFFFFFFFFULL;
}

uint32_t spt35_get_spr_rej(const spt35_core *c) { return c ? c->spr_rej : 0u; }
void     spt35_set_spr_rej(spt35_core *c, uint32_t val) { if (c) c->spr_rej = val; }
uint32_t spt35_get_spr_maxs_cnt(const spt35_core *c) { return c ? c->spr_maxs_cnt : 0u; }
void     spt35_set_spr_maxs_cnt(spt35_core *c, uint32_t val) { if (c) c->spr_maxs_cnt = val; }

void spt35_oram_read(const spt35_core *c, uint32_t idx, int32_t *re, int32_t *im) {
    if (!c) return;
    idx &= (SPT35_ORAM_CELLS - 1u);
    if (re) *re = c->oram_re[idx];
    if (im) *im = c->oram_im[idx];
}

void spt35_oram_write(spt35_core *c, uint32_t idx, int32_t re, int32_t im) {
    if (!c) return;
    idx &= (SPT35_ORAM_CELLS - 1u);
    c->oram_re[idx] = spt35_sat24(re);
    c->oram_im[idx] = spt35_sat24(im);
}

void spt35_tram_read(const spt35_core *c, uint32_t idx, int32_t *re, int32_t *im) {
    if (!c) return;
    idx &= (SPT35_TRAM_CELLS - 1u);
    if (re) *re = c->tram_re[idx];
    if (im) *im = c->tram_im[idx];
}

void spt35_tram_write(spt35_core *c, uint32_t idx, int32_t re, int32_t im) {
    if (!c) return;
    idx &= (SPT35_TRAM_CELLS - 1u);
    c->tram_re[idx] = spt35_sat24(re);
    c->tram_im[idx] = spt35_sat24(im);
}

int32_t *spt35_oram_re_ptr(spt35_core *c) { return c ? c->oram_re : NULL; }
int32_t *spt35_oram_im_ptr(spt35_core *c) { return c ? c->oram_im : NULL; }
int32_t *spt35_tram_re_ptr(spt35_core *c) { return c ? c->tram_re : NULL; }
int32_t *spt35_tram_im_ptr(spt35_core *c) { return c ? c->tram_im : NULL; }

int spt35_mem_read(spt35_core *c, uint32_t addr, uint8_t *dst, size_t len) {
    return c ? spt35_sys_read(c, addr, dst, len) : -1;
}

int spt35_mem_write(spt35_core *c, uint32_t addr, const uint8_t *src, size_t len) {
    return c ? spt35_sys_write(c, addr, src, len) : -1;
}

int spt35_disasm_at(spt35_core *c, uint32_t addr, char *buf, size_t len) {
    if (!c || !buf || len == 0)
        return -1;
    uint8_t raw[16];
    if (fetch_insn_bytes(c, addr, raw) != 0)
        return -1;
    spt35_insn ins;
    spt35_decode_bytes(raw, &ins);
    return spt35_format_insn(addr, &ins, buf, len);
}

int spt35_disasm_pspt_at(spt35_core *c, uint32_t addr, int symbolize, char *buf, size_t len) {
    if (!c || !buf || len == 0)
        return -1;
    uint8_t raw[16];
    if (fetch_insn_bytes(c, addr, raw) != 0)
        return -1;
    spt35_insn ins;
    spt35_decode_bytes(raw, &ins);
    spt35_pspt_opts opts = { symbolize ? 1 : 0, NULL };
    int unk = 0;
    int rc = spt35_format_pspt(addr, &ins, &opts, buf, len, &unk);
    if (unk) {
        return snprintf(buf, len, ".word128 0x%016llx, 0x%016llx",
                        (unsigned long long)ins.hi, (unsigned long long)ins.lo);
    }
    return rc;
}

void spt35_get_stats(const spt35_core *c, spt35_stats *out) {
    if (c && out)
        *out = c->stats;
}

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t pc;
    uint32_t trap_pc;
    uint32_t spr_rej;
    uint32_t spr_maxs_cnt;
    int32_t  loop_sp;
    int32_t  sysram_be;
    uint32_t active_thread;
    uint32_t n_fmtb;
    int64_t  vmt_sum;
    uint64_t wr[64];
    uint32_t hist_acc[64];
    spt35_loop_frame loops[SPT35_MAX_LOOP_DEPTH];
    spt35_repeat_state rpt;
    int32_t  oram_re[SPT35_ORAM_CELLS];
    int32_t  oram_im[SPT35_ORAM_CELLS];
    int32_t  tram_re[SPT35_TRAM_CELLS];
    int32_t  tram_im[SPT35_TRAM_CELLS];
} spt35_snap;

typedef struct {
    uint32_t addr;
    uint8_t  exp;
    uint8_t  pad[3];
} spt35_snap_fmtb;

size_t spt35_save(const spt35_core *c, uint8_t *buf) {
    if (!c)
        return 0;
    size_t total = sizeof(spt35_snap) + c->fmtb_len * sizeof(spt35_snap_fmtb);
    if (!buf)
        return total;

    spt35_snap hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic     = SPT35_SNAP_MAGIC;
    hdr.version   = SPT35_SNAP_VERSION;
    hdr.pc        = c->pc;
    hdr.trap_pc      = c->trap_pc;
    hdr.spr_rej      = c->spr_rej;
    hdr.spr_maxs_cnt = c->spr_maxs_cnt;
    hdr.loop_sp       = c->loop_sp;
    hdr.sysram_be     = c->sysram_be;
    hdr.active_thread = (uint32_t)c->active_thread;
    hdr.n_fmtb        = (uint32_t)c->fmtb_len;
    hdr.vmt_sum   = c->vmt_sum;
    memcpy(hdr.wr,       c->wr,       sizeof(hdr.wr));
    memcpy(hdr.hist_acc, c->hist_acc, sizeof(hdr.hist_acc));
    memcpy(hdr.loops,    c->loops,    sizeof(hdr.loops));
    hdr.rpt = c->rpt;
    memcpy(hdr.oram_re,  c->oram_re,  sizeof(hdr.oram_re));
    memcpy(hdr.oram_im,  c->oram_im,  sizeof(hdr.oram_im));
    memcpy(hdr.tram_re,  c->tram_re,  sizeof(hdr.tram_re));
    memcpy(hdr.tram_im,  c->tram_im,  sizeof(hdr.tram_im));

    uint8_t *p = buf;
    memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    if (c->fmtb_tab && c->fmtb_len > 0u) {
        size_t written = 0u;
        for (size_t i = 0; i < c->fmtb_cap && written < c->fmtb_len; i++) {
            if (c->fmtb_tab[i].used) {
                spt35_snap_fmtb ent = { c->fmtb_tab[i].addr, c->fmtb_tab[i].exp, { 0, 0, 0 } };
                memcpy(p, &ent, sizeof(ent));
                p += sizeof(ent);
                written++;
            }
        }
    }
    return total;
}

int spt35_load(spt35_core *c, const uint8_t *buf, size_t len) {
    if (!c || !buf || len < sizeof(spt35_snap))
        return -1;
    spt35_snap hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != SPT35_SNAP_MAGIC || hdr.version != SPT35_SNAP_VERSION)
        return -1;
    if ((size_t)hdr.n_fmtb > (len - sizeof(spt35_snap)) / sizeof(spt35_snap_fmtb))
        return -1;

    c->pc        = hdr.pc;
    c->trap_pc      = hdr.trap_pc;
    c->spr_rej      = hdr.spr_rej;
    c->spr_maxs_cnt = hdr.spr_maxs_cnt;
    c->loop_sp       = hdr.loop_sp;
    c->sysram_be     = hdr.sysram_be;
    c->active_thread = (uint8_t)hdr.active_thread;
    c->vmt_sum       = hdr.vmt_sum;
    memcpy(c->wr,       hdr.wr,       sizeof(c->wr));
    memcpy(c->hist_acc, hdr.hist_acc, sizeof(c->hist_acc));
    memcpy(c->loops,    hdr.loops,    sizeof(c->loops));
    c->rpt = hdr.rpt;
    memcpy(c->oram_re,  hdr.oram_re,  sizeof(c->oram_re));
    memcpy(c->oram_im,  hdr.oram_im,  sizeof(c->oram_im));
    memcpy(c->tram_re,  hdr.tram_re,  sizeof(c->tram_re));
    memcpy(c->tram_im,  hdr.tram_im,  sizeof(c->tram_im));

    spt35_clear_fmtb_exp(c);
    if (hdr.n_fmtb > 0u) {
        spt35_fmtb_reserve(c, (size_t)hdr.n_fmtb);
        const uint8_t *p = buf + sizeof(hdr);
        for (uint32_t i = 0; i < hdr.n_fmtb; i++) {
            spt35_snap_fmtb ent;
            memcpy(&ent, p, sizeof(ent));
            p += sizeof(ent);
            spt35_set_fmtb_exp(c, ent.addr, ent.exp);
        }
    }
    return 0;
}
